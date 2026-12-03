import argparse
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. Hardware-Exact BitNet b1.58 Primitives
# ==========================================
def weight_quant_ternary(w: torch.Tensor):
    """Maps FP32 master weights to {-1, 0, +1} via absmean scaling."""
    scale = 1.0 / w.abs().mean().clamp(min=1e-5)
    w_q = (w * scale).round().clamp(-1, 1)
    w_ste = w + (w_q / scale - w).detach()
    return w_ste, w_q.to(torch.int8), (1.0 / scale)


def activation_quant_int8(x: torch.Tensor):
    """Per-token absmax quantization to [-127, 127] matching rmsnorm_quant.sv."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale = 127.0 / amax
    x_q = (x * scale).round().clamp(-127, 127)
    x_ste = x + (x_q / scale - x).detach()
    return x_ste, x_q.to(torch.int8), amax


def fixed_q4_quant(x: torch.Tensor, scale: float = 16.0):
    """Quantize to INT8 at fixed scale (Q4.4 for Q/K/V matching gqa_attention.sv)."""
    x_q = (x * scale).round().clamp(-127, 127)
    return x + (x_q / scale - x).detach()


class RMSNormNoWeight(nn.Module):
    """Parameterless RMSNorm matching rmsnorm_quant.sv (weight hardwired to 1.0)."""
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, use_norm: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_norm = use_norm
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.sub_ln = RMSNormNoWeight() if use_norm else None
        self.last_amax = 1.0

    def forward(self, x):
        if self.use_norm:
            x_norm = self.sub_ln(x)
            x_q, _, amax = activation_quant_int8(x_norm)
            self.last_amax = float(amax.detach().mean().item())
        else:
            # Used for wo: input attn_out is already Q4 INT8 from gqa_attention.sv
            x_q = fixed_q4_quant(x, scale=16.0)
            self.last_amax = 127.0 / 16.0
        w_q, _, _ = weight_quant_ternary(self.weight)
        return F.linear(x_q, w_q)


# ==========================================
# 2. Micro-Llama Model (~840K Params)
# ==========================================
class MicroBitBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_kv_heads=2, ffn_dim=384):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.rep = n_heads // n_kv_heads

        self.wq = BitLinear(d_model, n_heads * self.head_dim, use_norm=True)
        self.wk = BitLinear(d_model, n_kv_heads * self.head_dim, use_norm=True)
        self.wv = BitLinear(d_model, n_kv_heads * self.head_dim, use_norm=True)
        self.wo = BitLinear(d_model, d_model, use_norm=False)  # RTL feeds attn_out directly

        self.w_up = BitLinear(d_model, ffn_dim, use_norm=True)
        self.w_down = BitLinear(ffn_dim, d_model, use_norm=True)

    def forward(self, x):
        B, T, C = x.shape
        # Clamp Q/K/V to Q4.4 INT8 range [-7.9375, +7.9375] matching gqa_attention.sv
        q = fixed_q4_quant(self.wq(x), 16.0).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = fixed_q4_quant(self.wk(x), 16.0).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = fixed_q4_quant(self.wv(x), 16.0).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k = k.repeat_interleave(self.rep, dim=1)
        v = v.repeat_interleave(self.rep, dim=1)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.wo(y)

        # Squared ReLU FFN: max(0, x)^2
        ffn = self.w_down(F.relu(self.w_up(x)).pow(2))
        return x + ffn


class MicroBitLlama(nn.Module):
    def __init__(self, vocab_size=512, d_model=128, n_layers=4):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(256, d_model)
        self.blocks = nn.ModuleList([MicroBitBlock(d_model=d_model) for _ in range(n_layers)])
        # Single RMSNorm before lm_head (inside BitLinear.sub_ln), matching OP_FINAL_NORM
        self.lm_head = BitLinear(d_model, vocab_size, use_norm=True)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(x)


# ==========================================
# 3. Unified 128-Bit BRAM & Calibrated Scale Exporter
# ==========================================
def pack_16_ternary(vals: list[int]) -> int:
    code_map = {1: 0b01, 0: 0b00, -1: 0b11}
    word = 0
    for bit_idx, val in enumerate(vals):
        word |= code_map[int(val)] << (bit_idx * 2)
    return word


def encode_scale_word(eff_scale: float) -> int:
    eff_scale = max(float(eff_scale), 1e-6)
    shift = 16
    while eff_scale * (1 << shift) < 4096 and shift < 28:
        shift += 1
    while eff_scale * (1 << shift) > 65535 and shift > 0:
        shift -= 1
    quant_scale = max(1, min(65535, int(round(eff_scale * (1 << shift)))))
    return ((shift & 0x1F) << 16) | (quant_scale & 0xFFFF)


def pack_bitlinear_128b(module: BitLinear, eff_scale: float) -> tuple[list[str], int]:
    _, w_q, _ = weight_quant_ternary(module.weight.data.cpu())
    out_f, in_f = w_q.shape
    assert out_f % 4 == 0 and in_f % 16 == 0, f"Shape {w_q.shape} not aligned to 4x16"

    w_list = w_q.tolist()
    words_128 = []
    for r in range(0, out_f, 4):
        for b in range(0, in_f, 16):
            w0 = pack_16_ternary(w_list[r + 0][b : b + 16])
            w1 = pack_16_ternary(w_list[r + 1][b : b + 16])
            w2 = pack_16_ternary(w_list[r + 2][b : b + 16])
            w3 = pack_16_ternary(w_list[r + 3][b : b + 16])
            words_128.append(f"{w3:08x}{w2:08x}{w1:08x}{w0:08x}")

    return words_128, encode_scale_word(eff_scale)


def export_int8_table(tensor: torch.Tensor, scale: float, path: str):
    t = tensor.detach().cpu()
    q = (t * scale).round().clamp(-127, 127).to(torch.int8).flatten().tolist()
    with open(path, "w") as f:
        for val in q:
            f.write(f"{val & 0xFF:02x}\n")


@torch.no_grad()
def calibrate_activations(model: MicroBitLlama, calib_tokens: torch.Tensor | None):
    """Measure mean per-layer activation amax and FFN-up peak for exact scales.mem."""
    model.eval()
    device = next(model.parameters()).device
    if calib_tokens is None:
        calib_tokens = torch.randint(0, 512, (8, 64), device=device)
    else:
        calib_tokens = calib_tokens.to(device)

    up_peaks = [1.0] * len(model.blocks)
    hooks = []
    for idx, blk in enumerate(model.blocks):
        def _make_hook(i):
            def _hook(_mod, _inp, out):
                up_peaks[i] = max(up_peaks[i], float(F.relu(out).amax().item()))
            return _hook
        hooks.append(blk.w_up.register_forward_hook(_make_hook(idx)))

    _ = model(calib_tokens)
    for h in hooks:
        h.remove()
    return up_peaks


def export_to_mem(model: MicroBitLlama, out_dir="rtl_weights", calib_tokens: torch.Tensor | None = None):
    os.makedirs(out_dir, exist_ok=True)
    up_peaks = calibrate_activations(model, calib_tokens)

    # Shared INT8 scale for tok_emb + pos_emb so resid_hw = S_emb * x_fp32
    emb_max = max(
        float(model.tok_emb.weight.detach().abs().max().item()),
        float(model.pos_emb.weight.detach().abs().max().item()),
        1e-5,
    )
    s_emb = 127.0 / emb_max

    unified_words = []
    scale_words = []
    for lyr_idx, blk in enumerate(model.blocks):
        # 1) Q, K, V: target Q4.4 INT8 (scale = 16.0)
        for proj in (blk.wq, blk.wk, blk.wv):
            _, _, w_scale = weight_quant_ternary(proj.weight.data.cpu())
            eff = 16.0 * (proj.last_amax / 127.0) * float(w_scale)
            w128, sc = pack_bitlinear_128b(proj, eff)
            unified_words.extend(w128)
            scale_words.append(sc)

        # 2) O: input is Q4.4 attn_out (scale 16.0), target is resid_hw (scale s_emb)
        _, _, w_scale = weight_quant_ternary(blk.wo.weight.data.cpu())
        eff = (s_emb / 16.0) * float(w_scale)
        w128, sc = pack_bitlinear_128b(blk.wo, eff)
        unified_words.extend(w128)
        scale_words.append(sc)

        # 3) FFN_UP: target peak ~140 so ReLU^2 stays under INT16 max (181^2 = 32761)
        _, _, w_scale = weight_quant_ternary(blk.w_up.weight.data.cpu())
        s_up = 140.0 / max(up_peaks[lyr_idx], 1e-3)
        eff = s_up * (blk.w_up.last_amax / 127.0) * float(w_scale)
        w128, sc = pack_bitlinear_128b(blk.w_up, eff)
        unified_words.extend(w128)
        scale_words.append(sc)

        # 4) FFN_DOWN: input is RMSNorm(ffn_hid), target is resid_hw (scale s_emb)
        _, _, w_scale = weight_quant_ternary(blk.w_down.weight.data.cpu())
        eff = s_emb * (blk.w_down.last_amax / 127.0) * float(w_scale)
        w128, sc = pack_bitlinear_128b(blk.w_down, eff)
        unified_words.extend(w128)
        scale_words.append(sc)

    # 5) LM_HEAD: argmax is scale-invariant; scale by 256 so integer truncation won't tie logits
    _, _, lm_w_scale = weight_quant_ternary(model.lm_head.weight.data.cpu())
    lm_eff = 256.0 * (model.lm_head.last_amax / 127.0) * float(lm_w_scale)
    lm_w128, lm_sc = pack_bitlinear_128b(model.lm_head, lm_eff)
    unified_words.extend(lm_w128)
    scale_words.append(lm_sc)

    assert len(unified_words) == 10240, f"Expected 10240 128-bit words, got {len(unified_words)}"
    unified_path = os.path.join(out_dir, "weights_unified.mem")
    with open(unified_path, "w") as f:
        f.write("\n".join(unified_words) + "\n")

    while len(scale_words) < 32:
        scale_words.append(0x00101000)
    scales_path = os.path.join(out_dir, "scales.mem")
    with open(scales_path, "w") as f:
        f.write("\n".join(f"{w:08x}" for w in scale_words) + "\n")

    tok_path = os.path.join(out_dir, "tok_emb.mem")
    pos_path = os.path.join(out_dir, "pos_emb.mem")
    export_int8_table(model.tok_emb.weight, s_emb, tok_path)
    export_int8_table(model.pos_emb.weight, s_emb, pos_path)

    print(f"Exported unified 128b weights -> {unified_path} ({len(unified_words)} words, {len(unified_words)*16/1024:.1f} KB)")
    print(f"Exported calibrated scales    -> {scales_path} (s_emb={s_emb:.2f}, 25 active projections)")
    print(f"Exported token/pos emb        -> {tok_path}, {pos_path} (shared scale)")


# ==========================================
# 4. TinyStories BPE + QAT Training Loop
# ==========================================
def clean_story_text(s: str) -> str:
    """Fix double-encoded UTF-8 mojibake and curly quotes in TinyStories."""
    replacements = {
        "\u00e2\u20ac\u0153": '"', "\u00e2\u20ac\u009d": '"', "\u00e2\u20ac\u2122": "'",
        "\u00e2\u20ac\u02dc": "'", "\u00e2\u20ac\u201d": "-", "\u00e2\u20ac\u201c": "-",
        "â€œ": '"', "â€\x9d": '"', "â€™": "'", "â€˜": "'", "â€”": "-", "â€“": "-", "â€": '"',
        "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2014": "-", "\u2013": "-",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("ascii", errors="ignore").decode("ascii")


def train_tinystories(model: MicroBitLlama, out_dir: str, max_stories: int, steps: int, batch_size: int, seq_len: int, lr: float):
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training MicroBitLlama on {device} for {steps} steps...")

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    stories = []
    for i, row in enumerate(ds):
        stories.append(clean_story_text(row["text"]))
        if i + 1 >= max_stories:
            break
    print(f"Loaded & cleaned {len(stories):,} stories.")

    tok_json = os.path.join(out_dir, "tokenizer.json")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=512, special_tokens=["<|endoftext|>"])
    tokenizer.train_from_iterator(stories, trainer=trainer)
    tokenizer.save(tok_json)
    print(f"Saved 512-vocab ASCII BPE tokenizer -> {tok_json}")

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    all_ids = []
    for s in stories:
        all_ids.extend(tokenizer.encode(s).ids)
        all_ids.append(eos_id)
    data = torch.tensor(all_ids, dtype=torch.long)
    print(f"Total training tokens: {len(data):,}")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    model.train()
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
        x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
        y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == 1:
            print(f"Step {step:4d}/{steps} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    ckpt_path = os.path.join(out_dir, "minitaalas_qat.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved PyTorch checkpoint -> {ckpt_path}")

    model.eval()
    prompt = "Once upon a time"
    ids = tokenizer.encode(prompt).ids
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(48):
            logits = model(ctx[:, -256:])
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ctx = torch.cat([ctx, next_id], dim=1)
    print("\n=== PyTorch Sample Generation ===")
    print(tokenizer.decode(ctx[0].tolist()))
    print("=================================\n")

    # Return a small calibration batch for exact scales.mem export
    ix = torch.randint(0, len(data) - seq_len - 1, (16,))
    return torch.stack([data[i : i + seq_len] for i in ix])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run TinyStories QAT training before exporting .mem files")
    parser.add_argument("--out-dir", default="rtl_weights")
    parser.add_argument("--max-stories", type=int, default=20000)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    model = MicroBitLlama()
    params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {params:,}")

    calib = None
    if args.train:
        calib = train_tinystories(model, args.out_dir, args.max_stories, args.steps, args.batch_size, args.seq_len, args.lr)

    export_to_mem(model, out_dir=args.out_dir, calib_tokens=calib)
