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
    w_scaled = w * scale
    w_q = w_scaled.round().clamp(-1, 1)
    w_ste = w + (w_q / scale - w).detach()
    return w_ste, w_q.to(torch.int8), (1.0 / scale)


def activation_quant_int8(x: torch.Tensor):
    """Per-token absmax quantization to [-127, 127]."""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = (x * scale).round().clamp(-127, 127)
    x_ste = x + (x_q / scale - x).detach()
    return x_ste, x_q.to(torch.int8), (1.0 / scale)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.sub_ln = RMSNorm(in_features)

    def forward(self, x):
        x_norm = self.sub_ln(x)
        x_q, _, _ = activation_quant_int8(x_norm)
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

        self.wq = BitLinear(d_model, n_heads * self.head_dim)
        self.wk = BitLinear(d_model, n_kv_heads * self.head_dim)
        self.wv = BitLinear(d_model, n_kv_heads * self.head_dim)
        self.wo = BitLinear(d_model, d_model)

        self.w_up = BitLinear(d_model, ffn_dim)
        self.w_down = BitLinear(ffn_dim, d_model)

    def forward(self, x):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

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
        self.norm_out = RMSNorm(d_model)
        self.lm_head = BitLinear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_out(x))


# ==========================================
# 3. Unified 128-Bit BRAM & Per-Layer Scale Exporter
# ==========================================
def pack_16_ternary(vals: list[int]) -> int:
    code_map = {1: 0b01, 0: 0b00, -1: 0b11}
    word = 0
    for bit_idx, val in enumerate(vals):
        word |= code_map[int(val)] << (bit_idx * 2)
    return word


def pack_bitlinear_128b(module: BitLinear) -> tuple[list[str], int]:
    """
    Pack ternary weights for 4x parallel bitlinear_mac16 engines (64 weights / 128-bit word).
    Layout: row_group (4 rows) -> beat (16 cols) -> {row+3[31:0], row+2[31:0], row+1[31:0], row+0[31:0]}.
    Also returns a packed 32-bit fixed-point scale word: {11'b0, shift[4:0], quant_scale[15:0]}.
    """
    _, w_q, w_scale = weight_quant_ternary(module.weight.data.cpu())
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

    # Calibrate per-layer fixed-point (quant_scale, shift) to preserve dynamic range
    eff_scale = max(float(w_scale), 1e-4)
    shift = 16
    while eff_scale * (1 << shift) < 4096 and shift < 24:
        shift += 1
    while eff_scale * (1 << shift) > 65535 and shift > 4:
        shift -= 1
    quant_scale = max(1, min(65535, int(round(eff_scale * (1 << shift)))))
    scale_word = ((shift & 0x1F) << 16) | (quant_scale & 0xFFFF)

    return words_128, scale_word


def export_int8_table(tensor: torch.Tensor, path: str):
    """Quantize FP32 embedding matrix symmetrically to INT8 and write 1 byte/line hex."""
    t = tensor.detach().cpu()
    scale = 127.0 / t.abs().max().clamp(min=1e-5)
    q = (t * scale).round().clamp(-127, 127).to(torch.int8).flatten().tolist()
    with open(path, "w") as f:
        for val in q:
            f.write(f"{val & 0xFF:02x}\n")


def export_to_mem(model: MicroBitLlama, out_dir="rtl_weights"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Unified 128-bit contiguous weight ROM matching layer_sequencer.sv offset map:
    #    Per layer: wq(256), wk(128), wv(128), wo(256), w_up(768), w_down(768) = 2,304 words
    #    4 layers = 9,216 words + lm_head(1,024 words) = 10,240 words (160 KB)
    unified_words = []
    scale_words = []
    for blk in model.blocks:
        for proj in (blk.wq, blk.wk, blk.wv, blk.wo, blk.w_up, blk.w_down):
            w128, sc = pack_bitlinear_128b(proj)
            unified_words.extend(w128)
            scale_words.append(sc)

    lm_w128, lm_sc = pack_bitlinear_128b(model.lm_head)
    unified_words.extend(lm_w128)
    scale_words.append(lm_sc)

    assert len(unified_words) == 10240, f"Expected 10240 128-bit words, got {len(unified_words)}"
    unified_path = os.path.join(out_dir, "weights_unified.mem")
    with open(unified_path, "w") as f:
        f.write("\n".join(unified_words) + "\n")

    # Pad scales ROM to 32 words (default 1/16 = 0x00101000)
    while len(scale_words) < 32:
        scale_words.append(0x00101000)
    scales_path = os.path.join(out_dir, "scales.mem")
    with open(scales_path, "w") as f:
        f.write("\n".join(f"{w:08x}" for w in scale_words) + "\n")

    # 2. Token (64 KB) & Positional (32 KB) INT8 Embedding ROMs
    tok_path = os.path.join(out_dir, "tok_emb.mem")
    pos_path = os.path.join(out_dir, "pos_emb.mem")
    export_int8_table(model.tok_emb.weight, tok_path)
    export_int8_table(model.pos_emb.weight, pos_path)

    print(f"Exported unified 128b weights -> {unified_path} ({len(unified_words)} words, {len(unified_words)*16/1024:.1f} KB)")
    print(f"Exported per-layer scales     -> {scales_path} (25 active projections, 32 words)")
    print(f"Exported token emb            -> {tok_path} (64.0 KB)")
    print(f"Exported pos emb              -> {pos_path} (32.0 KB)")


# ==========================================
# 4. TinyStories BPE + QAT Training Loop
# ==========================================
def train_tinystories(model: MicroBitLlama, out_dir: str, max_stories: int, steps: int, batch_size: int, seq_len: int, lr: float):
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training BitNet b1.58 Micro-Llama on {device} using roneneldan/TinyStories...")

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    stories = []
    for i, row in enumerate(ds):
        stories.append(row["text"])
        if i + 1 >= max_stories:
            break
    print(f"Loaded {len(stories):,} stories.")

    # Train 512-token Byte-Level BPE tokenizer
    tok_json = os.path.join(out_dir, "tokenizer.json")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=512, special_tokens=["<|endoftext|>"])
    tokenizer.train_from_iterator(stories, trainer=trainer)
    tokenizer.save(tok_json)
    print(f"Saved 512-vocab BPE tokenizer -> {tok_json}")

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

        if step % 100 == 0 or step == 1:
            print(f"Step {step:4d}/{steps} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    ckpt_path = os.path.join(out_dir, "minitaalas_qat.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved PyTorch checkpoint -> {ckpt_path}")

    # Quick greedy sample
    model.eval()
    prompt = "Once upon a time"
    ids = tokenizer.encode(prompt).ids
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(48):
            logits = model(ctx[:, -256:])
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ctx = torch.cat([ctx, next_id], dim=1)
    print("\n=== Sample Generation ===")
    print(tokenizer.decode(ctx[0].tolist()))
    print("=========================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run TinyStories QAT training before exporting .mem files")
    parser.add_argument("--out-dir", default="rtl_weights")
    parser.add_argument("--max-stories", type=int, default=20000)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    model = MicroBitLlama()
    params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {params:,}")

    if args.train:
        train_tinystories(model, args.out_dir, args.max_stories, args.steps, args.batch_size, args.seq_len, args.lr)

    export_to_mem(model, out_dir=args.out_dir)
