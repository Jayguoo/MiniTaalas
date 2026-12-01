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
    # Straight-Through Estimator (STE)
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

        # Grouped-Query Attention (GQA) KV repeat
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
# 3. Export Ternary Weights to Vivado .mem
# ==========================================
def export_to_mem(model: MicroBitLlama, out_dir="rtl_weights"):
    os.makedirs(out_dir, exist_ok=True)
    # 2-bit encoding: +1 -> 01 (1), 0 -> 00 (0), -1 -> 11 (3)
    code_map = {1: 0b01, 0: 0b00, -1: 0b11}

    total_bits = 0
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            _, w_q, _ = weight_quant_ternary(module.weight.data)
            w_flat = w_q.flatten().tolist()
            # Pack 16 ternary weights (32 bits) per BRAM word
            words = []
            for i in range(0, len(w_flat), 16):
                word = 0
                for bit_idx, val in enumerate(w_flat[i : i + 16]):
                    word |= code_map[int(val)] << (bit_idx * 2)
                words.append(f"{word:08x}")

            fname = os.path.join(out_dir, f"{name.replace('.', '_')}.mem")
            with open(fname, "w") as f:
                f.write("\n".join(words) + "\n")
            total_bits += len(words) * 32

    print(f"Exported ternary weights to '{out_dir}/' | Total BRAM footprint: {total_bits / 8 / 1024:.1f} KB")


if __name__ == "__main__":
    model = MicroBitLlama()
    params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {params:,}")
    export_to_mem(model)
