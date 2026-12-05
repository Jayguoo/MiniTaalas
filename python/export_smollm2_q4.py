"""
SmolLM2-135M-Instruct Q4_G32 / Q8_G32 Quantizer, Calibrator & DDR3L Binary Exporter.

Fixed-Point Architecture (verified bit-exact against RTL):
  - Residual stream x_res[0..575] : signed INT32 in Q19.12 (1.0 = 4096, range +/-524,288)
  - RMSNorm gammas                : signed INT16 in Q7.8   (1.0 = 256)
  - Projections Q, K, V, gate, up : signed INT16 in Q7.8   (1.0 = 256)
  - SwiGLU intermediate           : signed INT24 in Q15.8  (1.0 = 256, range +/-32,768)
  - Dynamic INT8 activation quant : signed INT8 [-127..127] with M_x in Q15.8 (uint24)
"""

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

HIDDEN_SIZE = 576
FFN_SIZE = 1536
NUM_LAYERS = 30
NUM_Q_HEADS = 9
NUM_KV_HEADS = 3
HEAD_DIM = 64
VOCAB_SIZE = 49152
ROPE_THETA = 100000.0

# Fixed DDR3L Memory Map (256 MB = 0x0000_0000 .. 0x0FFF_FFFF)
ADDR_HEADER     = 0x0000_0000
ADDR_GAMMAS     = 0x0000_1000
ADDR_WEIGHTS_Q4 = 0x0002_0000
ADDR_EMBED_LM   = 0x03C0_0000
ADDR_KV_CACHE   = 0x0C00_0000


def load_safetensors_pure(path: str) -> Dict[str, torch.Tensor]:
    raw = Path(path).read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data_start = 8 + hdr_len
    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I64": torch.int64,
        "I32": torch.int32,
    }
    tensors: Dict[str, torch.Tensor] = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dt = dtype_map[info["dtype"]]
        shape = tuple(info["shape"])
        s, e = info["data_offsets"]
        buf = bytearray(raw[data_start + s : data_start + e])
        tensors[name] = torch.frombuffer(buf, dtype=dt).reshape(shape).float()
    return tensors


def quantize_matrix_g32(w: torch.Tensor, bits: int = 4) -> Tuple[bytes, float]:
    assert w.ndim == 2
    M, K = w.shape
    assert K % 192 == 0
    G = K // 32
    T = K // 192

    w_grp = w.reshape(M, G, 32)
    qmax = 7.0 if bits == 4 else 127.0
    g_absmax = w_grp.abs().amax(dim=-1)
    s_w = g_absmax / qmax
    if bits == 4:
        # Per-group MSE-optimal clipping (format unchanged: only the scale value differs).
        best_err = torch.full_like(s_w, float("inf"))
        best_s = s_w.clone()
        for c in torch.linspace(0.55, 1.0, 19):
            s_c = s_w * c
            s_c_safe = torch.where(s_c > 0, s_c, torch.ones_like(s_c)).unsqueeze(-1)
            err = ((w_grp - torch.round(w_grp / s_c_safe).clamp(-qmax, qmax) * s_c_safe) ** 2).sum(-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s_c, best_s)
        s_w = best_s
    s_w_max = max(float(s_w.max().item()), 1e-8)
    w_base = s_w_max / 4095.0

    s_safe = torch.where(s_w > 0, s_w, torch.ones_like(s_w))
    q_w = torch.round(w_grp / s_safe.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.int8)
    q_w = torch.where(s_w.unsqueeze(-1) > 0, q_w, torch.zeros_like(q_w))

    r_np = (s_w / w_base).cpu().numpy()
    with np.errstate(divide="ignore"):
        max_s = np.where(r_np > 0.0, np.floor(np.log2(4095.49 / np.maximum(r_np, 1e-12))), 15)
    rshift = np.clip(max_s, 0, 15).astype(np.uint16)
    umant = np.clip(np.round(r_np * np.left_shift(1, rshift)), 0, 4095).astype(np.uint16)
    scales_u16 = (rshift << 12) | umant

    q_np = q_w.cpu().numpy().reshape(M, T, 6, 32)
    sc_np = scales_u16.reshape(M, T, 6)

    hdr_u16 = np.zeros((M, T, 8), dtype="<u2")
    hdr_u16[:, :, :6] = sc_np
    hdr_bytes = hdr_u16.view(np.uint8).reshape(M, T, 16)

    if bits == 4:
        u4 = (q_np.astype(np.int16) & 0xF).astype(np.uint8)
        pairs = u4[:, :, :, 0::2] | (u4[:, :, :, 1::2] << 4)
        payload_bytes = pairs.reshape(M, T, 96)
    else:
        payload_bytes = q_np.view(np.uint8).reshape(M, T, 192)

    return np.concatenate([hdr_bytes, payload_bytes], axis=-1).tobytes(), w_base


def float_to_u16_rshift(val: float) -> Tuple[int, int]:
    """Express positive float `val` as mant * 2^(-rshift) with mant in [0..65535], rshift in [0..47]."""
    if val <= 0.0:
        return 0, 0
    exp_f = math.floor(math.log2(65535.49 / val))
    rshift = max(0, min(47, exp_f))
    mant = min(65535, int(round(val * (1 << rshift))))
    return mant, rshift


def hw_rsqrt_norm(mean_sq_int: int) -> Tuple[int, int]:
    """
    Exact scale-invariant 1/sqrt(mean_sq_int) = mant_u16 * 2^(-rsh) where mant_u16 in [16384..32768].
    Matches 192-entry LUT in hardware with full 64-bit dynamic range (zero shift collapse on outliers).
    """
    m_val = max(1, int(mean_sq_int))
    msb = m_val.bit_length() - 1
    even_k = msb & ~1
    mant8 = ((m_val << (6 - even_k)) if even_k <= 6 else (m_val >> (even_k - 6))) & 0xFF
    rom_idx = max(0, mant8 - 64)
    x = (64.0 + rom_idx) / 64.0
    lut_val = int(round(32768.0 / math.sqrt(x)))  # [16384 .. 32768] = 2^15 / sqrt(x)
    # 1/sqrt(m_val) = (lut_val / 32768) * 2^(-(msb>>1)) = lut_val * 2^(-(15 + (msb>>1)))
    return lut_val, 15 + (msb >> 1)


def sym_round_rshift(v: np.ndarray | int, k: int):
    """Exact bias-free round-to-nearest-tie-away-from-zero for 2's complement arithmetic shift."""
    if k <= 0:
        return v
    half = 1 << (k - 1)
    if isinstance(v, (int, np.integer)):
        iv = int(v)
        return (iv + (half if iv >= 0 else half - 1)) >> k
    return (v + np.where(v >= 0, half, half - 1)) >> k


def hw_rmsnorm_i32(x_i32: np.ndarray, gamma_q8: np.ndarray) -> Tuple[np.ndarray, int]:
    """Scale-invariant RMSNorm preserving all 32 bits of Q19.12 input x and Q11.12 output norm."""
    x64 = x_i32.astype(np.int64)
    sum_sq = int(np.sum(x64 * x64))
    mean_sq = (sum_sq * 29127) >> 24
    inv_mant, inv_rsh = hw_rsqrt_norm(mean_sq)

    # Compute xhat = round(x_i32 * inv_rms) in Q11.12 (inv_rsh >= 15 -> sh >= 3)
    sh_to_q12 = inv_rsh - 12
    xhat_q12 = sym_round_rshift(x64 * inv_mant, sh_to_q12)
    # xhat_q12 (2^12) * gamma_q8 (2^8) = 2^20 -> shift 8 -> norm in Q15.12 (1.0 = 4096)
    norm_val = sym_round_rshift(xhat_q12 * gamma_q8.astype(np.int64), 8)
    max_abs = int(np.max(np.abs(norm_val)))
    if max_abs == 0:
        return np.zeros_like(norm_val, dtype=np.int8), 1
    quant_mult = (127 << 24) // max_abs
    q_sh = sym_round_rshift(norm_val * quant_mult, 24)
    return np.clip(q_sh, -127, 127).astype(np.int8), max_abs


def hw_quant_any(x_int: np.ndarray) -> Tuple[np.ndarray, int]:
    """Dynamic INT8 quantization of Q(N).8 signed array (24-bit fractional precision)."""
    max_abs = int(np.max(np.abs(x_int)))
    if max_abs == 0:
        return np.zeros_like(x_int, dtype=np.int8), 1
    quant_mult = (127 << 24) // max_abs
    q_sh = sym_round_rshift(x_int.astype(np.int64) * quant_mult, 24)
    return np.clip(q_sh, -127, 127).astype(np.int8), max_abs


def prepare_gemv(packed: bytes, M: int, K: int, bits: int):
    T = K // 192
    stride = 16 + (96 if bits == 4 else 192)
    arr = np.frombuffer(packed, dtype=np.uint8).reshape(M, T, stride)
    sc_u16 = arr[:, :, :16].view(np.uint16)[:, :, :6].reshape(M, T * 6)
    rshift = (sc_u16 >> 12).astype(np.int64)
    umant = (sc_u16 & 0x0FFF).astype(np.int64)
    if bits == 4:
        pairs = arr[:, :, 16:].reshape(M, T, 6, 16)
        lo = (pairs & 0x0F).astype(np.int8)
        lo = np.where(lo >= 8, lo - 16, lo)
        hi = (pairs >> 4).astype(np.int8)
        hi = np.where(hi >= 8, hi - 16, hi)
        w_q = np.empty((M, T, 6, 32), dtype=np.int8)
        w_q[:, :, :, 0::2] = lo
        w_q[:, :, :, 1::2] = hi
        w_q = w_q.reshape(M, K)
    else:
        w_q = arr[:, :, 16:].view(np.int8).reshape(M, K)
    return w_q, rshift, umant


def run_gemv_hw(
    w_tuple, q_x: np.ndarray, w_mant: int, w_rsh: int, m_x: int, dest_frac: int, act_frac: int = 8
) -> np.ndarray:
    """
    Fast GPU-backed or numpy integer MAC matching rtl/ddr3_q4_mac32 + 1-DSP post-scaler:
      post_scale = (W_base / 256) * (M_x / (127 * 2^act_frac)) * 2^dest_frac
    """
    w_t, rshift_t, umant_t = w_tuple
    if isinstance(w_t, torch.Tensor):
        qx_t = torch.from_numpy(q_x.astype(np.int16)).to(w_t.device)
        M, K = w_t.shape
        dots = (w_t.reshape(M, K // 32, 32).to(torch.int32) * qx_t.reshape(1, K // 32, 32).to(torch.int32)).sum(dim=-1, dtype=torch.int64)
        scaled = (dots * umant_t) << 8
        term = scaled >> rshift_t
        row_acc = term.sum(dim=-1).cpu().numpy()
    else:
        M, K = w_t.shape
        dots = np.sum(w_t.astype(np.int64).reshape(M, K // 32, 32) * q_x.astype(np.int64).reshape(1, K // 32, 32), axis=-1)
        row_acc = np.sum(((dots * umant_t) << 8) >> rshift_t, axis=-1)

    exact_scale = (w_mant * (2.0 ** (-w_rsh))) * (float(m_x) * float(1 << dest_frac)) / (256.0 * float(1 << act_frac) * 127.0)
    eff_mant, eff_rsh = float_to_u16_rshift(exact_scale)
    if eff_rsh > 16:
        pre_sh = eff_rsh - 24 if eff_rsh > 24 else 8
        eff_rsh_rem = eff_rsh - pre_sh
        acc_p = row_acc >> pre_sh
    else:
        eff_rsh_rem = eff_rsh
        acc_p = row_acc
    return sym_round_rshift(acc_p * eff_mant, eff_rsh_rem)


def hw_rope_inplace(vec: np.ndarray, pos: int, n_heads: int):
    sin_qtr = np.array([int(round(16384.0 * math.sin(k * math.pi / 2048.0))) for k in range(1025)], dtype=np.int64)
    inv_turns = [int(round(((ROPE_THETA ** (-i / 32.0)) / (2.0 * math.pi)) * (1 << 32))) for i in range(32)]
    v = vec.reshape(n_heads, 64)
    for i in range(32):
        phase32 = (pos * inv_turns[i]) & 0xFFFFFFFF
        quad = (phase32 >> 30) & 0x3
        qidx = (phase32 >> 20) & 0x3FF
        s_abs = int(sin_qtr[qidx])
        c_abs = int(sin_qtr[1024 - qidx])
        s_q, c_q = [(s_abs, c_abs), (c_abs, -s_abs), (-s_abs, -c_abs), (-c_abs, s_abs)][quad]
        x0 = v[:, i].astype(np.int64)
        x1 = v[:, i + 32].astype(np.int64)
        v[:, i] = np.clip(sym_round_rshift(x0 * c_q - x1 * s_q, 14), -32768, 32767).astype(np.int16)
        v[:, i + 32] = np.clip(sym_round_rshift(x1 * c_q + x0 * s_q, 14), -32768, 32767).astype(np.int16)


def eval_fp_vs_hw(prompt: str, max_new_tokens: int, lm_bits: int, w_bits: int = 4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_path = hf_hub_download(MODEL_ID, "config.json")
    tok_path = hf_hub_download(MODEL_ID, "tokenizer.json")
    wt_path = hf_hub_download(MODEL_ID, "model.safetensors")
    tok = Tokenizer.from_file(tok_path)
    state = load_safetensors_pure(wt_path)

    def to_dev_tuple(w_q, rshift, umant):
        return (
            torch.from_numpy(w_q).to(device),
            torch.from_numpy(rshift).to(device),
            torch.from_numpy(umant).to(device),
        )

    # FP32 reference check
    def fp_forward(token_ids):
        T = len(token_ids)
        emb = state["model.embed_tokens.weight"]
        x = emb[token_ids].clone()
        freqs = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
        ang = torch.outer(torch.arange(T).float(), freqs)
        cos = torch.cos(ang).repeat(1, 2)
        sin = torch.sin(ang).repeat(1, 2)

        def rot(t):
            return torch.cat((-t[..., HEAD_DIM // 2 :], t[..., : HEAD_DIM // 2]), dim=-1)

        def rms(t, g):
            return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5) * g

        for l in range(NUM_LAYERS):
            p = f"model.layers.{l}"
            h = rms(x, state[f"{p}.input_layernorm.weight"])
            q = (h @ state[f"{p}.self_attn.q_proj.weight"].T).view(T, NUM_Q_HEADS, HEAD_DIM)
            k = (h @ state[f"{p}.self_attn.k_proj.weight"].T).view(T, NUM_KV_HEADS, HEAD_DIM)
            v = (h @ state[f"{p}.self_attn.v_proj.weight"].T).view(T, NUM_KV_HEADS, HEAD_DIM)
            q = q * cos.unsqueeze(1) + rot(q) * sin.unsqueeze(1)
            k = k * cos.unsqueeze(1) + rot(k) * sin.unsqueeze(1)
            scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(3, 1)) / math.sqrt(HEAD_DIM)
            mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
            attn = torch.softmax(scores + mask, dim=-1)
            ctx = torch.einsum("hts,shd->thd", attn, v.repeat_interleave(3, 1)).reshape(T, HIDDEN_SIZE)
            x = x + (ctx @ state[f"{p}.self_attn.o_proj.weight"].T)
            h2 = rms(x, state[f"{p}.post_attention_layernorm.weight"])
            m = torch.nn.functional.silu(h2 @ state[f"{p}.mlp.gate_proj.weight"].T) * (h2 @ state[f"{p}.mlp.up_proj.weight"].T)
            x = x + (m @ state[f"{p}.mlp.down_proj.weight"].T)
        h_fin = rms(x, state["model.norm.weight"])
        return h_fin[-1] @ emb.T

    ids = tok.encode(prompt).ids
    fp_ids = list(ids)
    for _ in range(max_new_tokens):
        fp_ids.append(int(torch.argmax(fp_forward(fp_ids)).item()))
    print(f"[FP32       ] -> {tok.decode(fp_ids)!r}")

    # Quantize & load onto GPU for fast hardware integer verification
    t_q = time.perf_counter()
    layer_w = []
    for l in range(NUM_LAYERS):
        p = f"model.layers.{l}"
        mats = {}
        for kname, wkey in [
            ("q", f"{p}.self_attn.q_proj.weight"),
            ("k", f"{p}.self_attn.k_proj.weight"),
            ("v", f"{p}.self_attn.v_proj.weight"),
            ("o", f"{p}.self_attn.o_proj.weight"),
            ("g", f"{p}.mlp.gate_proj.weight"),
            ("u", f"{p}.mlp.up_proj.weight"),
            ("d", f"{p}.mlp.down_proj.weight"),
        ]:
            wt = state[wkey]
            b, wb = quantize_matrix_g32(wt, bits=w_bits)
            wm, wr = float_to_u16_rshift(wb)
            mats[kname] = (to_dev_tuple(*prepare_gemv(b, wt.shape[0], wt.shape[1], w_bits)), wm, wr)
        mats["gn1"] = np.clip(np.round(state[f"{p}.input_layernorm.weight"].numpy() * 256.0), -32767, 32767).astype(np.int16)
        mats["gn2"] = np.clip(np.round(state[f"{p}.post_attention_layernorm.weight"].numpy() * 256.0), -32767, 32767).astype(np.int16)
        layer_w.append(mats)

    emb_wt = state["model.embed_tokens.weight"]
    lm_bytes, lm_wbase = quantize_matrix_g32(emb_wt, bits=lm_bits)
    lm_wm, lm_wr = float_to_u16_rshift(lm_wbase)
    lm_dev = to_dev_tuple(*prepare_gemv(lm_bytes, VOCAB_SIZE, HIDDEN_SIZE, lm_bits))
    final_gam = np.clip(np.round(state["model.norm.weight"].numpy() * 256.0), -32767, 32767).astype(np.int16)
    print(f"Quantized Q4_G32 + LM{lm_bits} in {time.perf_counter() - t_q:.2f}s")

    sig_lut = np.array([int(round(65536.0 / (1.0 + math.exp(-k / 32.0)))) for k in range(256)], dtype=np.int64)
    exp_lut = np.array([int(round(65535.0 * math.exp(-k / 32.0))) for k in range(256)], dtype=np.int64)

    hw_ids = list(ids)
    kv_k = np.zeros((NUM_LAYERS, 128, NUM_KV_HEADS, HEAD_DIM), dtype=np.int16)
    kv_v = np.zeros((NUM_LAYERS, 128, NUM_KV_HEADS, HEAD_DIM), dtype=np.int16)

    def hw_step(tok_id: int, pos: int) -> int:
        # Embed token into Q19.12 (1.0 = 4096) signed INT32
        x_res = np.round(emb_wt[tok_id].numpy() * 4096.0).astype(np.int64)
        for l in range(NUM_LAYERS):
            lw = layer_w[l]
            q_x, m_x = hw_rmsnorm_i32(x_res, lw["gn1"])
            q_vec = np.clip(run_gemv_hw(lw["q"][0], q_x, lw["q"][1], lw["q"][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
            k_vec = np.clip(run_gemv_hw(lw["k"][0], q_x, lw["k"][1], lw["k"][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
            v_vec = np.clip(run_gemv_hw(lw["v"][0], q_x, lw["v"][1], lw["v"][2], m_x, 8, 12), -32767, 32767).astype(np.int16)

            hw_rope_inplace(q_vec, pos, NUM_Q_HEADS)
            hw_rope_inplace(k_vec, pos, NUM_KV_HEADS)
            kv_k[l, pos] = k_vec.reshape(NUM_KV_HEADS, HEAD_DIM)
            kv_v[l, pos] = v_vec.reshape(NUM_KV_HEADS, HEAD_DIM)

            qh = q_vec.reshape(NUM_Q_HEADS, HEAD_DIM).astype(np.int64)
            ctx = np.zeros((NUM_Q_HEADS, HEAD_DIM), dtype=np.int16)
            for h in range(NUM_Q_HEADS):
                kh = kv_k[l, : pos + 1, h // 3, :].astype(np.int64)
                vh = kv_v[l, : pos + 1, h // 3, :].astype(np.int64)
                scores = (kh @ qh[h]) >> 11
                diffs = np.maximum(0, int(np.max(scores)) - scores)
                weights = np.zeros(pos + 1, dtype=np.int64)
                for t_idx in range(pos + 1):
                    d = int(diffs[t_idx])
                    if d < 2048:
                        ei, ef = d >> 3, d & 7
                        e0 = int(exp_lut[ei])
                        e1 = 0 if ei == 255 else int(exp_lut[ei + 1])
                        weights[t_idx] = e0 - (((e0 - e1) * ef) >> 3)
                wsum = max(1, int(np.sum(weights)))
                probs = np.minimum(65535, (weights * ((65535 << 16) // wsum)) >> 16)
                ctx[h] = np.clip(sym_round_rshift(probs @ vh, 16), -32767, 32767).astype(np.int16)

            q_ctx, m_ctx = hw_quant_any(ctx.reshape(-1))
            o_delta = run_gemv_hw(lw["o"][0], q_ctx, lw["o"][1], lw["o"][2], m_ctx, 12, 8)
            x_res = x_res + o_delta

            q_h2, m_h2 = hw_rmsnorm_i32(x_res, lw["gn2"])
            g_vec = np.clip(run_gemv_hw(lw["g"][0], q_h2, lw["g"][1], lw["g"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
            u_vec = np.clip(run_gemv_hw(lw["u"][0], q_h2, lw["u"][1], lw["u"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)

            ga = np.abs(g_vec)
            ri = np.minimum(255, ga >> 3)
            rf = ga & 7
            s0 = sig_lut[ri]
            s1 = np.where(ri == 255, 65535, sig_lut[np.minimum(255, ri + 1)])
            sig_abs = np.where(ga >= 2048, 65535, s0 + (((s1 - s0) * rf) >> 3))
            sig_q16 = np.where(g_vec < 0, 65536 - sig_abs, sig_abs)
            silu_v = sym_round_rshift(g_vec * sig_q16, 16)
            sw = sym_round_rshift(silu_v * u_vec, 8)
            sw = np.clip(sw, -8388607, 8388607)

            q_sw, m_sw = hw_quant_any(sw)
            d_delta = run_gemv_hw(lw["d"][0], q_sw, lw["d"][1], lw["d"][2], m_sw, 12, 8)
            x_res = x_res + d_delta

        q_fin, m_fin = hw_rmsnorm_i32(x_res, final_gam)
        logits = run_gemv_hw(lm_dev, q_fin, lm_wm, lm_wr, m_fin, 8, 12)
        return int(np.argmax(logits))

    nxt = 0
    for p_idx, tid in enumerate(hw_ids):
        nxt = hw_step(tid, p_idx)
    hw_ids.append(nxt)
    for _ in range(max_new_tokens - 1):
        nxt = hw_step(nxt, len(hw_ids) - 1)
        hw_ids.append(nxt)
    print(f"[HW Q{w_bits}+LM{lm_bits} ] -> {tok.decode(hw_ids)!r}")


def pack_desc_u64(addr: int, w_base: float, mode_q8: int) -> int:
    wm, wr = float_to_u16_rshift(w_base)
    return (addr & 0x0FFF_FFFF) | ((wm & 0xFFFF) << 28) | ((wr & 0x3F) << 44) | ((mode_q8 & 1) << 50)


def export_ddr3_image(out_dir: str = "rtl_weights", w_bits: int = 8, lm_bits: int = 8):
    """Export SmolLM2-135M-Instruct weights + 242-beat DDR3L descriptor header + tokenizer."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tok_path = hf_hub_download(MODEL_ID, "tokenizer.json")
    wt_path = hf_hub_download(MODEL_ID, "model.safetensors")
    (out_p / "tokenizer.json").write_bytes(Path(tok_path).read_bytes())

    t0 = time.perf_counter()
    print(f"Loading & quantizing {MODEL_ID} (weights=Q{w_bits}_G32, lm=Q{lm_bits}_G32)...")
    state = load_safetensors_pure(wt_path)

    # Single contiguous bytearray aligned cleanly to 256 MB address map starting @ 0x0000_0000
    # Layout: [0x0000..0x0F20] Header (242 beats), [0x1000..] Gammas, Weights, Tied Embed/LM
    chunks = []
    cursor = 0x1000  # Leave 4 KB header block at 0x0000_0000..0x0000_0FFF

    def append_block(data: bytes) -> int:
        nonlocal cursor
        addr = cursor
        pad = (-len(data)) & 0xF
        if pad:
            data = data + (b"\x00" * pad)
        # Align each matrix to 4 KB for peak DDR3 page locality and zero partial overlap
        page_pad = (-len(data)) & 0xFFF
        padded = data + (b"\x00" * page_pad)
        chunks.append(padded)
        cursor += len(padded)
        return addr

    # 1. Final RMSNorm gammas
    final_gam = np.clip(np.round(state["model.norm.weight"].numpy() * 256.0), -32767, 32767).astype("<i2")
    addr_final_gam = append_block(final_gam.tobytes())

    # 2. 30 Transformer layers
    descs = []
    for l in range(NUM_LAYERS):
        p = f"model.layers.{l}"
        for wkey in (
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.mlp.gate_proj.weight",
            f"{p}.mlp.up_proj.weight",
            f"{p}.mlp.down_proj.weight",
        ):
            packed, wb = quantize_matrix_g32(state[wkey], bits=w_bits)
            addr_m = append_block(packed)
            descs.append(pack_desc_u64(addr_m, wb, 1 if w_bits == 8 else 0))

        gn1 = np.clip(np.round(state[f"{p}.input_layernorm.weight"].numpy() * 256.0), -32767, 32767).astype("<i2")
        gn2 = np.clip(np.round(state[f"{p}.post_attention_layernorm.weight"].numpy() * 256.0), -32767, 32767).astype("<i2")
        addr_g1 = append_block(gn1.tobytes())
        addr_g2 = append_block(gn2.tobytes())
        descs.append((addr_g1 & 0x0FFF_FFFF) | ((addr_g2 & 0x0FFF_FFFF) << 32))

    # 3. Tied Embeddings / LM Head
    emb_bytes, lm_wb = quantize_matrix_g32(state["model.embed_tokens.weight"], bits=lm_bits)
    addr_lm = append_block(emb_bytes)
    lm_wm, lm_wr = float_to_u16_rshift(lm_wb)
    lm_row_beats = (HIDDEN_SIZE // 192) * (13 if lm_bits == 8 else 7)
    lm_total_beats = VOCAB_SIZE * lm_row_beats

    assert cursor <= ADDR_KV_CACHE, f"Weight image grew to 0x{cursor:x}, overlapping KV cache @ 0x{ADDR_KV_CACHE:x}!"

    # Build 4 KB Header block (242 active beats padded to 4096 bytes)
    hdr = bytearray(0x1000)
    struct.pack_into("<IIHBB", hdr, 0, 0x4D543133, addr_final_gam, lm_wm, lm_wr, 1 if lm_bits == 8 else 0)
    struct.pack_into("<IIH", hdr, 16, addr_lm, lm_total_beats, lm_row_beats)
    for i, d64 in enumerate(descs):
        struct.pack_into("<QQ", hdr, (i + 2) * 16, d64, 0)

    bin_name = f"smollm2_135m_q{w_bits}_lm{lm_bits}.bin"
    bin_path = out_p / bin_name
    with open(bin_path, "wb") as f:
        f.write(hdr)
        for ch in chunks:
            f.write(ch)

    kv_end = ADDR_KV_CACHE + (NUM_LAYERS * NUM_KV_HEADS * 2 * 2048 * 128)
    print(f"Exported {bin_path} ({cursor / (1024*1024):.2f} MiB weights + header) in {time.perf_counter()-t0:.2f}s")
    print(f"Memory map: weights=0x00000000..0x{cursor:08x}, KV=0x{ADDR_KV_CACHE:08x}..0x{kv_end:08x} (< 256 MiB OK)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--out-dir", default="rtl_weights")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--lm-bits", type=int, default=4, choices=(4, 8))
    parser.add_argument("--w-bits", type=int, default=8, choices=(4, 8))
    args = parser.parse_args()
    if args.eval:
        eval_fp_vs_hw(args.prompt, args.tokens, args.lm_bits, args.w_bits)
    if args.export:
        export_ddr3_image(args.out_dir, args.w_bits, args.lm_bits)
