"""Bit-exact reference of one RTL STEP (Q4_G32 + LM8) with per-layer K/V dump.

Usage: python python/ref_step_dump.py [--toks 504 1500] [--pos 0] [--w-bits 4] [--lm-bits 8]
Writes build/ref_kv_tok<TOK>.npz with kv_k[30,3,64], kv_v[30,3,64] (int16, K post-RoPE, V raw),
x_att[30,576] and x_res[30,576] (int64, residual after attention and FFN), emb[576], token.
Embedding = RTL's: Q8-dequantised LM row (see tb/test_ddr3_llm.py decode_embed_q12).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import hf_hub_download  # noqa: E402

from python.export_smollm2_q4 import (  # noqa: E402
    FFN_SIZE, HEAD_DIM, HIDDEN_SIZE, MODEL_ID, NUM_KV_HEADS, NUM_LAYERS, NUM_Q_HEADS, VOCAB_SIZE,
    float_to_u16_rshift, hw_quant_any, hw_rmsnorm_i32, hw_rope_inplace, load_safetensors_pure,
    prepare_gemv, quantize_matrix_g32, run_gemv_hw, sym_round_rshift,
)

H = HIDDEN_SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toks", type=int, nargs="+", default=[504, 1500])
    ap.add_argument("--pos", type=int, default=0)
    ap.add_argument("--w-bits", type=int, default=4)
    ap.add_argument("--lm-bits", type=int, default=8)
    ap.add_argument("--out-dir", default="build")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_safetensors_pure(hf_hub_download(MODEL_ID, "model.safetensors"))
    dev = lambda t: tuple(torch.from_numpy(x).to(device) for x in t)

    layer_w = []
    for l in range(NUM_LAYERS):
        p = f"model.layers.{l}"
        m = {}
        for k, key in [("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                       ("o", "self_attn.o_proj"), ("g", "mlp.gate_proj"), ("u", "mlp.up_proj"), ("d", "mlp.down_proj")]:
            wt = state[f"{p}.{key}.weight"]
            b, wb = quantize_matrix_g32(wt, bits=a.w_bits)
            wm, wr = float_to_u16_rshift(wb)
            m[k] = (dev(prepare_gemv(b, wt.shape[0], wt.shape[1], a.w_bits)), wm, wr)
        q8 = lambda n: np.clip(np.round(state[f"{p}.{n}.weight"].numpy() * 256.0), -32767, 32767).astype(np.int16)
        m["gn1"], m["gn2"] = q8("input_layernorm"), q8("post_attention_layernorm")
        layer_w.append(m)

    emb_wt = state["model.embed_tokens.weight"]
    lm_bytes, lm_wb = quantize_matrix_g32(emb_wt, bits=a.lm_bits)
    lm_wm, lm_wr = float_to_u16_rshift(lm_wb)
    lm_np = prepare_gemv(lm_bytes, VOCAB_SIZE, H, a.lm_bits)
    lm_dev = dev(lm_np)
    final_gam = np.clip(np.round(state["model.norm.weight"].numpy() * 256.0), -32767, 32767).astype(np.int16)

    def decode_embed_q12(tok_id):  # RTL embedding (identical to tb/test_ddr3_llm.py)
        w_q, rsh, um = lm_np
        row_q = w_q[tok_id].astype(np.int64).reshape(H // 32, 32)
        um_g = um[tok_id].astype(np.int64).reshape(H // 32, 1)
        rs_g = rsh[tok_id].astype(np.int64).reshape(H // 32, 1)
        ext = (row_q * um_g * lm_wm) << 12
        tot = rs_g + lm_wr
        half = 1 << (tot - 1)
        return ((ext + np.where(ext >= 0, half, half - 1)) >> tot).reshape(-1)

    sig_lut = np.array([int(round(65536.0 / (1.0 + math.exp(-k / 32.0)))) for k in range(256)], dtype=np.int64)
    exp_lut = np.array([int(round(65535.0 * math.exp(-k / 32.0))) for k in range(256)], dtype=np.int64)

    def step(tok_id, pos, kv_k, kv_v):
        x_res = decode_embed_q12(tok_id)
        emb = x_res.copy()
        float_emb = np.round(emb_wt[tok_id].numpy() * 4096.0).astype(np.int64)
        print(f"  tok {tok_id}: max|rtl_emb - float_emb*4096| = {int(np.max(np.abs(emb - float_emb)))}")
        xs = []
        x_att = []
        contexts = []
        for l in range(NUM_LAYERS):
            lw = layer_w[l]
            q_x, m_x = hw_rmsnorm_i32(x_res, lw["gn1"])
            g = lambda k: np.clip(run_gemv_hw(lw[k][0], q_x, lw[k][1], lw[k][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
            q_vec, k_vec, v_vec = g("q"), g("k"), g("v")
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
                w = np.zeros(pos + 1, dtype=np.int64)
                for t in range(pos + 1):
                    d = int(diffs[t])
                    if d < 2048:
                        ei, ef = d >> 3, d & 7
                        e0 = int(exp_lut[ei])
                        e1 = 0 if ei == 255 else int(exp_lut[ei + 1])
                        w[t] = e0 - (((e0 - e1) * ef) >> 3)
                wsum = max(1, int(np.sum(w)))
                probs = np.minimum(65535, (w * ((65535 << 16) // wsum)) >> 16)
                ctx[h] = np.clip(sym_round_rshift(probs @ vh, 16), -32767, 32767).astype(np.int16)
            contexts.append(ctx.reshape(-1).copy())
            q_ctx, m_ctx = hw_quant_any(ctx.reshape(-1))
            x_res = x_res + run_gemv_hw(lw["o"][0], q_ctx, lw["o"][1], lw["o"][2], m_ctx, 12, 8)
            x_att.append(x_res.copy())
            q_h2, m_h2 = hw_rmsnorm_i32(x_res, lw["gn2"])
            gv = np.clip(run_gemv_hw(lw["g"][0], q_h2, lw["g"][1], lw["g"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
            uv = np.clip(run_gemv_hw(lw["u"][0], q_h2, lw["u"][1], lw["u"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
            ga = np.abs(gv)
            ri = np.minimum(255, ga >> 3)
            rf = ga & 7
            s0 = sig_lut[ri]
            s1 = np.where(ri == 255, 65535, sig_lut[np.minimum(255, ri + 1)])
            sig_abs = np.where(ga >= 2048, 65535, s0 + (((s1 - s0) * rf) >> 3))
            sig_q16 = np.where(gv < 0, 65536 - sig_abs, sig_abs)
            silu = sym_round_rshift(gv * sig_q16, 16)
            sw = np.clip(sym_round_rshift(silu * uv, 8), -8388607, 8388607)
            q_sw, m_sw = hw_quant_any(sw)
            x_res = x_res + run_gemv_hw(lw["d"][0], q_sw, lw["d"][1], lw["d"][2], m_sw, 12, 8)
            xs.append(x_res.copy())
        q_fin, m_fin = hw_rmsnorm_i32(x_res, final_gam)
        logits = run_gemv_hw(lm_dev, q_fin, lm_wm, lm_wr, m_fin, 8, 12)
        return int(np.argmax(logits)), np.array(xs), np.array(x_att), emb, np.array(contexts)

    Path(a.out_dir).mkdir(exist_ok=True)
    for tok in a.toks:
        kv_k = np.zeros((NUM_LAYERS, a.pos + 1, NUM_KV_HEADS, HEAD_DIM), dtype=np.int16)
        kv_v = np.zeros_like(kv_k)
        t, xs, x_att, emb, contexts = step(tok, a.pos, kv_k, kv_v)
        print(f"REF tok={tok} pos={a.pos} -> token {t}")
        np.savez(Path(a.out_dir) / f"ref_kv_tok{tok}.npz", token=t, kv_k=kv_k[:, a.pos], kv_v=kv_v[:, a.pos], x_res=xs, x_att=x_att, emb=emb, ctx=contexts)


if __name__ == "__main__":
    main()
