"""Real-weight (SmolLM2 Q4_G32+LM8 .bin) 2-layer STEP(tok,pos0) vs Python ints; reports first deviating stage.
Compact image: layers 0,1 + final gamma + LM row 0 := real embedding row of REAL_TOK (sim token = 0)."""
import math
import os
import struct
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from python.export_smollm2_q4 import (  # noqa: E402
    float_to_u16_rshift, hw_quant_any, hw_rmsnorm_i32, hw_rope_inplace, prepare_gemv, run_gemv_hw,
)

H, FFN, KV, NL = 576, 1536, 192, 2
SIM_NL = int(os.environ.get("SIM_NL", "2"))
REAL_TOK = int(os.environ.get("REAL_TOK", "504"))
BIN = ROOT / "rtl_weights" / "smollm2_135m_q4_lm8.bin"
NAMES = [("q", H, H), ("k", KV, H), ("v", KV, H), ("o", H, H), ("g", FFN, H), ("u", FFN, H), ("d", H, FFN)]


def msize(M, K, bits):
    return M * (K // 192) * (16 + (96 if bits == 4 else 192))


def pad4k(n):
    return (n + 0xFFF) & ~0xFFF


def load_image():
    raw = np.memmap(BIN, dtype=np.uint8, mode="r")
    hdr = bytes(raw[:0x1000])
    magic, a_fg, lm_wm, lm_wr, lm_mode = struct.unpack_from("<IIHBB", hdr, 0)
    a_lm, lm_tot, lm_rb = struct.unpack_from("<IIH", hdr, 16)
    assert magic == 0x4D543133 and lm_mode == 1 and lm_rb == 39
    img = bytearray(0x1000)
    cur = 0x1000

    def put(data):
        nonlocal cur
        a = cur
        d = bytes(data)
        d += b"\0" * (pad4k(len(d)) - len(d))
        img.extend(d)
        cur += len(d)
        return a

    a_fg_n = put(raw[a_fg:a_fg + H * 2])
    final_gam = np.frombuffer(bytes(raw[a_fg:a_fg + H * 2]), dtype="<i2").copy()
    layers, descs = [], []
    for l in range(NL):
        mats = {}
        dl = []
        for i, (n, M, K) in enumerate(NAMES):
            d64, _ = struct.unpack_from("<QQ", hdr, (2 + l * 8 + i) * 16)
            addr, wm, wr, q8 = d64 & 0xFFFFFFF, (d64 >> 28) & 0xFFFF, (d64 >> 44) & 0x3F, (d64 >> 50) & 1
            assert q8 == 0
            blob = bytes(raw[addr:addr + msize(M, K, 4)])
            na = put(blob)
            dl.append((na & 0xFFFFFFF) | (wm << 28) | (wr << 44) | (q8 << 50))
            mats[n] = (prepare_gemv(blob, M, K, 4), wm, wr)
        d64, _ = struct.unpack_from("<QQ", hdr, (2 + l * 8 + 7) * 16)
        g1a, g2a = d64 & 0xFFFFFFF, (d64 >> 32) & 0xFFFFFFF
        g1 = np.frombuffer(bytes(raw[g1a:g1a + H * 2]), dtype="<i2").copy()
        g2 = np.frombuffer(bytes(raw[g2a:g2a + H * 2]), dtype="<i2").copy()
        n1, n2 = put(g1.tobytes()), put(g2.tobytes())
        dl.append(n1 | (n2 << 32))
        mats["gn1"], mats["gn2"] = g1, g2
        layers.append(mats)
        descs += dl
    # LM region: row 0 = real row of REAL_TOK, rows 1..15 zero (tiny LM head, argmax ignored)
    rb = lm_rb * 16
    row = bytes(raw[a_lm + REAL_TOK * rb:a_lm + (REAL_TOK + 1) * rb])
    NV = 16
    a_lm_n = put(row + b"\0" * (rb * (NV - 1)))
    struct.pack_into("<IIHBB", img, 0, magic, a_fg_n, lm_wm, lm_wr, 1)
    struct.pack_into("<IIH", img, 16, a_lm_n, NV * lm_rb, lm_rb)
    for i, d in enumerate(descs):
        struct.pack_into("<QQ", img, (i + 2) * 16, d, 0)
    assert len(img) < 8 * 1024 * 1024, len(img)
    lm_dev = prepare_gemv(row, 1, H, 8)
    return img, layers, final_gam, lm_dev, lm_wm, lm_wr


@cocotb.test()
async def test_realw(dut):
    img, layers, final_gam, lm_dev, lm_wm, lm_wr = load_image()
    words = np.frombuffer(bytes(img), dtype="<u8").reshape(-1, 2)
    mem_lo = dut.mem_lo
    for i in range(len(words)):
        lo, hi = int(words[i, 0]), int(words[i, 1])
        if lo or hi:
            mem_lo[i].value = (hi << 64) | lo
    cocotb.start_soon(Clock(dut.clk, 12, unit="ns").start())

    sig_lut = np.array([int(round(65536.0 / (1.0 + math.exp(-k / 32.0)))) for k in range(256)], dtype=np.int64)
    s16 = lambda x: x - 65536 if x & 0x8000 else x
    s32 = lambda x: x - 0x100000000 if x & 0x80000000 else x

    def decode_embed_q12():
        w_q, rsh, um = lm_dev
        row_q = w_q[0].astype(np.int64).reshape(H // 32, 32)
        um_g = um[0].astype(np.int64).reshape(H // 32, 1)
        rs_g = rsh[0].astype(np.int64).reshape(H // 32, 1)
        ext = (row_q * um_g * lm_wm) << 12
        tot = rs_g + lm_wr
        half = 1 << (tot - 1)
        return ((ext + np.where(ext >= 0, half, half - 1)) >> tot).reshape(-1)

    dbg = {k: [] for k in ["q_pre", "k_pre", "v_pre", "q_post", "k_post", "ctx", "res_o", "g_vec", "u_vec", "sw", "q_sw", "res_l",
                            "ctxq", "xn1", "xn2", "o_delta", "d_delta"]}
    x_res = decode_embed_q12()
    dbg["emb"] = x_res.copy()
    pos = 0
    for l in range(NL):
        lw = layers[l]
        q_x, m_x = hw_rmsnorm_i32(x_res, lw["gn1"])
        dbg["xn1"].append((q_x.copy(), m_x))
        gg = lambda k, d=12: np.clip(run_gemv_hw(lw[k][0], q_x, lw[k][1], lw[k][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
        q_vec, k_vec, v_vec = gg("q"), gg("k"), gg("v")
        dbg["q_pre"].append(q_vec.copy()); dbg["k_pre"].append(k_vec.copy()); dbg["v_pre"].append(v_vec.copy())
        hw_rope_inplace(q_vec, pos, 9)
        hw_rope_inplace(k_vec, pos, 3)
        dbg["q_post"].append(q_vec.copy()); dbg["k_post"].append(k_vec.copy())
        ctx = np.zeros((9, 64), dtype=np.int16)
        vh = v_vec.reshape(3, 64).astype(np.int64)
        for h in range(9):
            pv = 65535 * vh[h // 3]; ctx[h] = np.clip((pv + np.where(pv >= 0, 32768, 32767)) >> 16, -32767, 32767)  # single elem: probs=65535 (see ref)
        dbg["ctx"].append(ctx.reshape(-1).copy())
        q_ctx, m_ctx = hw_quant_any(ctx.reshape(-1).astype(np.int64) << 4)
        dbg["ctxq"].append((q_ctx.copy(), m_ctx))
        od = run_gemv_hw(lw["o"][0], q_ctx, lw["o"][1], lw["o"][2], m_ctx, 12, 12)
        dbg["o_delta"].append(od.copy())
        x_res = x_res + od
        dbg["res_o"].append(x_res.copy())
        q_h2, m_h2 = hw_rmsnorm_i32(x_res, lw["gn2"])
        dbg["xn2"].append((q_h2.copy(), m_h2))
        g_vec = np.clip(run_gemv_hw(lw["g"][0], q_h2, lw["g"][1], lw["g"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
        u_vec = np.clip(run_gemv_hw(lw["u"][0], q_h2, lw["u"][1], lw["u"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
        dbg["g_vec"].append(g_vec.copy()); dbg["u_vec"].append(u_vec.copy())
        ga = np.abs(g_vec)
        ri = np.minimum(255, ga >> 3); rf = ga & 7
        s0 = sig_lut[ri]
        s1 = np.where(ri == 255, 65535, sig_lut[np.minimum(255, ri + 1)])
        sig_abs = np.where(ga >= 2048, 65535, s0 + (((s1 - s0) * rf) >> 3))
        sig_q16 = np.where(g_vec < 0, 65536 - sig_abs, sig_abs)
        sp = g_vec * sig_q16
        sil = (sp + np.where(sp >= 0, 32768, 32767)) >> 16
        upp = sil * u_vec
        sw = np.clip((upp + np.where(upp >= 0, 128, 127)) >> 8, -8388607, 8388607)
        dbg["sw"].append(sw.copy())
        q_sw, m_sw = hw_quant_any(sw)
        dbg["q_sw"].append((q_sw.copy(), m_sw))
        dd = run_gemv_hw(lw["d"][0], q_sw, lw["d"][1], lw["d"][2], m_sw, 12, 8)
        dbg["d_delta"].append(dd.copy())
        x_res = x_res + dd
        dbg["res_l"].append(x_res.copy())

    ref = np.load(ROOT / "build" / f"ref_kv_tok{REAL_TOK}.npz")
    for l in range(NL):
        assert np.array_equal(ref["kv_k"][l].reshape(-1), dbg["k_post"][l].astype(np.int16)), f"py k L{l} != ref npz"
        assert np.array_equal(ref["kv_v"][l].reshape(-1), dbg["v_pre"][l].astype(np.int16)), f"py v L{l} != ref npz"
        assert np.array_equal(ref["x_res"][l], dbg["res_l"][l]), f"py x_res L{l} != ref npz"
    dut._log.info("local py model == build/ref_kv npz for layers 0,1 (k, v, x_res)")

    dut.inj_rd_en.value = 0; dut.inj_wr_en.value = 0; dut.inj_rd_burst.value = 0; dut.inj_rd_where.value = 0
    dut.inj_rd_resp.value = 0; dut.inj_wr_burst.value = 0; dut.inj_wr_resp.value = 0
    dut.rst_n.value = 0; dut.infer_req_valid.value = 0; dut.infer_req_token.value = 0; dut.infer_req_pos.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.infer_req_token.value = 0
    dut.infer_req_pos.value = 0
    dut.infer_req_valid.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.infer_req_valid.value = 0

    log = dut._log
    bad = []

    def cmp(name, ly, rtl, pyv):
        rtl = np.asarray(rtl, dtype=np.int64); pyv = np.asarray(pyv, dtype=np.int64)
        d = np.abs(rtl - pyv)
        if d.max() != 0:
            i = int(np.argmax(d != 0))
            bad.append(name + f"[L{ly}]")
            log.info(f"MISMATCH {name} L{ly}: n_diff={int((d != 0).sum())}/{d.size} maxdiff={int(d.max())} first idx={i} rtl={int(rtl[i])} py={int(pyv[i])}")
        else:
            log.info(f"ok       {name} L{ly}")

    def s24(v):
        v &= 0xFFFFFF
        return v - 0x1000000 if v & 0x800000 else v

    cycles = 0
    prev_st = -1
    while int(dut.infer_resp_valid.value) == 0:
        await RisingEdge(dut.clk)
        cycles += 1
        s = int(dut.dbg_state.value)
        if s != prev_st:
            d = dut.dut
            ly = int(dut.dbg_layer.value)
            dst = int(d.cur_dest.value)
            if prev_st == 4 and s == 5:
                cmp("emb", 0, [s32(int(d.res_buf[i].value)) for i in range(H)], dbg["emb"])
            elif prev_st == 11 and s == 12:
                cmp("q_pre", ly, [s16(int(d.q_buf[i].value)) for i in range(H)], dbg["q_pre"][ly])
                cmp("k_pre", ly, [s16(int(d.k_buf[i].value)) for i in range(KV)], dbg["k_pre"][ly])
                cmp("v_pre", ly, [s16(int(d.v_buf[i].value)) for i in range(KV)], dbg["v_pre"][ly])
            elif prev_st == 12 and s == 13:
                cmp("q_post", ly, [s16(int(d.q_buf[i].value)) for i in range(H)], dbg["q_post"][ly])
                cmp("k_post", ly, [s16(int(d.k_buf[i].value)) for i in range(KV)], dbg["k_post"][ly])
            elif prev_st == 13 and s == 8:
                cmp("ctx", ly, [s16(int(d.ctx_buf[i].value)) for i in range(H)], dbg["ctx"][ly])
            elif prev_st == 11 and dst == 3 and s == 6:
                cmp("res_after_o", ly, [s32(int(d.res_buf[i].value)) for i in range(H)], dbg["res_o"][ly])
            elif prev_st == 14 and s == 10:
                cmp("gate", ly, [s16(int(d.u_silu.gate_buf[i].value)) for i in range(FFN)], dbg["g_vec"][ly])
                cmp("swiglu", ly, [s24(int(d.u_silu.swiglu_buf[i].value)) for i in range(FFN)], dbg["sw"][ly])
                rm = int(d.active_mx.value)
                if rm != dbg["q_sw"][ly][1]:
                    bad.append("m_sw")
                    log.info(f"MISMATCH m_sw L{ly}: rtl={rm} py={dbg['q_sw'][ly][1]}")
            elif prev_st == 11 and dst == 6 and s in (5, 7):
                ly_res = (ly - 1) if s == 5 else ly
                cmp("res_after_down", ly_res, [s32(int(d.res_buf[i].value)) for i in range(H)], dbg["res_l"][ly_res])
            prev_st = s
        if SIM_NL > 2 and int(dut.dbg_layer.value) >= 2:
            break
        assert cycles < 3_000_000, "timeout"
    log.info(f"done in {cycles} cycles; mismatching stages (in order): {bad}")
    assert not bad, f"first deviating stage: {bad[0]}"
