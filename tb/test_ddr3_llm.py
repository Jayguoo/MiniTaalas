import os
import math
import struct
import sys
from pathlib import Path

import cocotb
import numpy as np
import torch
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python.export_smollm2_q4 import (
    float_to_u16_rshift,
    hw_quant_any,
    hw_rmsnorm_i32,
    hw_rope_inplace,
    prepare_gemv,
    quantize_matrix_g32,
    run_gemv_hw,
)


def pack_desc_u64(addr: int, w_base: float, mode_q8: int) -> int:
    wm, wr = float_to_u16_rshift(w_base)
    return (addr & 0x0FFF_FFFF) | ((wm & 0xFFFF) << 28) | ((wr & 0x3F) << 44) | ((mode_q8 & 1) << 50)


@cocotb.test()
async def test_request_bounds(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.infer_req_valid.value = 0
    dut.inj_rd_en.value = 0
    dut.inj_wr_en.value = 0
    for token, pos, valid in ((576, 0, False), (65535, 0, False), (0, 2048, False),
                              (0, 65535, False), (575, 2047, True)):
        dut.rst_n.value = 0
        for _ in range(5):
            await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.rst_n.value = 1
        dut.infer_req_token.value = token
        dut.infer_req_pos.value = pos
        dut.infer_req_valid.value = 1
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.infer_req_valid.value = 0
        if valid:
            assert not int(dut.infer_resp_valid.value)
            for _ in range(20):
                await RisingEdge(dut.clk)
                await FallingEdge(dut.clk)
                if int(dut.dbg_rd_bursts.value):
                    break
            assert int(dut.dbg_rd_bursts.value) > 0
        else:
            assert int(dut.infer_resp_valid.value)
            assert int(dut.infer_resp_error.value) == 1
            assert int(dut.infer_resp_token.value) == 0xffff
            assert int(dut.dbg_rd_bursts.value) == 0
            assert int(dut.dbg_wr_bursts.value) == 0
            assert int(dut.error_sticky.value) == 0


@cocotb.test()
async def test_invalid_then_valid_request_without_reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    dut.infer_req_valid.value = 0
    dut.inj_rd_en.value = 0
    dut.inj_wr_en.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.infer_req_valid.value = 1
    dut.infer_req_token.value = 0
    dut.infer_req_pos.value = 2048
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    assert int(dut.infer_resp_valid.value) == 1
    assert int(dut.infer_resp_error.value) == 1
    assert int(dut.infer_resp_token.value) == 0xffff
    assert int(dut.dbg_rd_bursts.value) == 0
    assert int(dut.dbg_wr_bursts.value) == 0
    dut.infer_req_token.value = 575
    dut.infer_req_pos.value = 2047
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.infer_req_valid.value = 0
    assert int(dut.infer_resp_valid.value) == 0
    for _ in range(20):
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        if int(dut.dbg_rd_bursts.value):
            break
    assert int(dut.dbg_rd_bursts.value) > 0
    assert int(dut.error_sticky.value) == 0


@cocotb.test()
async def test_poisoned_header_drains_and_recovers(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    dut.infer_req_valid.value = 0
    dut.inj_wr_en.value = 0
    dut.inj_rd_en.value = 1
    dut.inj_rd_burst.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    for resp in (2, 3):
        for where in (0, 1, 2):
            dut.inj_rd_resp.value = resp
            dut.inj_rd_where.value = where
            dut.infer_req_token.value = 0
            dut.infer_req_pos.value = 0
            dut.infer_req_valid.value = 1
            await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            dut.infer_req_valid.value = 0
            for _ in range(500):
                await RisingEdge(dut.clk)
                await FallingEdge(dut.clk)
                if int(dut.infer_resp_valid.value):
                    break
            else:
                assert False, f"header error hung: resp={resp} where={where}"
            assert int(dut.infer_resp_error.value) == 1
            assert int(dut.infer_resp_token.value) == 0xffff
            assert int(dut.error_sticky.value) == 1
            assert int(dut.dbg_rd_bursts.value) == 1
            assert int(dut.dbg_wr_bursts.value) == 0
            assert not int(dut.busy.value)
            assert not int(dut.rd_active.value)
            assert not int(dut.m_axi_rvalid.value)


@cocotb.test()
async def test_ddr3_seq_axi_2layer_bitexact(dut):
    """
    Fast C++-backed Verilator simulation of ddr3_seq_axi (2 layers, H=576, FFN=1536,
    9Q/3KV GQA, half-RoPE, SwiGLU, RMSNorm, Q4+Q8 mixed matrices, 576-vocab tied LM)
    over 2 autoregressive steps (pos=0, pos=1), verified bit-exact against Python ref!
    """
    H = 576
    FFN = 1536
    KV = 192
    NL = 2
    V = 576

    torch.manual_seed(42)
    np.random.seed(42)

    mem_img = bytearray(8 * 1024 * 1024)

    def write_bytes(base_addr: int, data: bytes):
        assert (base_addr & 0xF) == 0
        mem_img[base_addr : base_addr + len(data)] = data

    emb_w = torch.randn(V, H) * 0.25
    final_gam_i16 = np.clip(np.round((torch.rand(H) * 2.0 + 0.5).numpy() * 256.0), -32767, 32767).astype(np.int16)

    lm_bytes, lm_wb = quantize_matrix_g32(emb_w, bits=8)
    lm_wm, lm_wr = float_to_u16_rshift(lm_wb)
    lm_row_beats = (H // 192) * 13
    lm_total_beats = V * lm_row_beats

    addr_cursor = 0x0001_0000
    addr_final_gam = addr_cursor
    write_bytes(addr_final_gam, final_gam_i16.astype("<i2").tobytes())
    addr_cursor += 0x1000

    addr_lm = addr_cursor
    write_bytes(addr_lm, lm_bytes)
    addr_cursor = (addr_cursor + len(lm_bytes) + 0xFFF) & ~0xFFF

    layers = []
    header_descs = []
    for l in range(NL):
        q_bits = 8 if l == 1 else 4
        mats = {}
        descs = []
        for name, (M, K), b in [
            ("q", (H, H), q_bits),
            ("k", (KV, H), q_bits),
            ("v", (KV, H), q_bits),
            ("o", (H, H), q_bits),
            ("g", (FFN, H), 4),
            ("u", (FFN, H), 4),
            ("d", (H, FFN), 4),
        ]:
            wt = torch.randn(M, K) * 0.08
            packed, wb = quantize_matrix_g32(wt, bits=b)
            wm, wr = float_to_u16_rshift(wb)
            write_bytes(addr_cursor, packed)
            descs.append(pack_desc_u64(addr_cursor, wb, 1 if b == 8 else 0))
            mats[name] = (prepare_gemv(packed, M, K, b), wm, wr, b)
            addr_cursor = (addr_cursor + len(packed) + 0xFFF) & ~0xFFF

        gn1_i16 = np.clip(np.round((torch.rand(H) * 2.0 + 0.3).numpy() * 256.0), -32767, 32767).astype(np.int16)
        gn2_i16 = np.clip(np.round((torch.rand(H) * 2.0 + 0.3).numpy() * 256.0), -32767, 32767).astype(np.int16)
        addr_g1 = addr_cursor
        write_bytes(addr_g1, gn1_i16.astype("<i2").tobytes())
        addr_cursor += 0x1000
        addr_g2 = addr_cursor
        write_bytes(addr_g2, gn2_i16.astype("<i2").tobytes())
        addr_cursor += 0x1000
        descs.append((addr_g1 & 0x0FFF_FFFF) | ((addr_g2 & 0x0FFF_FFFF) << 32))
        header_descs.extend(descs)
        mats["gn1"] = gn1_i16
        mats["gn2"] = gn2_i16
        layers.append(mats)

    struct.pack_into("<IIHBB", mem_img, 0, 0x4D543133, addr_final_gam, lm_wm, lm_wr, 1)
    struct.pack_into("<IIH", mem_img, 16, addr_lm, lm_total_beats, lm_row_beats)
    for i, d64 in enumerate(header_descs):
        struct.pack_into("<QQ", mem_img, (i + 2) * 16, d64, 0)

    # Preload SV mem_lo directly once via slice/words? Even faster: write only non-zero 16-byte words before reset!
    # Also note PLUSARG +DDR3_HEX isn't dynamically created before Vtop starts, so populate dut.mem_lo cleanly
    # ONLY for non-zero words or numpy view (~220k words in ~0.3s in cocotb loop? Let's write via numpy!).
    words_u64 = np.frombuffer(mem_img[:addr_cursor], dtype="<u8").reshape(-1, 2)
    mem_lo = dut.mem_lo
    for idx in range(len(words_u64)):
        lo = int(words_u64[idx, 0])
        hi = int(words_u64[idx, 1])
        if lo or hi:
            mem_lo[idx].value = (hi << 64) | lo

    cocotb.start_soon(Clock(dut.clk, 12, unit="ns").start())

    lm_dev = prepare_gemv(lm_bytes, V, H, 8)
    sig_lut = np.array([int(round(65536.0 / (1.0 + math.exp(-k / 32.0)))) for k in range(256)], dtype=np.int64)
    exp_lut = np.array([int(round(65535.0 * math.exp(-k / 32.0))) for k in range(256)], dtype=np.int64)
    kv_k = np.zeros((NL, 16, 3, 64), dtype=np.int16)
    kv_v = np.zeros((NL, 16, 3, 64), dtype=np.int16)

    def decode_embed_q12(tok_id: int) -> np.ndarray:
        w_q, rsh, um = lm_dev
        row_q = w_q[tok_id].astype(np.int64).reshape(H // 32, 32)
        um_g = um[tok_id].astype(np.int64).reshape(H // 32, 1)
        rs_g = rsh[tok_id].astype(np.int64).reshape(H // 32, 1)
        ext = (row_q * um_g * lm_wm) << 12
        total_rsh = rs_g + lm_wr
        half = 1 << (total_rsh - 1)
        return ((ext + np.where(ext >= 0, half, half - 1)) >> total_rsh).reshape(-1)

    def s16(x: int) -> int:
        return x - 65536 if (x & 0x8000) else x

    def s32(x: int) -> int:
        return x - 0x100000000 if (x & 0x80000000) else x

    def py_step(tok_id: int, pos: int):
        dbg = {"eff": [], "res_l": [], "q_pre": [], "k_pre": [], "v_pre": [], "q_post": [], "k_post": [], "ctx": []}
        x_res = decode_embed_q12(tok_id)
        dbg["emb"] = x_res.copy()
        for l in range(NL):
            lw = layers[l]
            q_x, m_x = hw_rmsnorm_i32(x_res, lw["gn1"])
            dbg["eff"].append((l, 0, *float_to_u16_rshift((lw["q"][1] * (2.0 ** (-lw["q"][2]))) * (m_x * 256.0) / (256.0 * 4096.0 * 127.0))))
            dbg["eff"].append((l, 1, *float_to_u16_rshift((lw["k"][1] * (2.0 ** (-lw["k"][2]))) * (m_x * 256.0) / (256.0 * 4096.0 * 127.0))))
            dbg["eff"].append((l, 2, *float_to_u16_rshift((lw["v"][1] * (2.0 ** (-lw["v"][2]))) * (m_x * 256.0) / (256.0 * 4096.0 * 127.0))))
            q_vec = np.clip(run_gemv_hw(lw["q"][0], q_x, lw["q"][1], lw["q"][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
            k_vec = np.clip(run_gemv_hw(lw["k"][0], q_x, lw["k"][1], lw["k"][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
            v_vec = np.clip(run_gemv_hw(lw["v"][0], q_x, lw["v"][1], lw["v"][2], m_x, 8, 12), -32767, 32767).astype(np.int16)
            dbg["q_pre"].append(q_vec.copy())
            dbg["k_pre"].append(k_vec.copy())
            dbg["v_pre"].append(v_vec.copy())
            hw_rope_inplace(q_vec, pos, 9)
            hw_rope_inplace(k_vec, pos, 3)
            dbg["q_post"].append(q_vec.copy())
            dbg["k_post"].append(k_vec.copy())
            kv_k[l, pos] = k_vec.reshape(3, 64)
            kv_v[l, pos] = v_vec.reshape(3, 64)

            qh = q_vec.reshape(9, 64).astype(np.int64)
            ctx = np.zeros((9, 64), dtype=np.int16)
            for h in range(9):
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
                prod_v = probs @ vh
                ctx[h] = np.clip((prod_v + np.where(prod_v >= 0, 32768, 32767)) >> 16, -32767, 32767).astype(np.int16)
            dbg["ctx"].append(ctx.reshape(-1).copy())

            q_ctx, m_ctx = hw_quant_any(ctx.reshape(-1).astype(np.int64) << 4)
            dbg["eff"].append((l, 3, *float_to_u16_rshift((lw["o"][1] * (2.0 ** (-lw["o"][2]))) * (m_ctx * 4096.0) / (256.0 * 4096.0 * 127.0))))
            x_res = x_res + run_gemv_hw(lw["o"][0], q_ctx, lw["o"][1], lw["o"][2], m_ctx, 12, 12)
            dbg.setdefault("res_o", []).append(x_res.copy())

            q_h2, m_h2 = hw_rmsnorm_i32(x_res, lw["gn2"])
            dbg["eff"].append((l, 4, *float_to_u16_rshift((lw["g"][1] * (2.0 ** (-lw["g"][2]))) * (m_h2 * 256.0) / (256.0 * 4096.0 * 127.0))))
            dbg["eff"].append((l, 5, *float_to_u16_rshift((lw["u"][1] * (2.0 ** (-lw["u"][2]))) * (m_h2 * 256.0) / (256.0 * 4096.0 * 127.0))))
            g_vec = np.clip(run_gemv_hw(lw["g"][0], q_h2, lw["g"][1], lw["g"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
            u_vec = np.clip(run_gemv_hw(lw["u"][0], q_h2, lw["u"][1], lw["u"][2], m_h2, 8, 12), -32767, 32767).astype(np.int64)
            dbg.setdefault("g_vec", []).append(g_vec.copy())
            dbg.setdefault("u_vec", []).append(u_vec.copy())

            ga = np.abs(g_vec)
            ri = np.minimum(255, ga >> 3)
            rf = ga & 7
            s0 = sig_lut[ri]
            s1 = np.where(ri == 255, 65535, sig_lut[np.minimum(255, ri + 1)])
            sig_abs = np.where(ga >= 2048, 65535, s0 + (((s1 - s0) * rf) >> 3))
            sig_q16 = np.where(g_vec < 0, 65536 - sig_abs, sig_abs)
            sp = g_vec * sig_q16
            sil = (sp + np.where(sp >= 0, 32768, 32767)) >> 16
            up_p = sil * u_vec
            sw = np.clip((up_p + np.where(up_p >= 0, 128, 127)) >> 8, -8388607, 8388607)
            dbg.setdefault("sw", []).append(sw.copy())

            q_sw, m_sw = hw_quant_any(sw)
            dbg.setdefault("q_sw", []).append((q_sw.copy(), m_sw))
            dbg["eff"].append((l, 6, *float_to_u16_rshift((lw["d"][1] * (2.0 ** (-lw["d"][2]))) * (m_sw * 4096.0) / (256.0 * 256.0 * 127.0))))
            x_res = x_res + run_gemv_hw(lw["d"][0], q_sw, lw["d"][1], lw["d"][2], m_sw, 12, 8)
            dbg["res_l"].append(x_res.copy())

        q_fin, m_fin = hw_rmsnorm_i32(x_res, final_gam_i16)
        dbg["eff"].append((NL - 1, 7, *float_to_u16_rshift((lm_wm * (2.0 ** (-lm_wr))) * (m_fin * 256.0) / (256.0 * 4096.0 * 127.0))))
        logits = run_gemv_hw(lm_dev, q_fin, lm_wm, lm_wr, m_fin, 8, 12)
        dbg["logits"] = logits
        return int(np.argmax(logits)), dbg

    dut.inj_rd_en.value = 0
    dut.inj_wr_en.value = 0
    dut.inj_rd_burst.value = 0
    dut.inj_rd_where.value = 0
    dut.inj_rd_resp.value = 0
    dut.inj_wr_burst.value = 0
    dut.inj_wr_resp.value = 0
    dut.rst_n.value = 0
    dut.infer_req_valid.value = 0
    dut.infer_req_token.value = 0
    dut.infer_req_pos.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    debug_dump = os.environ.get("DBG_DUMP") == "1"
    tok_in = 7
    for pos in range(6):
        exp_tok, dbg = py_step(tok_in, pos)
        eff_map = {(l, dst): (m, r) for (l, dst, m, r) in dbg["eff"]}
        dut._log.info(f"Running RTL step pos={pos} tok_in={tok_in} (expected={exp_tok})...")
        if debug_dump:
            for base in (0, 256, 512):
                for i in range(H // 4):
                    dut.mem_dbg[base + i].value = 0
        await FallingEdge(dut.clk)
        dut.infer_req_token.value = tok_in
        dut.infer_req_pos.value = pos
        dut.infer_req_valid.value = 1
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.infer_req_valid.value = 0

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
                    rtl_emb = np.array([s32(int(d.res_buf[i].value)) for i in range(H)], dtype=np.int64)
                    assert np.max(np.abs(rtl_emb - dbg['emb'])) == 0
                elif prev_st == 10 and s == 11:
                    rm, rr = int(d.eff_mant.value), int(d.eff_rsh.value)
                    pm, pr = eff_map[(ly, dst)]
                    assert (rm, rr) == (pm, pr), f"eff mismatch pos={pos} L{ly} dest={dst}: RTL=({rm},{rr}) Py=({pm},{pr})"
                elif prev_st == 11 and s == 12:
                    rq = np.array([s16(int(d.q_buf[i].value)) for i in range(H)], dtype=np.int64)
                    rk = np.array([s16(int(d.k_buf[i].value)) for i in range(KV)], dtype=np.int64)
                    rv = np.array([s16(int(d.v_buf[i].value)) for i in range(KV)], dtype=np.int64)
                    assert np.max(np.abs(rq - dbg['q_pre'][ly])) == 0
                    assert np.max(np.abs(rk - dbg['k_pre'][ly])) == 0
                    assert np.max(np.abs(rv - dbg['v_pre'][ly])) == 0
                elif prev_st == 12 and s == 13:
                    rq = np.array([s16(int(d.q_buf[i].value)) for i in range(H)], dtype=np.int64)
                    rk = np.array([s16(int(d.k_buf[i].value)) for i in range(KV)], dtype=np.int64)
                    assert np.max(np.abs(rq - dbg['q_post'][ly])) == 0
                    assert np.max(np.abs(rk - dbg['k_post'][ly])) == 0
                elif prev_st == 13 and s == 8:
                    rc = np.array([s16(int(d.ctx_buf[i].value)) for i in range(H)], dtype=np.int64)
                    assert np.max(np.abs(rc - dbg['ctx'][ly])) == 0
                elif prev_st == 11 and dst == 3 and s == 6:
                    ro = np.array([s32(int(d.res_buf[i].value)) for i in range(H)], dtype=np.int64)
                    assert np.max(np.abs(ro - dbg['res_o'][ly])) == 0
                elif prev_st == 14 and s == 10:
                    def s24(v):
                        v = v & 0xFFFFFF
                        return v - 0x1000000 if (v & 0x800000) else v
                    rg = np.array([s16(int(d.u_silu.gate_buf[i].value)) for i in range(FFN)], dtype=np.int64)
                    rsw = np.array([s24(int(d.u_silu.swiglu_buf[i].value)) for i in range(FFN)], dtype=np.int64)
                    assert np.max(np.abs(rg - dbg['g_vec'][ly])) == 0
                    assert np.max(np.abs(rsw - dbg['sw'][ly])) == 0
                    assert int(d.active_mx.value) == dbg['q_sw'][ly][1]
                elif prev_st == 11 and dst == 6 and s in (5, 7):
                    ly_res = (ly - 1) if s == 5 else ly
                    rr = np.array([s32(int(d.res_buf[i].value)) for i in range(H)], dtype=np.int64)
                    assert np.max(np.abs(rr - dbg['res_l'][ly_res])) == 0
                prev_st = s
            assert cycles < 600_000, f"Timeout at pos={pos} state={int(dut.dbg_state.value)} layer={int(dut.dbg_layer.value)}"

        got_tok = int(dut.infer_resp_token.value)
        got_cyc = int(dut.infer_resp_cycles.value)
        dut._log.info(f"pos={pos}: bit-exact match out={got_tok} (exp={exp_tok}) in {got_cyc} cycles")
        assert got_tok == exp_tok, f"Token mismatch at pos={pos}: RTL={got_tok} vs Python={exp_tok}"
        for base, key in ((0, "res_o"), (256, "res_l"), (512, "ctx")):
            words = [int(dut.mem_dbg[base + i].value) for i in range(H // 4)]
            if debug_dump:
                values = np.array([s32((word >> (32 * j)) & 0xffffffff)
                                   for word in words for j in range(4)], dtype=np.int64)
                np.testing.assert_array_equal(values, dbg[key][0], err_msg=f"{key} pos={pos}")
            else:
                assert not any(words), f"debug region written with DBG_DUMP=0: {key}"
        for layer in range(NL):
            for group in range(3):
                for is_v, ref in ((0, kv_k), (1, kv_v)):
                    base = ((layer * 3 + group) << 15) | (is_v << 14) | (pos << 3)
                    words = [int(dut.mem_kv[base + i].value) for i in range(8)]
                    values = [s16((word >> (16 * j)) & 0xffff) for word in words for j in range(8)]
                    np.testing.assert_array_equal(values, ref[layer, pos, group])
        tok_in = got_tok

    assert int(dut.infer_resp_error.value) == 0 and int(dut.error_sticky.value) == 0, "clean run flagged error"
    recovery_expected, _ = py_step(7, 0)
    clean_rd = int(dut.dbg_rd_bursts.value)
    clean_wr = int(dut.dbg_wr_bursts.value)
    dut._log.info(f"clean step: {clean_rd} read bursts, {clean_wr} write bursts")
    assert clean_wr == 2 * 3 * NL + (432 if debug_dump else 0)

    async def run_step(tok, pos, limit=600_000):
        await FallingEdge(dut.clk)
        dut.infer_req_token.value = tok
        dut.infer_req_pos.value = pos
        dut.infer_req_valid.value = 1
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.infer_req_valid.value = 0
        n = 0
        while True:
            await RisingEdge(dut.clk)
            if int(dut.infer_resp_valid.value):
                return int(dut.infer_resp_token.value), int(dut.infer_resp_error.value)
            n += 1
            assert n < limit, f"DEADLOCK after injected error: state={int(dut.dbg_state.value)}"

    async def reset():
        dut.inj_rd_en.value = 0
        dut.inj_wr_en.value = 0
        dut.rst_n.value = 0
        for _ in range(5):
            await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        await RisingEdge(dut.clk)

    if debug_dump:
        # First dump follows six layer-0 KV writes; fault a debug response.
        await reset()
        dut.inj_wr_en.value = 1
        dut.inj_wr_burst.value = 6
        dut.inj_wr_resp.value = 2
        tok, err = await run_step(7, 0)
        assert err == 1 and tok == 0xFFFF and int(dut.error_sticky.value) == 1
        return

    # Full-length context: prefill KV for positions 0..2046, step at pos 2047, check ctx and KV write bit-exact.
    LAST = 2047
    rng = np.random.default_rng(2047)
    kv_k = rng.integers(-20, 21, size=(NL, 2048, 3, 64)).astype(np.int16)
    kv_v = rng.integers(-2000, 2001, size=(NL, 2048, 3, 64)).astype(np.int16)
    for layer in range(NL):
        for group in range(3):
            for is_v, arr in ((0, kv_k), (1, kv_v)):
                raw = np.frombuffer(arr[layer, :LAST, group].astype("<i2").tobytes(), dtype="<u8").reshape(-1, 2)
                base = ((layer * 3 + group) << 15) | (is_v << 14)
                for i in range(len(raw)):
                    dut.mem_kv[base + i].value = (int(raw[i, 1]) << 64) | int(raw[i, 0])
    exp_tok, dbg = py_step(7, LAST)
    dut._log.info(f"Running RTL step pos={LAST} (expected={exp_tok})...")
    await FallingEdge(dut.clk)
    dut.infer_req_token.value = 7
    dut.infer_req_pos.value = LAST
    dut.infer_req_valid.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.infer_req_valid.value = 0
    n, prev_st = 0, -1
    while int(dut.infer_resp_valid.value) == 0:
        await RisingEdge(dut.clk)
        n += 1
        assert n < 3_000_000, f"pos {LAST} timeout state={int(dut.dbg_state.value)} layer={int(dut.dbg_layer.value)}"
        s = int(dut.dbg_state.value)
        if prev_st == 13 and s == 8:
            ly = int(dut.dbg_layer.value)
            rc = np.array([s16(int(dut.dut.ctx_buf[i].value)) for i in range(H)], dtype=np.int64)
            np.testing.assert_array_equal(rc, dbg["ctx"][ly], err_msg=f"ctx pos={LAST} L{ly}")
        prev_st = s
    assert int(dut.infer_resp_error.value) == 0 and int(dut.error_sticky.value) == 0, "pos 2047 flagged error"
    assert int(dut.infer_resp_token.value) == exp_tok, f"pos {LAST}: RTL {int(dut.infer_resp_token.value)} != {exp_tok}"
    for layer in range(NL):
        for group in range(3):
            for is_v, ref in ((0, kv_k), (1, kv_v)):
                base = ((layer * 3 + group) << 15) | (is_v << 14) | (LAST << 3)
                words = [int(dut.mem_kv[base + i].value) for i in range(8)]
                values = [s16((word >> (16 * j)) & 0xffff) for word in words for j in range(8)]
                np.testing.assert_array_equal(values, ref[layer, LAST, group])
    dut._log.info(f"pos {LAST}: bit-exact (ctx both layers, KV write, token {exp_tok}) in {n} cycles")

    cases = []
    for resp in (2, 3):
        for burst in (0, clean_rd // 2, clean_rd - 1):
            for where in (0, 1, 2):
                if burst == clean_rd // 2 and where != 1:
                    continue
                cases.append(("rd", resp, burst, where))
        for burst in (0, 1, clean_wr - 1):  # first K, first V, last V
            cases.append(("wr", resp, burst, 0))

    for kind, resp, burst, where in cases:
        await reset()
        if kind == "rd":
            dut.inj_rd_en.value = 1
            dut.inj_rd_burst.value = burst
            dut.inj_rd_where.value = where
            dut.inj_rd_resp.value = resp
        else:
            dut.inj_wr_en.value = 1
            dut.inj_wr_burst.value = burst
            dut.inj_wr_resp.value = resp
        tok, err = await run_step(7, 0)
        tag = f"{kind} resp={resp} burst={burst} where={where}"
        assert err == 1 and tok == 0xFFFF, f"{tag}: err={err} tok=0x{tok:04x}"
        assert int(dut.error_sticky.value) == 1, f"{tag}: sticky not set"
        if kind == "wr":
            assert int(dut.dbg_wr_bursts.value) == burst + 1, \
                f"{tag}: KV writes continued ({int(dut.dbg_wr_bursts.value)})"
        dut.inj_rd_en.value = 0
        dut.inj_wr_en.value = 0
        # recovery: next clean step finishes, no error flag, sticky stays set
        tok2, err2 = await run_step(7, 0)
        assert err2 == 0 and tok2 != 0xFFFF, f"{tag}: no recovery err={err2} tok=0x{tok2:04x}"
        if kind == "rd" and burst == 0:
            assert tok2 == recovery_expected, f"{tag}: recovery token {tok2} != {recovery_expected}"
        assert int(dut.error_sticky.value) == 1, f"{tag}: sticky cleared"
        dut._log.info(f"{tag}: OK")