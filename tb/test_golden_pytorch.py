import os
import sys
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
from train_bitnet_micro import MicroBitLlama, export_to_mem  # noqa: E402


def clip_s(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def golden_rmsnorm_hw(vec: np.ndarray) -> np.ndarray:
    """Bit-exact replica of rmsnorm_quant.sv."""
    n = len(vec)
    x = vec.astype(np.int64)
    sum_sq = int(np.sum(x * x))
    mean_sq = ((sum_sq * 171) >> 16) if n == 384 else (sum_sq >> 7)
    if mean_sq == 0:
        rsqrt = 32767
    else:
        msb = int(mean_sq).bit_length() - 1
        rsqrt = (32768 if (msb & 1) == 0 else 23170) >> (msb >> 1)

    norm = np.zeros(n, dtype=np.int32)
    max_abs = 0
    for i in range(n):
        v = clip_s((int(vec[i]) * rsqrt) >> 7, -32767, 32767)
        norm[i] = v
        if abs(v) > max_abs:
            max_abs = abs(v)

    if max_abs == 0:
        return np.zeros(n, dtype=np.int8)
    q_mult = 32512 // max_abs
    out = np.zeros(n, dtype=np.int8)
    for i in range(n):
        out[i] = clip_s((int(norm[i]) * q_mult) >> 8, -127, 127)
    return out


def exp_neg_approx(diff: int) -> int:
    if diff >= 96:
        return 0
    if diff < 16:
        return 255 - diff * 10
    if diff < 32:
        return 95 - (diff - 16) * 4
    if diff < 64:
        return 31 - ((diff - 32) >> 1)
    return 3


class GoldenMiniTaalas:
    """Bit-exact fixed-point reference loaded directly from exported .mem files."""

    def __init__(self, weights_dir: str):
        with open(os.path.join(weights_dir, "tok_emb.mem")) as f:
            tok_bytes = [int(line.strip(), 16) for line in f if line.strip()]
        self.tok_emb = np.array(tok_bytes, dtype=np.uint8).view(np.int8).reshape(512, 128)

        with open(os.path.join(weights_dir, "pos_emb.mem")) as f:
            pos_bytes = [int(line.strip(), 16) for line in f if line.strip()]
        self.pos_emb = np.array(pos_bytes, dtype=np.uint8).view(np.int8).reshape(256, 128)

        with open(os.path.join(weights_dir, "scales.mem")) as f:
            self.scales = [int(line.strip(), 16) for line in f if line.strip()]

        with open(os.path.join(weights_dir, "weights_unified.mem")) as f:
            w_lines = [line.strip() for line in f if line.strip()]

        self.w_words = [int(h, 16) for h in w_lines]
        self.k_cache = np.zeros((4, 256, 2, 32), dtype=np.int8)
        self.v_cache = np.zeros((4, 256, 2, 32), dtype=np.int8)

    def matvec_hw(self, base_word: int, out_dim: int, in_vec: np.ndarray, scale_idx: int) -> np.ndarray:
        in_dim = len(in_vec)
        beats = in_dim // 16
        cfg = self.scales[scale_idx]
        q_scale = cfg & 0xFFFF
        q_shift = (cfg >> 16) & 0x1F

        res = np.zeros(out_dim, dtype=np.int64)
        for rg in range(out_dim // 4):
            accs = [0, 0, 0, 0]
            for b in range(beats):
                word128 = self.w_words[base_word + rg * beats + b]
                for lane in range(4):
                    w32 = (word128 >> (lane * 32)) & 0xFFFFFFFF
                    for k in range(16):
                        code = (w32 >> (k * 2)) & 0x3
                        a = int(in_vec[b * 16 + k])
                        if code == 0b01:
                            accs[lane] += a
                        elif code == 0b11:
                            accs[lane] -= a
            for lane in range(4):
                res[rg * 4 + lane] = (accs[lane] * q_scale) >> q_shift
        return res

    def step(self, token_id: int, cur_pos: int) -> int:
        resid = self.tok_emb[token_id].astype(np.int32) + self.pos_emb[cur_pos].astype(np.int32)

        for lyr in range(4):
            lyr_off = lyr * 2304
            sc_base = lyr * 6

            norm_a = golden_rmsnorm_hw(resid)
            q = np.clip(self.matvec_hw(lyr_off + 0, 128, norm_a, sc_base + 0), -127, 127).astype(np.int8)
            k = np.clip(self.matvec_hw(lyr_off + 256, 64, norm_a, sc_base + 1), -127, 127).astype(np.int8)
            v = np.clip(self.matvec_hw(lyr_off + 384, 64, norm_a, sc_base + 2), -127, 127).astype(np.int8)

            self.k_cache[lyr, cur_pos] = k.reshape(2, 32)
            self.v_cache[lyr, cur_pos] = v.reshape(2, 32)

            attn_out = np.zeros(128, dtype=np.int8)
            for h in range(4):
                kv_h = h >> 1
                scores = []
                for t in range(cur_pos + 1):
                    dot = int(np.dot(q[h * 32 : (h + 1) * 32].astype(np.int64), self.k_cache[lyr, t, kv_h].astype(np.int64)))
                    scores.append(clip_s((dot * 181) >> 14, -32768, 32767))
                m_sc = max(scores)
                weights = [exp_neg_approx(clip_s(m_sc - s, 0, 255)) for s in scores]
                sum_exp = sum(weights)
                inv = (65536 // sum_exp) if sum_exp > 0 else 256
                for d in range(32):
                    acc = sum(weights[t] * int(self.v_cache[lyr, t, kv_h, d]) for t in range(cur_pos + 1))
                    attn_out[h * 32 + d] = clip_s((acc * inv) >> 16, -127, 127)

            wo_out = np.clip(self.matvec_hw(lyr_off + 512, 128, attn_out, sc_base + 3), -32768, 32767)
            resid = np.clip(resid + wo_out.astype(np.int32), -32768, 32767)

            norm_f = golden_rmsnorm_hw(resid)
            up_raw = self.matvec_hw(lyr_off + 768, 384, norm_f, sc_base + 4)
            ffn_hid = np.zeros(384, dtype=np.int32)
            for i in range(384):
                if up_raw[i] > 0:
                    s16 = clip_s(int(up_raw[i]), -32768, 32767)
                    ffn_hid[i] = clip_s(s16 * s16, -32768, 32767)

            norm_d = golden_rmsnorm_hw(ffn_hid)
            down_out = np.clip(self.matvec_hw(lyr_off + 1536, 128, norm_d, sc_base + 5), -32768, 32767)
            resid = np.clip(resid + down_out.astype(np.int32), -32768, 32767)

        norm_final = golden_rmsnorm_hw(resid)
        logits = np.clip(self.matvec_hw(9216, 512, norm_final, 24), -8388608, 8388607)
        return int(np.argmax(logits))


async def uart_send_byte(dut, byte_val: int, clks_per_bit: int):
    dut.uart_txd_in.value = 0
    for _ in range(clks_per_bit):
        await RisingEdge(dut.clk)
    for bit in range(8):
        dut.uart_txd_in.value = (byte_val >> bit) & 1
        for _ in range(clks_per_bit):
            await RisingEdge(dut.clk)
    dut.uart_txd_in.value = 1
    for _ in range(clks_per_bit):
        await RisingEdge(dut.clk)


async def uart_recv_byte(dut, clks_per_bit: int) -> int:
    while int(dut.uart_rxd_out.value) == 1:
        await RisingEdge(dut.clk)
    for _ in range(clks_per_bit + (clks_per_bit // 2)):
        await RisingEdge(dut.clk)
    val = 0
    for bit in range(8):
        if int(dut.uart_rxd_out.value) == 1:
            val |= 1 << bit
        for _ in range(clks_per_bit):
            await RisingEdge(dut.clk)
    return val


async def run_hw_token(dut, in_token: int, cur_pos: int, clks_per_bit: int) -> tuple[int, int]:
    await uart_send_byte(dut, (in_token >> 8) & 1, clks_per_bit)
    await uart_send_byte(dut, in_token & 0xFF, clks_per_bit)
    await uart_send_byte(dut, cur_pos & 0xFF, clks_per_bit)
    resp = [await uart_recv_byte(dut, clks_per_bit) for _ in range(6)]
    out_token = ((resp[0] & 0x01) << 8) | resp[1]
    hw_cycles = (resp[2] << 24) | (resp[3] << 16) | (resp[4] << 8) | resp[5]
    return out_token, hw_cycles


@cocotb.test()
async def test_golden_70_token_sequence(dut):
    """
    Issue #3 acceptance check: export non-zero MicroBitLlama weights + scales.mem,
    run 70 autoregressive steps (> 64 tokens) on minitaalas_top, and assert 100%
    token-for-token match against the Python fixed-point reference.
    """
    import torch

    weights_dir = os.environ.get("GOLDEN_WEIGHTS_DIR", "sim_build/golden_weights")
    assert os.path.exists(os.path.join(weights_dir, "weights_unified.mem")), (
        f"Missing {weights_dir}. Run via 'make sim-golden'."
    )

    ref_model = GoldenMiniTaalas(weights_dir)
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    clks_per_bit = 10

    dut.btn_rst.value = 1
    dut.uart_txd_in.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.btn_rst.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)

    cur_tok = 17
    first_cycles = 0
    last_cycles = 0

    for pos in range(70):
        hw_tok, cyc = await run_hw_token(dut, cur_tok, pos, clks_per_bit)
        ref_tok = ref_model.step(cur_tok, pos)
        if pos == 0:
            first_cycles = cyc
        last_cycles = cyc
        assert hw_tok == ref_tok, f"Mismatch at pos={pos}: RTL={hw_tok} vs Golden={ref_tok}"
        cur_tok = hw_tok

    us_last = last_cycles / 100.0
    dut._log.info(
        f"70-Token Golden Match PASSED (pos 0..69)! "
        f"pos=0: {first_cycles:,} cyc | pos=69: {last_cycles:,} cyc ({us_last:.1f} us, {1e6/us_last:,.0f} tok/s)"
    )
