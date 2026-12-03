import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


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


def golden_gqa(q_vec: np.ndarray, k_cache: np.ndarray, v_cache: np.ndarray, cur_pos: int) -> np.ndarray:
    """Bit-exact reference model for gqa_attention.sv."""
    out = np.zeros(128, dtype=np.int8)
    for h in range(4):
        kv_h = h >> 1
        scores = []
        for t in range(cur_pos + 1):
            dot = int(np.dot(q_vec[h * 32 : (h + 1) * 32].astype(np.int64), k_cache[t, kv_h].astype(np.int64)))
            sc = (dot * 181) >> 14
            sc = max(-32768, min(32767, sc))
            scores.append(sc)
        m_sc = max(scores)
        weights = [exp_neg_approx(max(0, min(255, m_sc - s))) for s in scores]
        sum_exp = sum(weights)
        inv = (65536 // sum_exp) if sum_exp > 0 else 256
        for d in range(32):
            acc = sum(weights[t] * int(v_cache[t, kv_h, d]) for t in range(cur_pos + 1))
            val = (acc * inv) >> 16
            out[h * 32 + d] = max(-127, min(127, val))
    return out


@cocotb.test()
async def test_gqa_attention_bit_exact(dut):
    """Verify GQA attention (4Q/2KV, BRAM latency, high-magnitude Q*K no overflow, exact softmax div)."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.start.value = 0
    dut.layer_idx.value = 0
    dut.cur_pos.value = 0
    dut.q_rd_data.value = 0
    dut.kv_rd_k_data.value = 0
    dut.kv_rd_v_data.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(123)

    for cur_pos in [0, 1, 7, 15]:
        # Include worst-case correlated Q/K magnitude on cur_pos=7 to stress INT16 score clamp
        if cur_pos == 7:
            q_vec = np.full(128, 120, dtype=np.int8)
            k_cache = np.full((cur_pos + 1, 2, 32), 120, dtype=np.int8)
            k_cache[3] = -120
        else:
            q_vec = rng.integers(-120, 121, size=128, dtype=np.int8)
            k_cache = rng.integers(-120, 121, size=(cur_pos + 1, 2, 32), dtype=np.int8)
        v_cache = rng.integers(-120, 121, size=(cur_pos + 1, 2, 32), dtype=np.int8)

        hw_out = np.zeros(128, dtype=np.int8)

        dut.layer_idx.value = 2
        dut.cur_pos.value = cur_pos
        dut.start.value = 1
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.start.value = 0

        # Simulate combinational Q read + 1-cycle synchronous KV-cache BRAM read
        pending_kv = None
        while True:
            await FallingEdge(dut.clk)

            # Deliver BRAM read data registered on the preceding posedge
            if pending_kv is not None:
                rd_pos, rd_head, rd_dim = pending_kv
                dut.kv_rd_k_data.value = int(k_cache[rd_pos, rd_head, rd_dim])
                dut.kv_rd_v_data.value = int(v_cache[rd_pos, rd_head, rd_dim])

            # Combinational Q port (mirrors layer_sequencer.sv: assign gqa_q_rd_data = q_buf[gqa_q_rd_addr])
            q_addr = int(dut.q_rd_addr.value)
            dut.q_rd_data.value = int(q_vec[q_addr])

            # Sample synchronous KV-cache read request & outputs settled after posedge
            if int(dut.kv_re.value) == 1:
                pending_kv = (
                    int(dut.kv_rd_pos.value),
                    int(dut.kv_rd_head.value),
                    int(dut.kv_rd_dim.value),
                )
            else:
                pending_kv = None

            if int(dut.out_we.value) == 1:
                hw_out[int(dut.out_wr_addr.value)] = dut.out_wr_data.value.signed_integer

            if int(dut.done.value) == 1:
                break

        ref = golden_gqa(q_vec, k_cache, v_cache, cur_pos)
        max_diff = int(np.max(np.abs(hw_out.astype(np.int32) - ref.astype(np.int32))))
        dut._log.info(f"cur_pos={cur_pos:2d} -> max_diff={max_diff}")
        assert max_diff == 0, f"cur_pos={cur_pos}: HW mismatch (max_diff={max_diff})"
