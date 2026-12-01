import random
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


def golden_rmsnorm_int8(vec: np.ndarray) -> np.ndarray:
    x = vec.astype(np.float64)
    rms = np.sqrt(np.mean(x * x) + 1e-6)
    norm = x / rms
    amax = np.max(np.abs(norm))
    if amax < 1e-6:
        return np.zeros_like(vec, dtype=np.int8)
    return np.clip(np.round(norm * (127.0 / amax)), -127, 127).astype(np.int8)


async def run_rmsnorm_case(dut, vec: np.ndarray, mode_384: int, random_stall: bool):
    dut.mode_ffn_384.value = mode_384
    dut.m_axis_tready.value = 0

    # Feed input vector
    for val in vec:
        dut.s_axis_tvalid.value = 1
        dut.s_axis_tdata.value = int(val)
        while True:
            await RisingEdge(dut.clk)
            if int(dut.s_axis_tready.value) == 1:
                break
    dut.s_axis_tvalid.value = 0

    # Drain output vector with optional random backpressure (including stalling on tlast)
    hw_out = []
    while len(hw_out) < len(vec):
        stall = random_stall and (random.random() < 0.35)
        dut.m_axis_tready.value = 0 if stall else 1
        await RisingEdge(dut.clk)
        if int(dut.m_axis_tvalid.value) == 1 and int(dut.m_axis_tready.value) == 1:
            hw_out.append(dut.m_axis_tdata.value.signed_integer)
            is_last = int(dut.m_axis_tlast.value)
            if len(hw_out) == len(vec):
                assert is_last == 1, "m_axis_tlast did not assert on final element"
            else:
                assert is_last == 0, f"m_axis_tlast asserted early at idx {len(hw_out)-1}"

    dut.m_axis_tready.value = 0
    await RisingEdge(dut.clk)
    return np.array(hw_out, dtype=np.int8)


@cocotb.test()
async def test_rmsnorm_quant_accuracy_and_backpressure(dut):
    """Verify RMSNorm + absmax INT8 precision (128 & 384 dims), zero vector, and AXI backpressure."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.mode_ffn_384.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tdata.value = 0
    dut.m_axis_tready.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(42)

    # 1. All-zero edge case (128 dims)
    zeros = np.zeros(128, dtype=np.int16)
    hw_z = await run_rmsnorm_case(dut, zeros, mode_384=0, random_stall=True)
    assert np.all(hw_z == 0), f"Zero vector produced non-zero output: {hw_z}"

    # 2. Randomized 128-dim and 384-dim vectors with varying dynamic ranges & backpressure
    for mode_384, length in [(0, 128), (1, 384)]:
        for scale in [20, 500, 8000]:
            vec = rng.integers(-scale, scale + 1, size=length, dtype=np.int16)
            hw = await run_rmsnorm_case(dut, vec, mode_384=mode_384, random_stall=True)
            ref = golden_rmsnorm_int8(vec)

            cos_sim = float(np.dot(hw.astype(np.float64), ref.astype(np.float64))) / (
                np.linalg.norm(hw) * np.linalg.norm(ref) + 1e-9
            )
            max_err = int(np.max(np.abs(hw.astype(np.int32) - ref.astype(np.int32))))
            dut._log.info(f"len={length} scale={scale:4d} -> cos_sim={cos_sim:.5f}, max_err={max_err}")
            assert cos_sim > 0.995, f"Low cosine similarity {cos_sim:.5f} (len={length}, scale={scale})"
            assert max_err <= 4, f"Max INT8 error {max_err} too high (len={length}, scale={scale})"
