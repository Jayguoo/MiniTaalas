import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


@cocotb.test()
async def test_argmax_512_randomized(dut):
    """Verify streaming Argmax across 512 random signed 24-bit logits."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.s_valid.value = 0
    dut.s_first.value = 0
    dut.s_last.value = 0
    dut.s_logit.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    for trial in range(20):
        logits = [random.randint(-(1 << 22), (1 << 22) - 1) for _ in range(512)]
        expected_max = max(logits)
        expected_idx = logits.index(expected_max)

        for i, val in enumerate(logits):
            dut.s_valid.value = 1
            dut.s_first.value = 1 if i == 0 else 0
            dut.s_last.value = 1 if i == 511 else 0
            dut.s_logit.value = val
            await RisingEdge(dut.clk)

        dut.s_valid.value = 0
        dut.s_first.value = 0
        dut.s_last.value = 0

        await RisingEdge(dut.clk)
        assert int(dut.m_valid.value) == 1, f"Trial {trial}: m_valid did not assert"
        hw_idx = int(dut.m_token_id.value)
        hw_val = dut.m_max_logit.value.signed_integer
        assert hw_idx == expected_idx, f"Trial {trial}: idx HW={hw_idx} != {expected_idx}"
        assert hw_val == expected_max, f"Trial {trial}: val HW={hw_val} != {expected_max}"
