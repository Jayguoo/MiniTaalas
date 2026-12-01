import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


def pack_activations(acts):
    val = 0
    for i, a in enumerate(acts):
        val |= (int(a) & 0xFF) << (i * 8)
    return val


def pack_weights(wgts):
    code_map = {1: 0b01, 0: 0b00, -1: 0b11}
    val = 0
    for i, w in enumerate(wgts):
        val |= code_map[int(w)] << (i * 2)
    return val


@cocotb.test()
async def test_ternary_dot_product_randomized(dut):
    """Verify 128-element ternary dot products (8 beats x 16 lanes) with random backpressure."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    # Reset
    dut.rst_n.value = 0
    dut.clear_acc.value = 0
    dut.last_beat.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_act.value = 0
    dut.s_axis_wgt.value = 0
    dut.m_axis_tready.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    for trial in range(50):
        # d_model = 128 -> 8 beats of 16 lanes
        acts = [random.randint(-127, 127) for _ in range(128)]
        wgts = [random.choice([-1, 0, 1]) for _ in range(128)]
        expected = sum(a * w for a, w in zip(acts, wgts))

        for beat in range(8):
            chunk_a = acts[beat * 16 : (beat + 1) * 16]
            chunk_w = wgts[beat * 16 : (beat + 1) * 16]

            dut.s_axis_tvalid.value = 1
            dut.clear_acc.value = 1 if beat == 0 else 0
            dut.last_beat.value = 1 if beat == 7 else 0
            dut.s_axis_act.value = pack_activations(chunk_a)
            dut.s_axis_wgt.value = pack_weights(chunk_w)

            # Random downstream backpressure on the final beat
            dut.m_axis_tready.value = random.choice([0, 1]) if beat == 7 else 1

            while True:
                await RisingEdge(dut.clk)
                if int(dut.s_axis_tready.value) == 1:
                    break

        dut.s_axis_tvalid.value = 0
        dut.last_beat.value = 0
        dut.clear_acc.value = 0
        dut.m_axis_tready.value = 1

        while int(dut.m_axis_tvalid.value) != 1:
            await RisingEdge(dut.clk)

        hw_res = dut.m_axis_tdata.value.signed_integer
        assert hw_res == expected, f"Trial {trial} mismatch: HW={hw_res}, Expected={expected}"
        await RisingEdge(dut.clk)
