import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


async def uart_send_byte(dut, byte_val: int, clks_per_bit: int):
    """Bit-bang an 8N1 UART byte into dut.uart_txd_in."""
    dut.uart_txd_in.value = 0  # Start bit
    for _ in range(clks_per_bit):
        await RisingEdge(dut.clk)

    for bit in range(8):
        dut.uart_txd_in.value = (byte_val >> bit) & 1
        for _ in range(clks_per_bit):
            await RisingEdge(dut.clk)

    dut.uart_txd_in.value = 1  # Stop bit
    for _ in range(clks_per_bit):
        await RisingEdge(dut.clk)


async def uart_recv_byte(dut, clks_per_bit: int) -> int:
    """Receive an 8N1 UART byte from dut.uart_rxd_out."""
    while int(dut.uart_rxd_out.value) == 1:
        await RisingEdge(dut.clk)

    # Advance to center of first data bit
    for _ in range(clks_per_bit + (clks_per_bit // 2)):
        await RisingEdge(dut.clk)

    val = 0
    for bit in range(8):
        if int(dut.uart_rxd_out.value) == 1:
            val |= 1 << bit
        for _ in range(clks_per_bit):
            await RisingEdge(dut.clk)

    return val


async def run_token(dut, in_token: int, cur_pos: int, clks_per_bit: int):
    await uart_send_byte(dut, (in_token >> 8) & 1, clks_per_bit)
    await uart_send_byte(dut, in_token & 0xFF, clks_per_bit)
    await uart_send_byte(dut, cur_pos & 0xFF, clks_per_bit)

    resp = []
    for _ in range(6):
        resp.append(await uart_recv_byte(dut, clks_per_bit))

    out_token = ((resp[0] & 0x01) << 8) | resp[1]
    hw_cycles = (resp[2] << 24) | (resp[3] << 16) | (resp[4] << 8) | resp[5]
    return out_token, hw_cycles


@cocotb.test()
async def test_full_4layer_multi_token_pass(dut):
    """End-to-end 4-layer 64-lane BitNet Micro-Llama pass across 2 consecutive tokens."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    clks_per_bit = 10  # Matches Makefile sim-e2e override: BAUD_RATE=10_000_000 @ 100 MHz

    dut.btn_rst.value = 1
    dut.uart_txd_in.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.btn_rst.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)

    # Token 0 (pos = 0)
    out0, cyc0 = await run_token(dut, in_token=42, cur_pos=0, clks_per_bit=clks_per_bit)
    us0 = cyc0 / 100.0
    dut._log.info(f"Token 0 (pos=0) -> out_token={out0}, hw_cycles={cyc0:,} ({us0:.1f} us @ 100 MHz, {1e6/us0:,.0f} tok/s)")
    assert 0 <= out0 < 512, f"Invalid token 0 ID: {out0}"
    assert cyc0 > 20_000, f"Unexpectedly low cycle count: {cyc0}"

    # Token 1 (pos = 1, verifies KV cache growth + FSM clean reset to H_RECV)
    out1, cyc1 = await run_token(dut, in_token=out0, cur_pos=1, clks_per_bit=clks_per_bit)
    us1 = cyc1 / 100.0
    dut._log.info(f"Token 1 (pos=1) -> out_token={out1}, hw_cycles={cyc1:,} ({us1:.1f} us @ 100 MHz, {1e6/us1:,.0f} tok/s)")
    assert 0 <= out1 < 512, f"Invalid token 1 ID: {out1}"
    assert cyc1 > cyc0, f"Expected pos=1 ({cyc1}) to take more cycles than pos=0 ({cyc0}) due to GQA KV sweep"
