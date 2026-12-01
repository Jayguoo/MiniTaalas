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


@cocotb.test()
async def test_full_4layer_token_pass(dut):
    """End-to-end 4-layer BitNet Micro-Llama pass through UART -> Sequencer -> Argmax -> UART."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    clks_per_bit = 10  # Matches Makefile sim-e2e override: BAUD_RATE=10_000_000 @ 100 MHz

    dut.btn_rst.value = 1
    dut.uart_txd_in.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.btn_rst.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)

    # Send token_id = 42 at cur_pos = 0
    in_token = 42
    cur_pos = 0
    await uart_send_byte(dut, (in_token >> 8) & 1, clks_per_bit)
    await uart_send_byte(dut, in_token & 0xFF, clks_per_bit)
    await uart_send_byte(dut, cur_pos, clks_per_bit)

    # Receive 6-byte response: [out_tok_hi, out_tok_lo, cycles(4B)]
    resp = []
    for _ in range(6):
        b = await uart_recv_byte(dut, clks_per_bit)
        resp.append(b)

    out_token = ((resp[0] & 0x01) << 8) | resp[1]
    hw_cycles = (resp[2] << 24) | (resp[3] << 16) | (resp[4] << 8) | resp[5]

    dut._log.info(f"E2E 4-Layer Pass Complete -> out_token={out_token}, hw_cycles={hw_cycles:,}")
    assert 0 <= out_token < 512, f"Invalid token ID: {out_token}"
    assert hw_cycles > 100_000, f"Unexpectedly low cycle count: {hw_cycles}"
