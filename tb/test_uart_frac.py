import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


@cocotb.test()
async def test_uart_fractional_baud_loopback(dut):
    """Verify FRAC_BAUD=1 UART TX->RX loopback at 81.25 MHz across 3M, 6M, and 12M baud."""
    # 81.25 MHz period = 12308 ps (~12.3077 ns)
    cocotb.start_soon(Clock(dut.clk, 12308, unit="ps").start())
    dut.rx.value = 1

    async def tx_rx_roundtrip(baud_hz: int, payload: bytes):
        dut.rst_n.value = 0
        dut.baud_hz.value = baud_hz
        dut.tx_valid.value = 0
        dut.tx_data.value = 0
        dut.rx.value = 1
        for _ in range(5):
            await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        for _ in range(3):
            await RisingEdge(dut.clk)

        received = bytearray()

        async def loopback():
            while True:
                await RisingEdge(dut.clk)
                dut.rx.value = int(dut.tx.value)
                if int(dut.rx_valid.value) == 1:
                    received.append(int(dut.rx_data.value))

        lb_task = cocotb.start_soon(loopback())
        for byte in payload:
            while int(dut.tx_ready.value) == 0:
                await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            dut.tx_data.value = byte
            dut.tx_valid.value = 1
            await RisingEdge(dut.clk)
            await FallingEdge(dut.clk)
            dut.tx_valid.value = 0

        # Wait until all bytes arrive on rx_valid
        for _ in range(4000):
            await RisingEdge(dut.clk)
            if len(received) == len(payload):
                break
        lb_task.cancel()
        assert bytes(received) == payload, (
            f"Loopback failed @ {baud_hz} baud: exp={payload.hex()} got={bytes(received).hex()}"
        )

    for baud in (3_000_000, 6_000_000, 12_000_000):
        dut._log.info(f"Testing fractional UART @ {baud:,} bps...")
        await tx_rx_roundtrip(baud, bytes([0xA5, 0x05, 0x5A, 0x00, 0xFF, 0x55, 0xAA, 0x3C]))
