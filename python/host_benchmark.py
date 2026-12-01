"""
Host driver and hardware latency benchmark for MiniTaalas on Digilent Arty A7-100T.
Streams INT8 activation vectors over 3 Mbps USB-UART, reads back the hardware
INT8 dot-product result + exact FPGA clock cycle count, and verifies against NumPy.
"""

import argparse
import struct
import time
import numpy as np
import serial


def load_mem_weights(mem_path: str) -> np.ndarray:
    """Decode packed 32-bit hex .mem file back into ternary {-1, 0, +1} matrix."""
    decode_map = {0b01: 1, 0b00: 0, 0b11: -1}
    weights = []
    with open(mem_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            word = int(line, 16)
            for bit_idx in range(16):
                code = (word >> (bit_idx * 2)) & 0b11
                weights.append(decode_map.get(code, 0))
    return np.array(weights, dtype=np.int32).reshape(-1, 128)


def run_benchmark(port: str, baud: int, mem_path: str, trials: int):
    w_mat = load_mem_weights(mem_path)
    num_rows = w_mat.shape[0]
    print(f"Loaded {w_mat.shape} ternary weight matrix from {mem_path}")

    ser = serial.Serial(port, baudrate=baud, timeout=1.0)
    time.sleep(0.1)
    ser.reset_input_buffer()

    total_hw_cycles = 0
    mismatches = 0

    for t in range(trials):
        row_idx = t % num_rows
        word_addr = row_idx * 8  # 128 weights / 16 per word = 8 BRAM words per row
        act = np.random.randint(-127, 128, size=(128,), dtype=np.int8)

        # Golden integer arithmetic matching post_proc_requant (scale=512, shift=9 -> 1.0x)
        raw_acc = int(np.dot(act.astype(np.int32), w_mat[row_idx]))
        expected = int(np.clip((raw_acc * 512) >> 9, -127, 127))

        # Send 2-byte BRAM word address + 128-byte INT8 activation vector
        packet = struct.pack(">H", word_addr) + act.tobytes()
        ser.write(packet)

        resp = ser.read(3)
        if len(resp) != 3:
            raise TimeoutError(f"Trial {t}: expected 3 response bytes, got {len(resp)}")

        hw_res = struct.unpack("b", resp[0:1])[0]
        hw_cycles = struct.unpack(">H", resp[1:3])[0]
        total_hw_cycles += hw_cycles

        if hw_res != expected:
            mismatches += 1
            print(f"[FAIL] Trial {t} (row {row_idx}): HW={hw_res}, Expected={expected}")

    ser.close()

    avg_cycles = total_hw_cycles / trials
    avg_ns = avg_cycles * 10.0  # 100 MHz clock = 10 ns/cycle
    print(f"\n=== MiniTaalas Arty A7-100T Hardware Results ({trials} trials) ===")
    print(f"Accuracy:          {trials - mismatches}/{trials} exact bit-accurate matches")
    print(f"Avg Compute Time:  {avg_cycles:.1f} clock cycles ({avg_ns:.1f} ns per 128-dim projection)")
    print(f"Effective Rate:    {1e9 / avg_ns:,.0f} projections/sec on-chip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM4 or /dev/ttyUSB1)")
    parser.add_argument("--baud", type=int, default=3_000_000)
    parser.add_argument("--mem", default="rtl_weights/blocks_0_wq.mem")
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    run_benchmark(args.port, args.baud, args.mem, args.trials)
