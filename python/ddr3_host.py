"""
Host driver for Arty A7-100T DDR3L MIG Bring-Up & 256 MB Streaming Loader.
Communicates over USB-UART (COM4 / /dev/ttyUSB1) using framed 0xA5 packets
with hardware-verified IEEE CRC32 integrity.
"""

import argparse
import os
import struct
import time
import zlib
import serial


SYNC_REQ = 0xA5
SYNC_RESP = 0x5A
CMD_PING = 0x01
CMD_WRITE = 0x02
CMD_READ = 0x03
CMD_STEP = 0x04


def open_uart(port: str, baud: int, timeout: float = 2.0) -> serial.Serial:
    ser = serial.Serial(port, baudrate=baud, timeout=timeout)
    time.sleep(0.1)
    ser.reset_input_buffer()
    return ser


def read_exact(ser: serial.Serial, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError(f"UART timeout: expected {n} bytes, got {len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def cmd_ping(ser: serial.Serial) -> dict:
    ser.reset_input_buffer()
    ser.write(struct.pack(">BB", SYNC_REQ, CMD_PING))
    resp = read_exact(ser, 6)
    if resp[0] != SYNC_RESP or resp[1] != CMD_PING:
        raise RuntimeError(f"Unexpected PING response header: {resp.hex()}")
    status = resp[2]
    return {
        "init_calib_complete": bool(status & 0x01),
        "mmcm_locked": bool(status & 0x02),
        "busy": bool(status & 0x04),
        "version": resp[3:6].hex(),
    }


def write_beats(ser: serial.Serial, addr: int, data: bytes) -> None:
    if (addr & 0xF) != 0:
        raise ValueError(f"Address 0x{addr:08x} must be 16-byte aligned")
    if len(data) == 0 or (len(data) & 0xF) != 0:
        raise ValueError(f"Payload length {len(data)} must be non-zero multiple of 16 bytes")

    chunk_bytes = 4096 * 16  # 64 KB max per hardware command
    offset = 0
    while offset < len(data):
        chunk = data[offset : offset + chunk_bytes]
        n_beats = len(chunk) // 16
        hdr = struct.pack(">BBIH", SYNC_REQ, CMD_WRITE, addr + offset, n_beats - 1)
        ser.write(hdr + chunk)
        resp = read_exact(ser, 6)
        if resp[0] != SYNC_RESP or resp[1] != CMD_WRITE:
            raise RuntimeError(f"Unexpected WRITE response at 0x{addr + offset:08x}: {resp.hex()}")
        got_crc = struct.unpack(">I", resp[2:6])[0]
        exp_crc = zlib.crc32(chunk) & 0xFFFFFFFF
        if got_crc != exp_crc:
            raise RuntimeError(
                f"Write CRC mismatch at 0x{addr + offset:08x}: hw=0x{got_crc:08x} host=0x{exp_crc:08x}"
            )
        offset += len(chunk)


def read_beats(ser: serial.Serial, addr: int, total_bytes: int) -> bytes:
    if (addr & 0xF) != 0:
        raise ValueError(f"Address 0x{addr:08x} must be 16-byte aligned")
    if total_bytes == 0 or (total_bytes & 0xF) != 0:
        raise ValueError(f"Read length {total_bytes} must be non-zero multiple of 16 bytes")

    chunk_bytes = 4096 * 16
    out = bytearray()
    offset = 0
    while offset < total_bytes:
        n_bytes = min(chunk_bytes, total_bytes - offset)
        n_beats = n_bytes // 16
        ser.write(struct.pack(">BBIH", SYNC_REQ, CMD_READ, addr + offset, n_beats - 1))
        hdr = read_exact(ser, 2)
        if hdr[0] != SYNC_RESP or hdr[1] != CMD_READ:
            raise RuntimeError(f"Unexpected READ header at 0x{addr + offset:08x}: {hdr.hex()}")
        payload = read_exact(ser, n_bytes)
        crc_bytes = read_exact(ser, 4)
        got_crc = struct.unpack(">I", crc_bytes)[0]
        exp_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if got_crc != exp_crc:
            raise RuntimeError(
                f"Read CRC mismatch at 0x{addr + offset:08x}: hw=0x{got_crc:08x} host=0x{exp_crc:08x}"
            )
        out.extend(payload)
        offset += n_bytes
    return bytes(out)


def run_memtest(ser: serial.Serial, size_kb: int = 256):
    st = cmd_ping(ser)
    print(f"Status: {st}")
    if not st["init_calib_complete"]:
        raise RuntimeError("MIG init_calib_complete is 0! DDR3L not calibrated.")

    rng_seed = 0x13572468
    test_addrs = [
        0x00000000,                  # Base of DDR3L
        0x00000FE0,                  # 4 KB page boundary crossing
        0x04000000,                  # 64 MB boundary
        0x08000000,                  # 128 MB boundary
        0x0FFF0000,                  # Top 64 KB of 256 MB DDR3L
    ]

    for addr in test_addrs:
        n_bytes = min(size_kb * 1024, 0x10000000 - addr, 65536)
        raw = os.urandom(n_bytes)
        t0 = time.perf_counter()
        write_beats(ser, addr, raw)
        dt_w = time.perf_counter() - t0
        t1 = time.perf_counter()
        rb = read_beats(ser, addr, n_bytes)
        dt_r = time.perf_counter() - t1
        if rb != raw:
            raise AssertionError(f"Data mismatch at 0x{addr:08x}!")
        print(
            f"[PASS] 0x{addr:08x} ({n_bytes // 1024:3d} KB): "
            f"W={(n_bytes / 1024) / dt_w:.1f} KB/s, R={(n_bytes / 1024) / dt_r:.1f} KB/s"
        )

    # Full sequential streaming test of user-requested size_kb
    if size_kb > 64:
        n_bytes = size_kb * 1024
        big = bytearray((i * 73 + rng_seed) & 0xFF for i in range(n_bytes))
        t0 = time.perf_counter()
        write_beats(ser, 0x00100000, bytes(big))
        dt_w = time.perf_counter() - t0
        t1 = time.perf_counter()
        rb = read_beats(ser, 0x00100000, n_bytes)
        dt_r = time.perf_counter() - t1
        if rb != bytes(big):
            raise AssertionError("Large sequential memtest mismatch!")
        print(
            f"[PASS] Sequential {size_kb} KB @ 0x00100000: "
            f"W={(n_bytes / 1024) / dt_w:.1f} KB/s, R={(n_bytes / 1024) / dt_r:.1f} KB/s"
        )


def run_upload(ser: serial.Serial, file_path: str, base_addr: int, verify: bool):
    with open(file_path, "rb") as f:
        blob = f.read()
    pad = (-len(blob)) & 0xF
    if pad:
        blob += b"\x00" * pad

    total = len(blob)
    chunk_bytes = 65536
    t0 = time.perf_counter()
    for off in range(0, total, chunk_bytes):
        chunk = blob[off : off + chunk_bytes]
        for attempt in range(3):
            try:
                write_beats(ser, base_addr + off, chunk)
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"[Warn] Retry at 0x{base_addr + off:08x}: {exc}")
                ser.reset_input_buffer()
        done_mb = min(off + len(chunk), total) / (1024 * 1024)
        tot_mb = total / (1024 * 1024)
        elapsed = time.perf_counter() - t0
        rate_kbs = (min(off + len(chunk), total) / 1024) / max(elapsed, 1e-6)
        print(f"\rUploaded {done_mb:6.2f} / {tot_mb:6.2f} MB ({rate_kbs:5.1f} KB/s)", end="", flush=True)
    print()

    if verify:
        t1 = time.perf_counter()
        for off in range(0, total, chunk_bytes):
            n = min(chunk_bytes, total - off)
            rb = read_beats(ser, base_addr + off, n)
            if rb != blob[off : off + n]:
                raise AssertionError(f"Readback verification failed at 0x{base_addr + off:08x}")
        print(f"Verified {total / (1024 * 1024):.2f} MB readback in {time.perf_counter() - t1:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM4 or /dev/ttyUSB1)")
    parser.add_argument("--baud", type=int, default=3_000_000)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ping")

    p_mem = sub.add_parser("memtest")
    p_mem.add_argument("--kb", type=int, default=512)

    p_up = sub.add_parser("upload")
    p_up.add_argument("file")
    p_up.add_argument("--addr", type=lambda s: int(s, 0), default=0)
    p_up.add_argument("--verify", action="store_true")

    args = parser.parse_args()
    ser = open_uart(args.port, args.baud)
    try:
        if args.cmd == "ping":
            print(cmd_ping(ser))
        elif args.cmd == "memtest":
            run_memtest(ser, args.kb)
        elif args.cmd == "upload":
            run_upload(ser, args.file, args.addr, args.verify)
    finally:
        ser.close()
