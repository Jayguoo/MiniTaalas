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
CMD_WRITE_V2 = 0x12
CMD_READ_V2 = 0x13
CMD_WRITE_V3 = 0x22
CMD_READ_V3 = 0x23
MAX_BEATS = 65536
DDR3_BYTES = 0x10000000
ADDR_WIDTH = 28
assert 1 << ADDR_WIDTH == DDR3_BYTES
CMD_STEP = 0x04
CMD_SET_BAUD = 0x05
CMD_GEN = 0x06
CMD_BENCH = 0x07
CMD_GEN_LAST = 0x86
DEFAULT_BAUD = 3_000_000


def open_uart(port: str, baud: int, timeout: float = 2.0) -> serial.Serial:
    ser = serial.Serial(port, baudrate=baud, timeout=timeout)
    time.sleep(0.08)
    ser.reset_input_buffer()
    return ser


def cmd_set_baud(ser: serial.Serial, target_baud: int) -> int:
    write_exact(ser, struct.pack(">BBI", SYNC_REQ, CMD_SET_BAUD, target_baud))
    resp = read_exact(ser, 6)
    if resp[0] != SYNC_RESP or resp[1] != CMD_SET_BAUD:
        ser.close()
        raise RuntimeError(f"Unexpected SET_BAUD response header: {resp.hex()}")
    return struct.unpack(">I", resp[2:6])[0]


def open_negotiated_uart(port: str, target_baud: int, timeout: float = 2.0) -> serial.Serial:
    """Connect once; failed negotiation requires an explicit loader reset."""
    ser = open_uart(port, DEFAULT_BAUD, timeout=timeout)
    try:
        try:
            cmd_ping(ser)
        except TimeoutError:
            # Loader may still be at a negotiated baud from a previous session; it
            # reverts to DEFAULT_BAUD after ~2 s idle. Only a bare PING is in flight
            # here, so one wait-and-retry on a fresh connection is safe.
            time.sleep(2.5)
            ser = open_uart(port, DEFAULT_BAUD, timeout=timeout)
            cmd_ping(ser)
        if target_baud == DEFAULT_BAUD:
            return ser
        ack_baud = cmd_set_baud(ser, target_baud)
        ser.flush()
        time.sleep(0.01)
        ser.baudrate = ack_baud
        time.sleep(0.02)
        st = cmd_ping(ser)
        if not st.get("init_calib_complete", False):
            raise RuntimeError("DDR3 not calibrated after baud negotiation")
        return ser
    except Exception:
        ser.close()
        raise


def write_exact(ser: serial.Serial, data: bytes) -> None:
    try:
        if ser.write(data) != len(data):
            raise TimeoutError("Incomplete UART write; reset loader before reconnecting")
    except Exception:
        ser.close()
        raise


def read_exact(ser: serial.Serial, n: int) -> bytes:
    buf = bytearray()
    try:
        while len(buf) < n:
            chunk = ser.read(n - len(buf))
            if not chunk:
                raise TimeoutError(f"UART timeout: expected {n} bytes, got {len(buf)}; reset loader before reconnecting")
            buf.extend(chunk)
    except Exception:
        ser.close()
        raise
    return bytes(buf)


def cmd_ping(ser: serial.Serial) -> dict:
    write_exact(ser, struct.pack(">BB", SYNC_REQ, CMD_PING))
    resp = read_exact(ser, 6)
    if resp[0] != SYNC_RESP or resp[1] != CMD_PING:
        ser.close()
        raise RuntimeError(f"Unexpected PING response header: {resp.hex()}")
    status = resp[2]
    return {
        "init_calib_complete": bool(status & 0x01),
        "mmcm_locked": bool(status & 0x02),
        "busy": bool(status & 0x04),
        "version": resp[3:6].hex(),
    }


def v3_request(cmd: int, addr: int, n_beats: int) -> bytes:
    """A5 cmd addr32 count16(beats-1) crc32(BE, over the preceding 8 bytes)."""
    if not 1 <= n_beats <= MAX_BEATS:
        raise ValueError(f"Beat count {n_beats} outside 1..{MAX_BEATS}")
    hdr = struct.pack(">BBIH", SYNC_REQ, cmd, addr, n_beats - 1)
    return hdr + struct.pack(">I", zlib.crc32(hdr) & 0xFFFFFFFF)


def validate_range(addr: int, size: int) -> None:
    if addr < 0 or addr & 0xF:
        raise ValueError(f"Address {addr:#x} must be non-negative and 16-byte aligned")
    if size <= 0 or size & 0xF:
        raise ValueError(f"Length {size} must be a positive multiple of 16 bytes")
    if addr + size > DDR3_BYTES:
        raise ValueError("Request exceeds 256 MiB DDR3 address space")


def write_beats(ser: serial.Serial, addr: int, data: bytes, chunk_kb: int = 256) -> None:
    validate_range(addr, len(data))

    chunk_bytes = min(max(16, chunk_kb * 1024), MAX_BEATS * 16)
    offset = 0
    while offset < len(data):
        chunk = data[offset : offset + chunk_bytes]
        n_beats = len(chunk) // 16
        hdr = v3_request(CMD_WRITE_V3, addr + offset, n_beats)
        write_exact(ser, hdr + chunk)
        resp = read_exact(ser, 7)
        if resp[:2] == bytes((SYNC_RESP, CMD_WRITE_V3 | 0x80)):
            ser.close()
            raise RuntimeError(f"Loader rejected WRITE header CRC at 0x{addr + offset:08x} (status={resp[2]})")
        if resp[:2] != bytes((SYNC_RESP, CMD_WRITE_V3)):
            ser.close()
            raise RuntimeError(f"Unexpected WRITE response at 0x{addr + offset:08x}: {resp.hex()}")
        got_crc = struct.unpack(">I", resp[3:7])[0]
        exp_crc = zlib.crc32(resp[:2] + hdr[2:8] + chunk + resp[2:3]) & 0xFFFFFFFF
        if got_crc != exp_crc:
            ser.close()
            raise RuntimeError(
                f"Write CRC mismatch at 0x{addr + offset:08x}: hw=0x{got_crc:08x} host=0x{exp_crc:08x}"
            )
        if resp[2] != 0:
            raise RuntimeError(f"AXI WRITE error at 0x{addr + offset:08x}: BRESP={resp[2]}")
        offset += len(chunk)


def read_beats(ser: serial.Serial, addr: int, total_bytes: int, chunk_kb: int = 256) -> bytes:
    validate_range(addr, total_bytes)

    chunk_bytes = min(max(16, chunk_kb * 1024), MAX_BEATS * 16)
    out = bytearray()
    offset = 0
    while offset < total_bytes:
        n_bytes = min(chunk_bytes, total_bytes - offset)
        n_beats = n_bytes // 16
        request = v3_request(CMD_READ_V3, addr + offset, n_beats)
        write_exact(ser, request)
        hdr = read_exact(ser, 2)
        if hdr[1] == (CMD_READ_V3 | 0x80):
            read_exact(ser, 5)
            ser.close()
            raise RuntimeError(f"Loader rejected READ header CRC at 0x{addr + offset:08x}")
        if hdr[0] != SYNC_RESP or hdr[1] != CMD_READ_V3:
            ser.close()
            raise RuntimeError(f"Unexpected READ header at 0x{addr + offset:08x}: {hdr.hex()}")
        payload = read_exact(ser, n_bytes)
        trailer = read_exact(ser, 5)
        got_crc = struct.unpack(">I", trailer[1:])[0]
        exp_crc = zlib.crc32(hdr + request[2:8] + payload + trailer[:1]) & 0xFFFFFFFF
        if got_crc != exp_crc:
            ser.close()
            raise RuntimeError(
                f"Read CRC mismatch at 0x{addr + offset:08x}: hw=0x{got_crc:08x} host=0x{exp_crc:08x}"
            )
        if trailer[0] != 0:
            raise RuntimeError(f"AXI READ error at 0x{addr + offset:08x}: RRESP={trailer[0]}")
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


def run_upload(ser: serial.Serial, file_path: str, base_addr: int, verify: bool, chunk_kb: int = 256):
    with open(file_path, "rb") as f:
        blob = f.read()
    pad = (-len(blob)) & 0xF
    if pad:
        blob += b"\x00" * pad

    total = len(blob)
    validate_range(base_addr, total)
    chunk_bytes = min(max(16, chunk_kb * 1024), MAX_BEATS * 16)
    t0 = time.perf_counter()
    for off in range(0, total, chunk_bytes):
        chunk = blob[off : off + chunk_bytes]
        write_beats(ser, base_addr + off, chunk, chunk_kb=chunk_kb)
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
            rb = read_beats(ser, base_addr + off, n, chunk_kb=chunk_kb)
            if rb != blob[off : off + n]:
                raise AssertionError(f"Readback verification failed at 0x{base_addr + off:08x}")
        print(f"Verified {total / (1024 * 1024):.2f} MB readback in {time.perf_counter() - t1:.1f}s")


def cmd_step(ser: serial.Serial, tok_id: int, pos: int) -> tuple[int, int]:
    write_exact(ser, struct.pack(">BBHH", SYNC_REQ, CMD_STEP, tok_id, pos))
    resp = read_exact(ser, 8)
    if resp[0] != SYNC_RESP or resp[1] != CMD_STEP:
        ser.close()
        raise RuntimeError(f"Unexpected STEP response header: {resp.hex()}")
    out_tok, hw_cycles = struct.unpack(">HI", resp[2:8])
    if out_tok == 0xFFFF:
        raise RuntimeError("STEP failed: device returned error sentinel 0xffff")
    return out_tok, hw_cycles


def cmd_gen(ser: serial.Serial, tok_id: int, pos: int, n: int, eos0: int = 0xFFFF, eos1: int = 0xFFFF, on_token=None):
    """On-chip greedy loop: token/pos feed STEP #1, each argmax feeds the next. Returns [(token, cycles)]."""
    if not 1 <= n <= 0xFFFF or not 0 <= pos < 2048:
        raise ValueError("GEN needs 1 <= n and 0 <= pos < 2048")
    request = struct.pack(">BBHHHHH", SYNC_REQ, CMD_GEN, tok_id, pos, n, eos0, eos1)
    write_exact(ser, request + struct.pack(">I", zlib.crc32(request)))
    out = []
    while True:
        header = read_exact(ser, 3)
        if header == bytes((SYNC_RESP, 0xC6, 4)):
            crc = read_exact(ser, 4)
            if int.from_bytes(crc, "big") != zlib.crc32(header):
                ser.close()
                raise RuntimeError("GEN rejection CRC mismatch")
            raise RuntimeError("GEN request CRC rejected")
        resp = header + read_exact(ser, 9)
        if int.from_bytes(resp[8:], "big") != zlib.crc32(resp[:2] + request[2:] + resp[2:8]):
            ser.close()
            raise RuntimeError("GEN response CRC mismatch")
        if resp[0] != SYNC_RESP or resp[1] not in (CMD_GEN, CMD_GEN_LAST):
            ser.close()
            raise RuntimeError(f"Unexpected GEN response header: {resp.hex()}")
        tok, cyc = struct.unpack(">HI", resp[2:8])
        if tok == 0xFFFF:
            if resp[1] != CMD_GEN_LAST:
                ser.close()
            raise RuntimeError("GEN failed: device returned error sentinel 0xffff")
        out.append((tok, cyc))
        expected_last = len(out) == n or tok in (eos0, eos1) or pos + len(out) == 2048
        if (resp[1] == CMD_GEN_LAST) != expected_last:
            ser.close()
            raise RuntimeError("Unexpected GEN final frame")
        if on_token:
            try:
                on_token(tok)
            except BaseException as exc:
                if not expected_last:
                    ser.close()
                    raise RuntimeError("GEN callback failed; loader reset required before reuse") from exc
                raise
        if expected_last:
            return out
def bench_bursts(mb: int) -> int:
    if not 1 <= mb <= 255:
        raise ValueError("benchmark size must be between 1 and 255 MiB")
    return mb * 256


def cmd_bench(ser: serial.Serial, addr: int, n_bursts: int, clk_hz: float = 81_250_000.0) -> dict:
    """Raw DDR3 sequential read: n_bursts x 4 KiB, data discarded on-chip, cycles counted."""
    if addr < 0 or addr & 0xFFF or not 1 <= n_bursts <= 0xFFFF or addr + n_bursts * 4096 > DDR3_BYTES:
        raise ValueError("BENCH needs 4 KiB-aligned addr, 1..65535 bursts, inside 256 MiB")
    request = struct.pack(">BBIH", SYNC_REQ, CMD_BENCH, addr, n_bursts)
    write_exact(ser, request + struct.pack(">I", zlib.crc32(request)))
    header = read_exact(ser, 3)
    if header == bytes((SYNC_RESP, CMD_BENCH | 0x80, 4)):
        crc = read_exact(ser, 4)
        if int.from_bytes(crc, "big") != zlib.crc32(header):
            ser.close()
            raise RuntimeError("BENCH rejection CRC mismatch")
        raise RuntimeError("BENCH request CRC rejected")
    resp = header + read_exact(ser, 8)
    if int.from_bytes(resp[7:], "big") != zlib.crc32(resp[:2] + request[2:] + resp[2:7]):
        ser.close()
        raise RuntimeError("BENCH response CRC mismatch")
    if resp[0] != SYNC_RESP or resp[1] != CMD_BENCH:
        ser.close()
        raise RuntimeError(f"Unexpected BENCH response header: {resp.hex()}")
    if resp[2]:
        raise RuntimeError(f"BENCH failed: status={resp[2]} (2/3=AXI error, 4=invalid request)")
    cycles = struct.unpack(">I", resp[3:7])[0]
    nbytes = n_bursts * 4096
    return {"bytes": nbytes, "cycles": cycles, "MB_s": nbytes / (cycles / clk_hz) / 1e6}
def run_generate(ser: serial.Serial, prompt: str, max_new_tokens: int, tokenizer_path: str, on_chip: bool = False):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    ids = tok.encode(prompt).ids
    if not ids:
        raise ValueError("Prompt must contain at least one token")
    if max_new_tokens <= 0:
        raise ValueError("Token count must be positive")
    if len(ids) + max_new_tokens - 1 > 2048:
        raise ValueError("Prompt and generation exceed the 2048-token hardware context")
    print(f"Prompt ({len(ids)} tokens): {prompt!r}")

    t_prefill_start = time.perf_counter()
    nxt = 0
    prefill_cycles = 0
    for pos, tid in enumerate(ids):
        nxt, cyc = cmd_step(ser, tid, pos)
        prefill_cycles += cyc
    prefill_ms = (time.perf_counter() - t_prefill_start) * 1000.0

    gen_ids = [nxt]
    print(tok.decode([nxt]), end="", flush=True)
    decode_cycles = 0
    t_gen_start = time.perf_counter()
    eos_id = tok.token_to_id("<|im_end|>")
    eos2_id = tok.token_to_id("<|endoftext|>")
    if on_chip:
        if max_new_tokens > 1 and nxt not in (eos_id, eos2_id):
            frames = cmd_gen(ser, nxt, len(ids), max_new_tokens - 1,
                             0xFFFF if eos_id is None else eos_id,
                             0xFFFF if eos2_id is None else eos2_id,
                             on_token=lambda t: print(tok.decode([t]), end="", flush=True))
            for t, cyc in frames:
                gen_ids.append(t)
                decode_cycles += cyc
    else:
        for step_i in range(max_new_tokens - 1):
            if nxt in (eos_id, eos2_id):
                break
            pos = len(ids) + step_i
            nxt, cyc = cmd_step(ser, nxt, pos)
            decode_cycles += cyc
            gen_ids.append(nxt)
            print(tok.decode([nxt]), end="", flush=True)
    t_gen_elapsed = time.perf_counter() - t_gen_start
    print("\n")

    n_gen = len(gen_ids)
    n_dec = max(1, n_gen - 1)
    hw_hz = 81_250_000.0
    hw_tok_s = n_dec / max(decode_cycles / hw_hz, 1e-9) if decode_cycles > 0 else 0.0
    wall_tok_s = n_dec / max(t_gen_elapsed, 1e-9) if n_gen > 1 else 0.0
    print(f"--- Hardware Telemetry (ui_clk = 81.25 MHz, COM4 @ {ser.baudrate:,} baud) ---")
    print(f"Prefill ({len(ids)} tokens): {prefill_ms:.1f} ms ({prefill_cycles:,} cycles)")
    print(f"Decode  ({n_dec} steps): {decode_cycles:,} cycles | HW={hw_tok_s:.2f} tok/s | E2E Wall={wall_tok_s:.2f} tok/s")
    print(f"Full Output: {tok.decode(ids + gen_ids)!r}")


def run_bench_baud(port: str, kb: int = 512):
    for target in (3_000_000, 6_000_000, 12_000_000):
        ser = open_negotiated_uart(port, target)
        actual = ser.baudrate
        try:
            if actual != target:
                print(f"[SKIP] {target:,} baud -> fell back to {actual:,}")
                continue
            payload = os.urandom(kb * 1024)
            t0 = time.perf_counter()
            write_beats(ser, 0x00100000, payload, chunk_kb=256)
            dt_w = time.perf_counter() - t0
            t1 = time.perf_counter()
            rb = read_beats(ser, 0x00100000, len(payload), chunk_kb=256)
            dt_r = time.perf_counter() - t1
            assert rb == payload, f"Mismatch at {target}"
            print(
                f"[PASS] {actual/1e6:4.1f} Mbps ({kb} KB): "
                f"W={(kb)/dt_w:6.1f} KB/s, R={(kb)/dt_r:6.1f} KB/s"
            )
        finally:
            ser.close()
            time.sleep(2.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM4 or /dev/ttyUSB1)")
    parser.add_argument("--baud", type=int, default=12_000_000)
    parser.add_argument("--chunk-kb", type=int, default=256)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ping")

    p_mem = sub.add_parser("memtest")
    p_mem.add_argument("--kb", type=int, default=512)

    p_up = sub.add_parser("upload")
    p_up.add_argument("file")
    p_up.add_argument("--addr", type=lambda s: int(s, 0), default=0)
    p_up.add_argument("--verify", action="store_true")

    p_bench = sub.add_parser("bench-baud")
    p_bench.add_argument("--kb", type=int, default=512)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--prompt", default="The capital of France is")
    p_gen.add_argument("--tokens", type=int, default=32)
    p_gen.add_argument("--tokenizer", default="rtl_weights/tokenizer.json")

    p_gen.add_argument("--on-chip", action="store_true", help="GEN: token loop on FPGA, no per-token UART round trip")
    p_rd = sub.add_parser("bench-ddr3")
    p_rd.add_argument("--mb", type=int, default=64)
    p_rd.add_argument("--addr", type=lambda s: int(s, 0), default=0)
    args = parser.parse_args()
    if args.cmd == "bench-ddr3":
        try:
            bursts = bench_bursts(args.mb)
        except ValueError as exc:
            parser.error(str(exc))
    if args.cmd == "bench-baud":
        run_bench_baud(args.port, args.kb)
    else:
        ser = open_negotiated_uart(args.port, args.baud)
        try:
            if args.cmd == "ping":
                st = cmd_ping(ser)
                st["baud"] = ser.baudrate
                print(st)
            elif args.cmd == "memtest":
                run_memtest(ser, args.kb)
            elif args.cmd == "upload":
                run_upload(ser, args.file, args.addr, args.verify, chunk_kb=args.chunk_kb)
            elif args.cmd == "generate":
                run_generate(ser, args.prompt, args.tokens, args.tokenizer, args.on_chip)
            elif args.cmd == "bench-ddr3":
                for _ in range(2):
                    r = cmd_bench(ser, args.addr, bursts)
                print(f"DDR3 seq read: {r['bytes'] >> 20} MiB in {r['cycles']:,} cycles = {r['MB_s']:.1f} MB/s (ui_clk 81.25 MHz, 16 B/beat peak 1300 MB/s)")
        finally:
            ser.close()
