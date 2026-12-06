import contextlib
import importlib.util
import io
import pathlib
import sys
import types
import unittest
import zlib
import struct
from unittest.mock import patch


serial = types.ModuleType("serial")
serial.Serial = object
with patch.dict(sys.modules, {"serial": serial}):
    spec = importlib.util.spec_from_file_location("ddr3_host", pathlib.Path(__file__).with_name("ddr3_host.py"))
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)


class BenchCliTests(unittest.TestCase):
    def test_benchmark_size_boundaries(self):
        self.assertEqual(host.bench_bursts(1), 256)
        self.assertEqual(host.bench_bursts(255), 65280)
        for mb in (0, -1, 256):
            with self.assertRaises(ValueError):
                host.bench_bursts(mb)


class NegotiationTests(unittest.TestCase):
    def test_baud_negotiation_does_not_modify_memory(self):
        ser = types.SimpleNamespace(baudrate=0, flush=lambda: None, close=lambda: None)
        with patch.object(host, "open_uart", return_value=ser), patch.object(
            host, "cmd_ping", return_value={"init_calib_complete": True}
        ), patch.object(host, "cmd_set_baud", return_value=6000000), patch.object(
            host, "write_beats", side_effect=AssertionError("unexpected DDR write")
        ), patch.object(host.time, "sleep"):
            self.assertIs(host.open_negotiated_uart("COM4", 6000000), ser)
        self.assertEqual(ser.baudrate, 6000000)


class GenerationValidationTests(unittest.TestCase):
    def generate(self, prompt_ids, count):
        tokenizer = types.SimpleNamespace(
            encode=lambda _: types.SimpleNamespace(ids=prompt_ids),
            decode=lambda _: "x",
            token_to_id=lambda _: None,
        )
        tokenizers = types.ModuleType("tokenizers")
        tokenizers.Tokenizer = types.SimpleNamespace(from_file=lambda _: tokenizer)
        calls = []
        with patch.dict(sys.modules, {"tokenizers": tokenizers}), patch.object(
            host, "cmd_step", side_effect=lambda ser, token, pos: (calls.append(pos) or 1, 1)
        ), contextlib.redirect_stdout(io.StringIO()):
            try:
                host.run_generate(types.SimpleNamespace(baudrate=1), "prompt", count, "unused")
            except ValueError:
                self.assertEqual(calls, [])
                raise
        return calls

    def test_invalid_inputs_never_send_steps(self):
        for ids, count in (([], 1), ([1], 0), ([1], -1), ([1] * 2049, 1), ([1] * 2048, 2)):
            with self.subTest(length=len(ids), count=count), self.assertRaises(ValueError):
                self.generate(ids, count)

    def test_last_hardware_position_is_allowed(self):
        self.assertEqual(self.generate([1] * 2048, 1)[-1], 2047)
        self.assertEqual(self.generate([1] * 2047, 2)[-1], 2047)


class GenBenchTests(unittest.TestCase):
    class S:
        def __init__(self, buf): self.buf, self.sent, self.closed = buf, b"", False
        def write(self, d):
            self.sent += d
            if d[1] in (6, 7):
                size = 12 if d[1] == 6 else 11
                buf = bytearray(self.buf)
                for start in range(0, len(buf), size):
                    frame = buf[start:start + size]
                    if len(frame) == size and int.from_bytes(frame[-4:], "big") == zlib.crc32(frame[:-4]):
                        crc = zlib.crc32(frame[:2] + d[2:-4] + frame[2:-4])
                        buf[start + size - 4:start + size] = struct.pack(">I", crc)
                self.buf = bytes(buf)
            return len(d)
        def read(self, n):
            d, self.buf = self.buf[:n], self.buf[n:]
            return d
        def close(self): self.closed = True

    @staticmethod
    def frame(data):
        return data + struct.pack(">I", zlib.crc32(data))

    def test_gen_frames(self):
        import struct
        fr = lambda m, t, c: self.frame(struct.pack(">BBHI", 0x5A, m, t, c))
        s = self.S(fr(6, 10, 1) + fr(6, 11, 2) + fr(0x86, 12, 3))
        seen = []
        self.assertEqual(host.cmd_gen(s, 9, 4, 3, on_token=seen.append), [(10, 1), (11, 2), (12, 3)])
        self.assertEqual(seen, [10, 11, 12])
        self.assertEqual(s.sent, self.frame(struct.pack(">BBHHHHH", 0xA5, 6, 9, 4, 3, 0xFFFF, 0xFFFF)))
        self.assertEqual(host.cmd_gen(self.S(fr(0x86, 7, 1)), 9, 4, 5, eos0=7), [(7, 1)])
        s = self.S(fr(0x86, 7, 1))
        with self.assertRaises(RuntimeError):
            host.cmd_gen(s, 9, 4, 5)
        self.assertTrue(s.closed)
        self.assertEqual(host.cmd_gen(self.S(fr(0x86, 7, 1)), 9, 2047, 5), [(7, 1)])
        s = self.S(fr(0x86, 7, 1))
        with self.assertRaisesRegex(ValueError, "callback"):
            host.cmd_gen(s, 9, 4, 1, on_token=lambda _: (_ for _ in ()).throw(ValueError("callback")))
        self.assertFalse(s.closed)
        s = self.S(fr(6, 7, 1) + fr(0x86, 8, 1))
        with self.assertRaisesRegex(RuntimeError, "loader reset required") as raised:
            host.cmd_gen(s, 9, 4, 2, on_token=lambda _: (_ for _ in ()).throw(ValueError("callback")))
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertEqual(str(raised.exception.__cause__), "callback")
        self.assertTrue(s.closed)
        with self.assertRaises(RuntimeError):
            host.cmd_gen(self.S(fr(0x86, 0xFFFF, 0)), 9, 4, 5)
        with self.assertRaises(RuntimeError):
            host.cmd_gen(self.S(fr(6, 1, 1) + fr(6, 2, 1)), 9, 4, 1)
        for bad in ((9, 2048, 1), (9, 0, 0)):
            with self.assertRaises(ValueError):
                host.cmd_gen(self.S(b""), *bad)

    def test_crc_rejection_and_corrupt_responses(self):
        for command, rejected, good in (
            (lambda s: host.cmd_gen(s, 1, 0, 1), b"\x5a\xc6\x04", struct.pack(">BBHI", 0x5a, 0x86, 1, 1)),
            (lambda s: host.cmd_bench(s, 0, 1), b"\x5a\x87\x04", b"\x5a\x07\x00\x00\x00\x00\x01"),
        ):
            with self.assertRaisesRegex(RuntimeError, "request CRC rejected"):
                command(self.S(self.frame(rejected)))
            bad = bytearray(self.frame(good))
            bad[2] ^= 1
            ser = self.S(bytes(bad))
            with self.assertRaisesRegex(RuntimeError, "CRC mismatch"):
                command(ser)
            self.assertTrue(ser.closed)

    def test_bench(self):
        import struct
        s = self.S(self.frame(b"\x5a\x07\x00" + struct.pack(">I", 81_250_000)))
        r = host.cmd_bench(s, 0x1000, 256)
        self.assertEqual(s.sent, self.frame(struct.pack(">BBIH", 0xA5, 7, 0x1000, 256)))
        self.assertAlmostEqual(r["MB_s"], 1048576.0 / 1e6 * 1.0, places=3)
        with self.assertRaises(RuntimeError):
            host.cmd_bench(self.S(self.frame(b"\x5a\x07\x04\0\0\0\0")), 0, 1)
        with self.assertRaises(ValueError):
            host.cmd_bench(self.S(b""), 16, 1)

class V3FrameTests(unittest.TestCase):
    def test_v3_request_crc_and_bounds(self):
        import struct, zlib
        r = host.v3_request(host.CMD_WRITE_V3, 0x1230, 0x10000)
        self.assertEqual(len(r), 12)
        self.assertEqual(struct.unpack(">H", r[6:8])[0], 0xFFFF)
        self.assertEqual(struct.unpack(">I", r[8:])[0], zlib.crc32(r[:8]))
        for n in (0, 0x10001):
            with self.assertRaises(ValueError):
                host.v3_request(host.CMD_READ_V3, 0, n)
        self.assertEqual(1 << host.ADDR_WIDTH, host.DDR3_BYTES)

    def test_reject_status_is_error(self):
        class S:
            closed = False
            def write(self, d): return len(d)
            def read(self, n):
                d, self.buf = self.buf[:n], self.buf[n:]
                return d
            def close(self): self.closed = True
        s = S(); s.buf = b"\x5a\xa2\x04\0\0\0\0"
        with self.assertRaises(RuntimeError):
            host.write_beats(s, 0, bytes(16))
        self.assertTrue(s.closed)
        s = S(); s.buf = b"\x5a\xa3\x04\0\0\0\0"
        with self.assertRaises(RuntimeError):
            host.read_beats(s, 0, 16)
        self.assertTrue(s.closed)

if __name__ == "__main__":
    unittest.main()
