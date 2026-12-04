import contextlib
import importlib.util
import io
import pathlib
import sys
import types
import unittest
from unittest.mock import patch


serial = types.ModuleType("serial")
serial.Serial = object
with patch.dict(sys.modules, {"serial": serial}):
    spec = importlib.util.spec_from_file_location("ddr3_host", pathlib.Path(__file__).with_name("ddr3_host.py"))
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)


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
