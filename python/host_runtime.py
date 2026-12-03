"""
Interactive 3 Mbps UART host runtime for MiniTaalas on Digilent Arty A7-100T.
Supports unlimited streaming within the trained positional window (0..127) via
sliding-window KV-cache refresh and clean story resets on <|endoftext|>.
"""

import argparse
import os
import struct
import time
import serial


def step_fpga(ser: serial.Serial, token_id: int, pos: int) -> tuple[int, int]:
    """Send (token_id, pos) over UART and read back (next_token_id, hw_cycles)."""
    tok_hi = (token_id >> 8) & 0x01
    tok_lo = token_id & 0xFF
    ser.write(struct.pack("BBB", tok_hi, tok_lo, pos & 0xFF))

    resp = ser.read(6)
    if len(resp) != 6:
        raise TimeoutError(f"Expected 6 response bytes at pos={pos}, got {len(resp)}")

    out_hi, out_lo, cycles = struct.unpack(">BBI", resp)
    out_token = ((out_hi & 0x01) << 8) | out_lo
    return out_token, cycles


def run_chat(
    port: str,
    baud: int,
    tokenizer_path: str,
    prompt: str,
    max_new_tokens: int,
    clk_mhz: float,
    max_ctx: int,
    window_keep: int,
    stop_on_eos: bool,
):
    tokenizer = None
    eos_id = None
    if os.path.exists(tokenizer_path):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(tokenizer_path)
        eos_id = tokenizer.token_to_id("<|endoftext|>")
        prompt_ids = tokenizer.encode(prompt).ids or [0]
    else:
        print(f"[Warn] Tokenizer not found at {tokenizer_path}; running raw token ID benchmark.")
        prompt_ids = [1, 2, 3, 4]

    if len(prompt_ids) > max_ctx:
        prompt_ids = prompt_ids[-max_ctx:]

    ser = serial.Serial(port, baudrate=baud, timeout=2.0)
    time.sleep(0.1)
    ser.reset_input_buffer()

    pos = 0
    generated_ids = list(prompt_ids)

    # 1. Prefill prompt tokens into on-chip KV cache
    next_tok = prompt_ids[-1]
    for tid in prompt_ids:
        next_tok, _ = step_fpga(ser, tid, pos)
        pos += 1

    # 2. Autoregressive generation loop (max_new_tokens == 0 -> unlimited)
    gen_cycles = 0
    gen_count = 0
    prev_text = ""
    if tokenizer:
        prev_text = tokenizer.decode(generated_ids)
        print(prev_text, end="", flush=True)

    try:
        while max_new_tokens == 0 or gen_count < max_new_tokens:
            if eos_id is not None and next_tok == eos_id:
                if stop_on_eos:
                    break
                print("\n\n---\n", end="", flush=True)
                # Reset KV cache to pos=0 so the next story starts in trained positions
                generated_ids = [eos_id]
                prev_text = tokenizer.decode(generated_ids) if tokenizer else ""
                next_tok, cyc = step_fpga(ser, eos_id, 0)
                pos = 1
                gen_cycles += cyc
                gen_count += 1
                continue

            generated_ids.append(next_tok)
            if tokenizer:
                full_text = tokenizer.decode(generated_ids)
                delta = full_text[len(prev_text):]
                if "\ufffd" not in delta:
                    print(delta, end="", flush=True)
                    prev_text = full_text

            if pos >= max_ctx:
                # Slide inside the trained pos_emb[0..max_ctx] window
                ctx = generated_ids[-window_keep:]
                pos = 0
                cyc = 0
                for tid in ctx:
                    next_tok, cyc = step_fpga(ser, tid, pos)
                    pos += 1
                gen_cycles += cyc
                gen_count += 1
            else:
                next_tok, cyc = step_fpga(ser, next_tok, pos)
                gen_cycles += cyc
                gen_count += 1
                pos += 1
    except KeyboardInterrupt:
        pass
    finally:
        if tokenizer:
            tail = tokenizer.decode(generated_ids)[len(prev_text):]
            if tail:
                print(tail, end="", flush=True)
        ser.close()

    if gen_count > 0 and gen_cycles > 0:
        avg_cycles = gen_cycles / gen_count
        avg_us = avg_cycles / clk_mhz
        tok_per_sec = 1e6 / avg_us
        print(f"\n\n=== MiniTaalas Arty A7-100T Silicon Metrics ===")
        print(f"Tokens Generated:  {gen_count}")
        print(f"Avg HW Latency:    {avg_cycles:,.0f} cycles ({avg_us:.1f} us/token @ {clk_mhz:.0f} MHz)")
        print(f"Raw Silicon Speed: {tok_per_sec:,.1f} tokens/sec")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM4 or /dev/ttyUSB1)")
    parser.add_argument("--baud", type=int, default=3_000_000)
    parser.add_argument("--tokenizer", default="rtl_weights/tokenizer.json")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=0, help="0 = unlimited (Ctrl+C to stop)")
    parser.add_argument("--max-ctx", type=int, default=127, help="Max trained pos_emb index (127 for seq_len=128)")
    parser.add_argument("--window-keep", type=int, default=64, help="Recent tokens kept on KV-cache slide")
    parser.add_argument("--stop-on-eos", action="store_true", help="Stop at <|endoftext|> instead of starting a new story")
    parser.add_argument("--clk-mhz", type=float, default=100.0)
    args = parser.parse_args()
    run_chat(
        args.port,
        args.baud,
        args.tokenizer,
        args.prompt,
        args.max_tokens,
        args.clk_mhz,
        args.max_ctx,
        args.window_keep,
        args.stop_on_eos,
    )
