"""Run STEP(tok,pos=0) on the board, read KV cache from DDR3, compare with build/ref_kv_tok<TOK>.npz.
Usage: python scripts/board_kv_compare.py [COM4] [tok=504]
Addr = 0x0C000000 + (((l*3+g)<<19) | (is_v<<18) | (pos<<7)), 128 B (64 int16 LE) per entry
(matches rtl/ddr3_gqa_axi.sv:203 kv_slot_addr = KV_BASE + {slot, is_v, pos[10:0], 7'd0}).
"""
import sys
import numpy as np
sys.path.insert(0, "python")
import ddr3_host as h

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM4"
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 504
POS = 0
KV_BASE = 0x0C000000
ref = np.load(f"build/ref_kv_tok{TOK}.npz")
ser = h.open_negotiated_uart(PORT, 12_000_000)
print("ping:", h.cmd_ping(ser))
res = h.cmd_step(ser, TOK, POS)
print(f"STEP tok {TOK} pos {POS} -> {res}  (ref token {int(ref['token'])})")


def rd(l, g, is_v):
    a = KV_BASE + (((l * 3 + g) << 19) | (is_v << 18) | (POS << 7))
    return np.frombuffer(h.read_beats(ser, a, 128), dtype="<i2").astype(np.int64)


first = None
for l in range(30):
    out = []
    for name, key, is_v in (("K", "kv_k", 0), ("V", "kv_v", 1)):
        d = max(int(np.max(np.abs(rd(l, g, is_v) - ref[key][l, g].astype(np.int64)))) for g in range(3))
        out.append(f"{name} {'OK' if d == 0 else 'MISMATCH'} maxdiff={d}")
        if d and first is None:
            first = (l, name)
    print(f"L{l:02d}: " + " | ".join(out))
print("FIRST MISMATCH:", f"layer {first[0]} {first[1]}" if first else "none")
ser.close()
