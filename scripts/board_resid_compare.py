"""Run STEP and compare layer-0 residual dumps with the bit-exact reference.

Usage: python scripts/board_resid_compare.py [COM4] [token=504]
Requires a DBG_DUMP=1, DBG_LAYER=0 bitstream and build/ref_kv_tok<TOKEN>.npz.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import ddr3_host as h

port = sys.argv[1] if len(sys.argv) > 1 else "COM4"
tok = int(sys.argv[2]) if len(sys.argv) > 2 else 504
with np.load(f"build/ref_kv_tok{tok}.npz") as ref:
    ser = h.open_negotiated_uart(port, 12_000_000)
    try:
        print("ping:", h.cmd_ping(ser))
        print(f"STEP tok {tok} pos 0 -> {h.cmd_step(ser, tok, 0)} (ref token {int(ref['token'])})")
        first = None
        for name, addr, key in (("attention-context", 0x0EE02000, "ctx"),
                                ("post-attention", 0x0EE00000, "x_att"),
                                ("post-FFN", 0x0EE01000, "x_res")):
            data = h.read_beats(ser, addr, 576 * 4)
            got = np.frombuffer(data, dtype="<i4").astype(np.int64)
            diff = got - ref[key][0].astype(np.int64)
            mismatches = np.flatnonzero(diff)
            first_idx = int(mismatches[0]) if mismatches.size else None
            print(f"{name}: max|diff|={int(np.max(np.abs(diff)))} "
                  f"first={first_idx} mismatches={mismatches.size}")
            if key == "ctx":
                names = "score_max sb_rd_cap p1_d_cap inv_lo qk_sc_written nm_prob vacc0_hi cfg_pos".split()
                for hd in range(3):
                    print(f"  probe h{hd}:", dict(zip(names, got[hd * 8:hd * 8 + 8].tolist())))
                for hd in range(9):
                    s = slice(hd * 64, hd * 64 + 64)
                    print(f"  head {hd}: mism={np.count_nonzero(diff[s])} max={int(np.max(np.abs(diff[s])))} "
                          f"got[:6]={got[s][:6].tolist()} ref[:6]={ref[key][0][s][:6].tolist()}")
            if mismatches.size and first is None:
                first = name
        print(f"First divergent stage: {first or 'none'}")
    finally:
        ser.close()
