import sys, random, struct
sys.path.insert(0, "python")
import ddr3_host as h
PORT = sys.argv[1] if len(sys.argv) > 1 else "COM4"
BIN = "rtl_weights/smollm2_135m_q4_lm8.bin"
data = open(BIN, "rb").read()
ser = h.open_negotiated_uart(PORT, 12_000_000)
print("ping:", h.cmd_ping(ser))
def chk(name, addr, n):
    got = h.read_beats(ser, addr, n)
    ok = got == data[addr:addr + n]
    bad = next((i for i in range(n) if got[i] != data[addr + i]), None)
    print(f"{name:12s} addr=0x{addr:08x} len={n:8d} {'OK' if ok else 'MISMATCH first@' + str(bad)}")
    return ok
chk("header", 0, 4096)
chk("layer0", 0x1000, 65536)
lm = struct.unpack_from("<I", data, 4)[0] if False else None
n = len(data)
chk("tail", (n - 65536) // 16 * 16, 65536)
random.seed(1)
bad = 0
for i in range(64):
    a = random.randrange(0, (n - 4096) // 16) * 16
    if not chk(f"rand{i}", a, 4096): bad += 1
print("random chunks mismatched:", bad)
for t in (504, 504, 504, 1500):
    print("STEP tok", t, "->", h.cmd_step(ser, t, 0))
ser.close()
