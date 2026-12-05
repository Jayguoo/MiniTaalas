cd /mnt/c/Users/Kaito/MiniTaalas
source .venv/bin/activate
for wb in 4 8; do
echo "=== w-bits=$wb lm-bits=8 ==="
python3 python/export_smollm2_q4.py --eval --w-bits $wb --lm-bits 8 --tokens 16 2>&1 | tail -12
done
