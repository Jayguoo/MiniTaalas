cd /mnt/c/Users/Kaito/MiniTaalas
export PATH=/home/jayjay/.local/oss-cad-suite/bin:$PATH
source .venv/bin/activate
make lint-ddr3 && make sim-ddr3-llm > /tmp/ddr3_llm_sim.log 2>&1
echo EXIT=$?
grep -E 'TESTS=|bit-exact|FAIL|Warning' /tmp/ddr3_llm_sim.log | head -30
