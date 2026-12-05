cd /mnt/c/Users/Kaito/MiniTaalas
export PATH=/home/jayjay/.local/oss-cad-suite/bin:$PATH
source .venv/bin/activate
make lint-ddr3 > /tmp/ddr3_lint.log 2>&1; echo LINT=$?
make sim-ddr3-llm > /tmp/ddr3_llm_sim6.log 2>&1
echo EXIT=$? > /tmp/ddr3_llm_sim6.done
