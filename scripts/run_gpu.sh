#!/usr/bin/env bash
# Full run on a rented GPU box. Usage:
#   export HF_TOKEN=hf_...            # token from an account that accepted the Llama 3.1 license
#   bash scripts/run_gpu.sh [config]  # default configs/llama31_8b.yaml
# Every stage is resumable on its own:  python -m sandbag.cli <stage> --config <config>
set -euo pipefail
CONFIG=${1:-configs/llama31_8b.yaml}
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
  pip install -q -e .
else
  . .venv/bin/activate
fi

export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}
: "${HF_TOKEN:?set HF_TOKEN first (see README, step 1)}"
python - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
print("HF user:", api.whoami()["name"])
try:
    api.model_info("meta-llama/Llama-3.1-8B-Instruct")
    print("Llama-3.1-8B-Instruct: access OK")
except Exception as e:
    print("WARNING: cannot access meta-llama/Llama-3.1-8B-Instruct yet:", type(e).__name__)
EOF
nvidia-smi --query-gpu=name,memory.total --format=csv

# 1) two-minute real-model smoke test (ungated small model) so failures are cheap
python -m sandbag.cli all --config configs/smoke_hf.yaml 2>&1 | tee runs_smoke.log

# 2) the real run, stage by stage, logging each
mkdir -p logs
for s in data cache pwlock_train pwlock_cache behavior probes noise figures report; do
  python -m sandbag.cli "$s" --config "$CONFIG" 2>&1 | tee "logs/$(basename "$CONFIG" .yaml)_$s.log"
done
echo "Done. Results: runs/*/results/RESULTS.md, figures: runs/*/figures/"
