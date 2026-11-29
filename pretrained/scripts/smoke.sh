#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
run_dir=${1:-results/contract-smoke}
python -m dystopian_wsp.cli validate-inputs --config configs/synthetic.toml --dataset data/synthetic.json
python -m dystopian_wsp.cli smoke --config configs/synthetic.toml --dataset data/synthetic.json --output "$run_dir"
python -m dystopian_wsp.cli validate-run --output "$run_dir"
