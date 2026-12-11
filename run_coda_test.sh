#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_bin="${PYTHON:-python}"
coda_root="${CODA_ROOT:-data/CODA}"
device="${DEVICE:-cuda:0}"
results_dir="${RESULTS_DIR:-results}"

models=(
  yolo26n
  grounding_dino_tiny
  florence2_base_ft
  florence2_base_ft_open_vocab
)

prediction_args=()
for model in "${models[@]}"; do
  output="$results_dir/coda_${model}.json"
  printf 'Running %s on the full CODA test split\n' "$model"
  "$python_bin" -u run_coda.py \
    --coda-root "$coda_root" --split test --model "$model" \
    --device "$device" --output "$output"
  prediction_args+=(--prediction "$model=$output")
done

"$python_bin" analyze_coda.py \
  --coda-root "$coda_root" --split test \
  "${prediction_args[@]}" --output "$results_dir/coda_summary.json"
