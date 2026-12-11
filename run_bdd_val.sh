#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_bin="${PYTHON:-python}"
bdd_root="${BDD_ROOT:-data/BDD100k/val}"
device="${DEVICE:-cuda:0}"
results_dir="${RESULTS_DIR:-results}"

dataset_args=(--images-dir "$bdd_root/images" --labels "$bdd_root/annotations")
models=(
  yolo26n
  grounding_dino_tiny
  florence2_base_ft
  florence2_base_ft_open_vocab
)

for model in "${models[@]}"; do
  predictions="$results_dir/bdd_${model}.json"
  summary="$results_dir/bdd_${model}_summary.json"

  printf 'Running %s on the full BDD100K validation split\n' "$model"
  "$python_bin" -u run_bdd.py "${dataset_args[@]}" \
    --model "$model" --device "$device" --output "$predictions"
  "$python_bin" -u analyze_bdd.py "${dataset_args[@]}" \
    --prediction "$predictions" --output "$summary"
done
