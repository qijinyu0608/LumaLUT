#!/bin/bash
set -eu
side=$1; width=$2; resolution=$3; epochs=$4; lr=$5
manifest=data/prepared/scenes.json
if [ "$resolution" != 160 ]; then manifest="data/prepared/scenes$resolution.json"; fi
dir="experiments/s$side-h$width-r$resolution-e$epochs-lr$lr"
for seed in 42 43 44;do
  mkdir -p "$dir/$seed"
  for variant in guided spatial global; do
    out="$dir/$seed/$variant"
    if [ -s "$out.pt" ] && grep -q '最佳权重' "$out.log"; then continue; fi
    date -u
    echo "$out"
    python -u -m lumalut train "$manifest" --device cuda --variant "$variant" --size "$side" --hidden "$width" --seed "$seed" --batch 24 --epochs "$epochs" --lr "$lr" --output "$out.pt" >"$out.log" 2>&1 || { tail -12 "$out.log"; exit 1; }
    tail -2 "$out.log"
    if [ "$seed" = 42 ] && [ "$variant" = guided ]; then
      python -m lumalut export-web "$out.pt" "$out.json"
    fi
  done
done
touch "$dir/done"

