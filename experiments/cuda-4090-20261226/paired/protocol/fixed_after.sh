set -eu
while [ ! -e experiments/complete ]; do
  if (( $(date +%s) >= 1798298580 )); then exit 1; fi
  sleep 5
done
name=$(python -c 'import json;print(json.load(open("experiments/selected/selection.json"))["group"])')
if [ ! -e "experiments/fixed_mean/$name.csv" ]; then
  limit=$((1798298640-$(date +%s)))
  if (( limit > 90 )); then PYTHONPATH=. timeout "$limit" python -u experiments/protocol/fixed_mean.py "$name"; fi
fi
