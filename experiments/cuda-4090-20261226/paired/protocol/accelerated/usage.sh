set -eu
limit=$((1798297380 - $(date +%s)))
if ((limit>0)); then
    timeout "$limit" nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,nounits -l 5
fi
