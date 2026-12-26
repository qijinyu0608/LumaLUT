set -eu
for res in 320 480 160; do
   limit=$((1798297320 - $(date +%s)))
   if [ "$limit" -lt 90 ]; then exit 0; fi
   timeout -k 5 "$limit" bash train_group.sh 25 128 "$res" 72 0.003
done
