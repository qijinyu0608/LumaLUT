#!/bin/bash
# Run from the project root with the prepared manifests and frozen weights.
# GPU tasks run serially. Use a fresh experiments directory if inputs change.
set -e
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.32
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.58
mkdir -p experiments/whole experiments/cross
full=data/prepared/uhdll-4k.json
zeng=(--reference zeng .external/zeng-srgb/classifier.pth .external/zeng-srgb/LUTs.pth)
uhd=(--reference uhdfour .external/uhdfour-reference .external/UHD_checkpoint.pt)
zero=(--reference zero_dce .external/Zero-DCE .external/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth)
hvi=(--reference hvi_cidnet .external/HVI-CIDNet .external/wo_perc.pth)
ret=(--reference retinexformer .external/Retinexformer .external/LOL_v1.pth)
quality=(--warmup 0 --repeats 1 --skip-memory)
variants=(learned_global learned_spatial learned_refined)

benchmark_run() {
    local dir=$1 manifest=$2
    shift 2
    if test -s "$dir/report.json"; then return 0; fi
    if test -s "$dir/partial.json"; then set -- "$@" --resume; fi
    echo "$(date) $dir"
    mkdir -p "$dir"
    python -m lumalut benchmark "$manifest" --output "$dir" --device mps --lpips "$@" > "$dir.log" 2>&1 ||
        { tail -25 "$dir.log"; return 1; }
    tail -2 "$dir.log"
}

for split in grouped scenes; do
    for seed in 42 43 44; do
        dir=experiments/$split/$seed
        mkdir -p "$dir"
        for variant in global spatial; do
            if test -s "$dir/$variant.pt" && grep -q '最佳权重' "$dir/$variant.log"; then continue; fi
            echo "$(date) $dir/$variant"
            python -m lumalut train "data/prepared/$split.json" --output "$dir/$variant.pt" --variant "$variant" \
                --device mps --batch 24 --epochs 18 --seed "$seed" > "$dir/$variant.log" 2>&1 ||
                { tail -25 "$dir/$variant.log"; exit 1; }
        done
    done
done
python -m lumalut export-web experiments/scenes/42/spatial.pt experiments/scenes/LumaLUT-Scene-42.json
python -m tests.check_whole_inference cpu experiments/whole/ffn-cpu.csv
python -m tests.check_whole_inference mps experiments/whole/ffn-mps.csv

# Reuse archived tile predictions when available. They do not enter the 4K main table.
benchmark_run experiments/uhdll-extra/hvi_cidnet "$full" "${quality[@]}" "${hvi[@]}" \
    --methods hvi_cidnet --reference-tiles --save-samples 3
if ! test -s experiments/uhdll-extra/retinexformer/first-67.csv; then
    benchmark_run experiments/uhdll-extra/retinexformer "$full" "${quality[@]}" "${ret[@]}" \
        --methods retinexformer --reference-tiles --limit 67 --save-samples 3
fi

old=(--global-model experiments/global.pt --spatial-model experiments/spatial.pt)
benchmark_run experiments/whole/hvi_cidnet "$full" "${hvi[@]}" --methods hvi_cidnet --save-samples 3
benchmark_run experiments/whole/common "$full" "${old[@]}" "${zeng[@]}" "${uhd[@]}" "${zero[@]}" --save-samples 3
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.62 benchmark_run experiments/whole/retinexformer "$full" \
    "${ret[@]}" --methods retinexformer --retinex-ffn-rows 216 --save-samples 3

for split in grouped scenes; do
    for seed in 42 43 44; do
        dir=experiments/$split/$seed
        lut=(--global-model "$dir/global.pt" --spatial-model "$dir/spatial.pt")
        opts=(--save-samples 3)
        if test "$split" = scenes && test "$seed" != 42; then opts=("${quality[@]}"); fi
        PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 benchmark_run "experiments/whole/$split-$seed" "$full" \
            "${opts[@]}" "${lut[@]}" --methods "${variants[@]}" learned_no_spatial learned_downsample
        for data in LOL-v1 LOL-v2-real; do
            cross=experiments/cross/$data
            manifest=data/prepared/$data.json
            name=$split-$seed
            if test "$split" = grouped; then name=$seed; fi
            if test "$name" = 42; then
                benchmark_run "$cross/main" "$manifest" "${quality[@]}" --save-samples 3 "${lut[@]}" \
                    "${zero[@]}" "${ret[@]}" "${hvi[@]}" "${zeng[@]}" "${uhd[@]}" \
                    --methods input gamma "${variants[@]}" zeng uhdfour zero_dce retinexformer hvi_cidnet
                benchmark_run "$cross/old" "$manifest" "${quality[@]}" "${old[@]}" --methods "${variants[@]}"
            else
                benchmark_run "$cross/$name" "$manifest" "${quality[@]}" "${lut[@]}" --methods "${variants[@]}"
            fi
        done
    done
done
python -m tests.check_reference_protocols --hvi-cidnet --output experiments/cross/hvi-lol-protocol.csv
benchmark_run experiments/scale/public "$full" "${quality[@]}" --downsample-references \
    "${hvi[@]}" "${ret[@]}" --methods hvi_cidnet retinexformer

for method in hvi_cidnet retinexformer; do
    dir=experiments/transfer/$method
    mkdir -p "$dir"
    if test "$method" = hvi_cidnet; then args=("${hvi[@]}"); else args=("${ret[@]}"); fi
    for seed in 42 43 44; do
        if test -s "$dir/$seed.pth" && grep -q '^18/18 loss' "$dir/$seed.log"; then continue; fi
        echo "$(date) $method $seed"
        python -m scripts.finetune_references "$method" "${args[2]}" "${args[3]}" "$dir/$seed.pth" \
            --manifest data/prepared/scenes.json --seed "$seed" --device mps > "$dir/$seed.log" 2>&1 ||
            { tail -25 "$dir/$seed.log"; exit 1; }
        tail -2 "$dir/$seed.log"
    done
done

python -m tests.check_generalization
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.62
for seed in 42 43 44; do
    hvi[3]=experiments/transfer/hvi_cidnet/$seed.pth
    ret[3]=experiments/transfer/retinexformer/$seed.pth
    opts=("${quality[@]}")
    if test "$seed" = 42; then opts=(--save-samples 3); fi
    benchmark_run "experiments/whole/hvi_cidnet-$seed" "$full" "${opts[@]}" "${hvi[@]}" --methods hvi_cidnet
    benchmark_run "experiments/whole/retinexformer-$seed" "$full" "${opts[@]}" "${ret[@]}" \
        --retinex-ffn-rows 216 --methods retinexformer
    for data in LOL-v1 LOL-v2-real; do
        benchmark_run "experiments/cross/$data/transfer-$seed" "data/prepared/$data.json" \
            "${quality[@]}" "${hvi[@]}" "${ret[@]}" --methods hvi_cidnet retinexformer
    done
    if test "$seed" = 42; then
        benchmark_run experiments/scale/transfer "$full" "${quality[@]}" --downsample-references \
            "${hvi[@]}" "${ret[@]}" --methods hvi_cidnet retinexformer
    fi
done
