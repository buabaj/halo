#!/usr/bin/env bash
# The manifest's run.command from fresh clones of the head and of the base commit, with an empty HF cache and no
# token, as the judges' rerun starts. The head runs first, so its time holds the model download.
#   bash competition/mini_profile/run_command_check.sh <base commit> <seq>x<batch>
set -euo pipefail

base="$1"
point="$2"
head="$(git rev-parse HEAD)"
work=/tmp/run-check
kept=/mnt/halo/run-check/"${head:0:8}"

mkdir -p "$work" "$kept"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN REF_ROOT
export HF_HOME="$work/hf" HF_DATASETS_CACHE="$work/hf/datasets"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for side in head base; do
    commit="${!side}"
    git clone -q --no-hardlinks . "$work/$side"
    git -C "$work/$side" checkout -q "$commit"
    start=$(date +%s)
    (
        cd "$work/$side"
        HALO_DATA_ROOT="$work/scratch-$side" python scripts/benchmarks/reference/compare.py measure \
            inkling2-mini-sft-lora-1gpu --point "$point" > "$kept/$side.txt" 2>&1
    ) || echo "RUN_COMMAND_CHECK $side failed"
    tail -1 "$kept/$side.txt"
    echo "RUN_COMMAND_CHECK $side $commit seconds $(($(date +%s) - start))"
done
