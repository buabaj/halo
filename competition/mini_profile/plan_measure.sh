#!/usr/bin/env bash
# The checkpointing plan against the fully checkpointed tree at one point of the Mini row, in one container: after one
# discarded launch, <repeats> launches of each, interleaved, the plan under a ceiling on its peak allocated memory.
#   bash competition/mini_profile/plan_measure.sh <name> <seq>x<batch> <ceiling GiB> [repeats]
# keeps every launch's PLAN_MEASURE line and log under /mnt/halo/plan-measure/<name>/<point>.
set -euo pipefail

name="$1"
point="$2"
ceiling="$3"
repeats="${4:-2}"
row=inkling2-mini-sft-lora-1gpu
root=/tmp/reference
data_archive="/mnt/halo/kit-data-$(git rev-parse --short=8 HEAD:scripts/benchmarks/reference)-$(git rev-parse --short=8 HEAD:halo/data).tar"
kept="/mnt/halo/plan-measure/$name/$point"

mkdir -p "$root" "$kept"
git ls-files --deleted -z | xargs -0 -r git checkout --
if [ -f "$data_archive" ] && [ ! -d "$root/data" ]; then
    tar -xf "$data_archive" -C "$root"
fi

launch() {
    local label="$1"
    shift
    local out="$root/plan-measure/$point/$label"
    python competition/mini_profile/plan_measure.py "$row" "$point" --root "$root" --out "$out" "$@" 2>&1 \
        | grep -E "^PLAN_MEASURE|^REFERENCE_RESULT|launch (failed|does not fit|timed out)|Error" | cut -c1-6000 \
        | sed "s/^/[$label] /" | tee -a "$kept/results.txt"
    cp "$out/launch.log" "$kept/$label.log" 2>/dev/null || true
}

launch warm-up
for repeat in $(seq 1 "$repeats"); do
    launch "full-$repeat"
    launch "plan-$repeat" --override=--gradient_checkpointing_plan=auto \
        "--override=--gradient_checkpointing_plan_peak_gib=$ceiling"
done
