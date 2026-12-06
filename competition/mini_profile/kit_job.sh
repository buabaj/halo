#!/usr/bin/env bash
# One reference-kit job in a fresh Modal container: the kit's root sits on the container's own disk, which takes its
# many small files quickly, and the row's data and the results travel through the Volume.
#   bash competition/mini_profile/kit_job.sh <name> <kit arguments...>
# runs `compare.py <kit arguments...> --root <local root>` and keeps results under /mnt/halo/kit-results/<name>.
set -euo pipefail

name="$1"
shift
root=/tmp/reference
# The data depends on the kit and on Halo's data code, so a change to either builds it again.
data_key="$(git rev-parse --short=8 HEAD:scripts/benchmarks/reference)-$(git rev-parse --short=8 HEAD:halo/data)"
data_archive="/mnt/halo/kit-data-$data_key.tar"
kept="/mnt/halo/kit-results/$name"

mkdir -p "$root" "$kept"
# Modal's mount leaves out the checkout's symlinks, which git would report as deleted and the kit as a modified head.
git ls-files --deleted -z | xargs -0 -r git checkout --
if [ -f "$data_archive" ]; then
    tar -xf "$data_archive" -C "$root"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
status=0
python scripts/benchmarks/reference/compare.py "$@" --root "$root" 2>&1 | tee "$kept/console.txt" || status=$?
if [ -d "$root/data" ]; then
    tar -cf "$data_archive.partial" -C "$root" data && mv "$data_archive.partial" "$data_archive"
fi
if [ -d "$root/results" ]; then
    # Launch folders hold logs and small records; traces and checkpoints are not written by the kit's rows.
    cp -r "$root/results" "$kept/"
fi
exit "$status"
