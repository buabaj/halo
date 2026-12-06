#!/usr/bin/env bash
# One shard of the CPU tier on the checkout and then on a base commit, in the same container, so the two lists of
# failures differ only by the change. Every `shards`-th test file of the checkout belongs to shard `shard`.
#   bash competition/mini_profile/cpu_suite.sh <name> <base commit> <shard> <shards> ["head base"|head|base] [file list]
# keeps each side's junit record and console under /mnt/halo/cpu-suite/<name>. Naming one side runs it alone with the
# whole time limit, for a shard whose two sides do not fit one container's. A file list, one test file a line, replaces
# the checkout's test files.
set -uo pipefail

name="$1"
base="$2"
shard="$3"
shards="$4"
sides="${5:-head base}"
file_list="${6:-}"
kept="/mnt/halo/cpu-suite/$name"
base_tree=/tmp/base
# A side that outlives this is cut off; its console holds every test that finished.
side_minutes=75
if [ "$sides" != "head base" ]; then
    side_minutes=165
fi

mkdir -p "$kept"
# Modal's sandbox starts the ephemeral ports at 16000, which leaves the tests' port pool, from 20000 up, empty.
sysctl -q -w net.ipv4.ip_local_port_range="32768 60999" || exit 2
# Modal's mount leaves out the checkout's symlinks, which git would report as deleted.
git ls-files --deleted -z | xargs -0 -r git checkout --
git worktree add --detach "$base_tree" "$base" > /dev/null 2>&1 || exit 2
if [ -n "$file_list" ]; then
    sort "$file_list" > /tmp/all-files
else
    git ls-files 'tests/cpu/**/test_*.py' 'tests/cpu/test_*.py' | sort > /tmp/all-files
fi
awk -v n="$shards" -v k="$shard" 'NR % n == k' /tmp/all-files > /tmp/shard-files

run_side() {
    local tree="$1" side="$2" files=()
    cd "$tree" || exit 2
    while read -r file; do
        # The base has no copy of a test file the change added.
        [ -f "$file" ] && files+=("$file")
    done < /tmp/shard-files
    PYTHONPATH="$tree" timeout "${side_minutes}m" python -m pytest -m cpu "${files[@]}" -v -p no:cacheprovider \
        --junitxml="$kept/$side-$shard.xml" > "$kept/$side-$shard.txt" 2>&1
    echo "$side shard $shard: exit $?, ${#files[@]} files, $(tail -1 "$kept/$side-$shard.txt")"
}

for side in $sides; do
    if [ "$side" = head ]; then
        run_side /checkout head
    else
        run_side "$base_tree" base
    fi
done
