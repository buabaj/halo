"""One reference-kit launch of this tree at one point of a row, with Halo overrides added to the row's own config: the
kit's ``measure`` with a setting its config does not carry, such as ``--gradient_checkpointing_plan=auto``. No kit file
is edited.

    python competition/mini_profile/plan_measure.py <row> <seq>x<batch> --root <root> --out <dir> [--override=<--key=value> ...]

prints one ``PLAN_MEASURE`` line: the rate, the peaks, every step's loss and seconds, and the plan's log line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# In place of this folder, whose ``tests`` package would hide the repository's.
sys.path[0] = str(REPO_ROOT)

from scripts.benchmarks.reference import compare  # noqa: E402

PLAN_LOG_MARK = "Checkpointing plan at step"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("row")
    parser.add_argument("point")
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    row_overrides = compare.launch_overrides
    compare.launch_overrides = lambda row, template: [*row_overrides(row, template), *args.override]
    compare.main(["measure", args.row, "--point", args.point, "--root", args.root, "--out", args.out])
    out = Path(args.out)
    recording = json.loads((out / "recording.json").read_text())
    log = (out / "launch.log").read_text(errors="replace")
    record = out / "output" / "_halo_run_plan.json"
    result = {
        "point": args.point,
        "overrides": args.override,
        "tokens_per_second_per_gpu": recording["tokens_per_second_per_gpu"],
        "peak_mem_allocated_gib": recording["peak_mem_allocated_gib"],
        "peak_mem_reserved_gib": recording["peak_mem_reserved_gib"],
        "losses": recording["losses"],
        "step_times_s": recording["step_times_s"],
        "plan": [line[line.index(PLAN_LOG_MARK) :] for line in log.splitlines() if PLAN_LOG_MARK in line],
        "unchecked_calls": json.loads(record.read_text())["unchecked_calls"] if record.is_file() else None,
    }
    sys.stdout.write("PLAN_MEASURE " + json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
