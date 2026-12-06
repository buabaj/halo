"""Read one CUDA memory snapshot into what was allocated at its peak: the history is replayed to the moment the
recorded allocations stood highest, and what is live then is grouped by the code that allocated it."""

import pickle
from collections import defaultdict
from pathlib import Path

# The first frame of an allocation's stack, innermost first, from one of these files names what allocated it.
_OWNING_FILES = ("transformers/models/", "/halo/", "/peft/", "/liger_kernel/", "torch/utils/checkpoint.py")
_CHECKPOINT_FILE = "torch/utils/checkpoint.py"
_GROUPS = 30


def _owner(frames: list[dict]) -> str:
    """What allocated a block: the autograd node whose backward made it, else the first frame in the model, Halo,
    PEFT or the checkpoint code, marked when the layer's checkpoint recompute was running."""
    recompute = any(_CHECKPOINT_FILE in frame["filename"] and frame["name"] == "backward" for frame in frames)
    for frame in frames:
        name = frame["name"]
        if "Backward" in name and "::apply" in name:
            return f"autograd node {name.split('::apply')[0].rsplit('::', 1)[-1]}"
        if any(owning in frame["filename"] for owning in _OWNING_FILES):
            location = f"{frame['filename'].rsplit('site-packages/', 1)[-1].rsplit('dist-packages/', 1)[-1]}"
            return f"{location}:{frame['line']} {name}" + (" (recompute)" if recompute else "")
    return "no model frame"


def summarize_snapshot(path: Path) -> dict:
    """The recorded allocations at their highest point, in GiB, as a total and by owner. Blocks allocated before
    the recording began (the weights, the optimizer state) are not in the history, so the total is what the
    recorded steps added on top of them."""
    with path.open("rb") as handle:
        history = pickle.load(handle)["device_traces"][0]
    live: dict[int, int] = {}
    total = peak = 0
    peak_at = -1
    for position, entry in enumerate(history):
        if entry["action"] == "alloc":
            live[entry["addr"]] = entry["size"]
            total += entry["size"]
            if total > peak:
                peak, peak_at = total, position
        elif entry["action"] == "free_completed" and entry["addr"] in live:
            total -= live.pop(entry["addr"])

    blocks: dict[int, dict] = {}
    for entry in history[: peak_at + 1]:
        if entry["action"] == "alloc":
            blocks[entry["addr"]] = entry
        elif entry["action"] == "free_completed":
            blocks.pop(entry["addr"], None)
    owners: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for entry in blocks.values():
        owner = owners[_owner(entry.get("frames", []))]
        owner[0] += entry["size"]
        owner[1] += 1
    ranked = sorted(owners.items(), key=lambda item: -item[1][0])[:_GROUPS]
    return {
        "snapshot": path.name,
        "history_entries": len(history),
        "peak_recorded_gib": round(peak / 2**30, 3),
        "blocks_at_peak": len(blocks),
        "allocating_at_peak": _owner(history[peak_at].get("frames", [])) if peak_at >= 0 else None,
        "by_owner": [
            {"owner": owner, "gib": round(size / 2**30, 3), "blocks": count} for owner, (size, count) in ranked
        ],
    }
