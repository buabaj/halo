"""Read a py-spy flame graph (SVG) back into sample counts per frame, with the samples a frame holds itself."""

import re
from collections import defaultdict

_BOX = re.compile(
    r"<title>(?P<name>.*?) \((?P<samples>[\d,]+) samples, [\d.]+%\)</title>\s*"
    r'<rect x="(?P<x>[\d.]+)%?" y="(?P<y>[\d.]+)" width="(?P<width>[\d.]+)%?"',
    re.DOTALL,
)
_FRAMES = 30


def summarize_flamegraph(svg: str) -> dict:
    """Total samples, and the frames holding the most samples themselves: a box's samples less those of the boxes
    stacked on it. The root is the widest box, and a box's children sit in the next row away from the root."""
    boxes = [
        (
            match["name"],
            int(match["samples"].replace(",", "")),
            float(match["x"]),
            float(match["y"]),
            float(match["width"]),
        )
        for match in _BOX.finditer(svg)
    ]
    if not boxes:
        return {"samples": 0, "frames": []}
    rows: dict[float, list] = defaultdict(list)
    for box in boxes:
        rows[box[3]].append(box)
    heights = sorted(rows)
    root = max(boxes, key=lambda box: box[4])
    if heights.index(root[3]) > 0:
        heights.reverse()

    own: dict[str, int] = defaultdict(int)
    for depth, height in enumerate(heights):
        children = rows[heights[depth + 1]] if depth + 1 < len(heights) else []
        for name, samples, x, _, width in rows[height]:
            covered = sum(child[1] for child in children if x - 1e-6 <= child[2] < x + width - 1e-6)
            own[name] += samples - covered
    ranked = sorted(own.items(), key=lambda item: -item[1])[:_FRAMES]
    return {
        "samples": root[1],
        "frames": [
            {"frame": name, "own_samples": count, "share": round(count / root[1], 4)} for name, count in ranked
        ],
    }
