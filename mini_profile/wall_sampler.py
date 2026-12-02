"""A wall-time sampler that runs inside a training process: every few milliseconds it notes the Python line each thread
is on, C calls and waits included, and at exit writes how many samples each line and each short stack took. It needs no
ptrace, which Modal denies, and costs the process one cheap thread. Inert unless ``MINI_WALL_SAMPLER`` names the
output file; a ``.pth`` line in site-packages (``import mini_wall_sampler``) loads it into a kit launch, whose
``PYTHONPATH`` the kit sets itself."""

import atexit
import collections
import json
import os
import sys
import threading
import time

_OUTPUT_ENV = "MINI_WALL_SAMPLER"
# Sampling starts this long after the process first enters a frame named ``_TRAINING_FRAME``, past the warm-up steps.
_SETTLE_ENV = "MINI_WALL_SAMPLER_SETTLE_S"
_TRAINING_FRAME = "training_step"
_INTERVAL_S = 0.002
_STACK_DEPTH = 6
_TOP_ROWS = 60


def _frame_label(frame) -> str:
    code = frame.f_code
    path = code.co_filename
    return f"{'/'.join(path.split('/')[-3:])}:{frame.f_lineno} {code.co_name}"


def _stack(frame) -> list[str]:
    """Labels from the innermost frame outward."""
    labels = []
    while frame is not None:
        labels.append(_frame_label(frame))
        frame = frame.f_back
    return labels


class _Sampler(threading.Thread):
    def __init__(self, output: str, settle_s: float):
        super().__init__(name="mini-wall-sampler", daemon=True)
        self.output = output
        self.settle_s = settle_s
        self.process = os.getpid()
        self.training_seen_at: float | None = None
        self.samples = 0
        self.lines: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.stacks: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def run(self) -> None:
        main_id = threading.main_thread().ident
        while True:
            time.sleep(_INTERVAL_S)
            frames = sys._current_frames()
            stacks = {ident: _stack(frame) for ident, frame in frames.items() if ident != self.ident}
            del frames
            main = stacks.get(main_id, [])
            if self.training_seen_at is None:
                if any(label.endswith(f" {_TRAINING_FRAME}") for label in main):
                    self.training_seen_at = time.monotonic()
                continue
            if time.monotonic() - self.training_seen_at < self.settle_s:
                continue
            if not any(label.endswith(f" {_TRAINING_FRAME}") for label in main):
                continue
            self.samples += 1
            for ident, labels in stacks.items():
                thread = "main" if ident == main_id else "other"
                # A thread parked in a lock or a queue wait is idle, not work.
                if thread == "other" and any(mark in labels[0] for mark in ("threading.py", "queue", "selectors.py")):
                    continue
                self.lines[thread][labels[0]] += 1
                self.stacks[thread][" < ".join(labels[:_STACK_DEPTH])] += 1

    def write(self) -> None:
        if os.getpid() != self.process:  # a forked child holds a copy that sampled nothing
            return
        report = {
            "samples": self.samples,
            "interval_s": _INTERVAL_S,
            "lines": {thread: counts.most_common(_TOP_ROWS) for thread, counts in self.lines.items()},
            "stacks": {thread: counts.most_common(_TOP_ROWS) for thread, counts in self.stacks.items()},
        }
        with open(self.output, "w") as handle:
            json.dump(report, handle, indent=1)


def _start() -> None:
    output = os.environ.get(_OUTPUT_ENV)
    # Only the trainer: the kit's driver, a data build and a dataloader worker would each overwrite the file.
    if not output or not any(argument.endswith("sft.py") for argument in sys.argv):
        return
    sampler = _Sampler(output, float(os.environ.get(_SETTLE_ENV, "25")))
    sampler.start()
    atexit.register(sampler.write)


_start()
