"""
timing_log.py — --timing-log FILE: one JSON line per analysed frame (how old
the frame was when its analysis started, when its result was ready, ms per
step) and, every 5 s per camera, how many frames the camera sent, how many
were analysed and how many shown; every second, the GPU's use (whole card,
other programs on it included) and this process's GPU memory.
tools/latency_report.py sums it up.

"t" is when the server decoded the frame: the camera's own encoding and the
network before it are not in these numbers.
"""

import json
import threading
import time

_lock = threading.Lock()
_file = None


def open_log(path):
    global _file
    if path:
        _file = open(path, "a", encoding="utf-8", buffering=1)
        write({"kind": "start", "wall": time.time()})
        threading.Thread(target=_sample_gpu, args=(_file,), daemon=True, name="gpu-sample").start()


def _sample_gpu(log, every=1.0):
    """{"kind": "gpu", "util": %, "mem_mib": card, "proc_mib": this process} each second (NVIDIA only)."""
    try:
        import os
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:            # no NVIDIA card or no pynvml: no GPU rows
        return
    pid = os.getpid()
    while _file is log:          # this log still open (a new one gets its own sampler)
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            mem = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
            proc = sum((p.usedGpuMemory or 0) for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)
                       if p.pid == pid) / 2**20
            write({"kind": "gpu", "wall": time.time(), "util": util,
                   "mem_mib": round(mem), "proc_mib": round(proc)})
        except Exception:
            pass
        time.sleep(every)


def enabled():
    return _file is not None


def write(row):
    if _file is None:
        return
    line = json.dumps(row, separators=(",", ":"))
    with _lock:
        _file.write(line + "\n")


class Rates:
    """Frames sent / analysed / shown by one camera, written every `every` s."""

    def __init__(self, camera, every=5.0):
        self.camera, self.every = camera, every
        self.n = {"sent": 0, "analysed": 0, "shown": 0}
        self.since = time.time()

    def add(self, what, k=1):
        if _file is None:
            return
        self.n[what] += k
        now = time.time()
        if now - self.since >= self.every:
            span = now - self.since
            write({"kind": "rate", "camera": self.camera, "wall": now, "span": round(span, 3),
                   **{f"{k}_fps": round(v / span, 2) for k, v in self.n.items()}})
            self.n = dict.fromkeys(self.n, 0)
            self.since = now
