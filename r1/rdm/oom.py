"""Retry a GPU step after a transient CUDA out-of-memory error.

On the shared WSL2 GPUs of the experiment server, allocations occasionally fail although most of the memory is free
(the error message then reports tens of GiB free and nonsensical per-process numbers). Such a step is retried after
releasing the cache and waiting; a genuine out-of-memory condition still fails after the last attempt.
"""
from __future__ import annotations

import os
import time

import torch


TRIES = int(os.environ.get("RDM_OOM_TRIES", "21"))
WAIT = float(os.environ.get("RDM_OOM_WAIT", "30"))


def retry_oom(fn, *args, tries: int = None, wait: float = None, **kw):
    """Run fn; on CUDA out-of-memory, free the cache, wait and retry (default: 20 retries, 30 s apart, i.e. up to 10
    minutes, long enough for memory pressure from a neighbouring job's start-up to pass)."""
    tries = TRIES if tries is None else tries
    wait = WAIT if wait is None else wait
    for t in range(tries):
        try:
            return fn(*args, **kw)
        except torch.OutOfMemoryError:
            if t == tries - 1:
                raise
            torch.cuda.empty_cache()
            print(f"[oom] transient CUDA out-of-memory, retry {t + 1}/{tries - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)
