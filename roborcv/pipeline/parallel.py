"""Run jobs in separate processes."""
from __future__ import annotations

import os
from pathlib import Path

import cv2


# ---------------------------------------------------------------- parallel work (one process per camera)

def pool_size(n_jobs: int) -> int:
    """Processes to use: one per camera, leaving a core free. ROBORCV_WORKERS overrides (1 = serial)."""
    env = os.environ.get("ROBORCV_WORKERS")
    if env:
        return max(1, min(n_jobs, int(env)))
    return max(1, min(n_jobs, (os.cpu_count() or 2) - 1, 6))


def _child_init() -> None:
    cv2.setNumThreads(2)            # the camera processes already run side by side
    os.environ["ROBORCV_THREADS"] = "2"


def _call(fn, args: tuple):
    """fn(*args); a failure names the file, line and function where it happened (the fight log keeps
    only the message, and the camera runs in another process)."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        raise RuntimeError(f"{type(e).__name__}: {e} [{Path(tb.filename).name}:{tb.lineno} in {tb.name}]") from None


def run_parallel(fn, arglist: list[tuple]) -> list:
    """fn(*args) for every args tuple, in separate processes when that helps. Results come back in
    order; an exception in one job is returned in its place so one bad camera cannot sink the fight."""
    def safe(a):
        try:
            return _call(fn, a)
        except Exception as e:  # noqa: BLE001
            return e
    n = pool_size(len(arglist))
    if n <= 1:
        return [safe(a) for a in arglist]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_child_init) as ex:
        futs = [ex.submit(_call, fn, a) for a in arglist]
        out = []
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                out.append(e)
        return out
