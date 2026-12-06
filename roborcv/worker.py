"""Job runner for your own computer: compute happens where the footage is, only results travel.

    roborcv worker --root %USERPROFILE%\\roborcv_work --pull

Drop job files into <root>/inbox (one JSON each):
    {"id": "larg-supernova-1", "cmd": "process", "args": ["nhrl_oct26_12lb", "W-11", "--fine"]}

For each job the worker optionally fast-forwards the repo (git pull --ff-only), runs the command in a
fresh Python process (so freshly pulled code is used), then writes <root>/outbox/<id>/ with log.txt,
status.json and the exported results. Video is streamed and never stored, so nothing builds up.

Only the commands in ALLOWED can run, and every argument must match SAFE_ARG; nothing is ever
passed to a shell.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ALLOWED = {"process", "clip", "calibrate-auto", "frames", "rpm", "export", "validate", "fights", "summary", "sheet",
           "overlay"}
SAFE_ARG = re.compile(r"^[A-Za-z0-9_.:\-]+$")
MAX_ARGS = 40


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _hash(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _changed(p: Path, h: str) -> bool:
    try:
        return _hash(p) != h
    except OSError:
        return False


def check_job(job: dict) -> str | None:
    """Reason the job is refused, or None if it may run."""
    if not isinstance(job, dict):
        return "job must be a JSON object"
    jid = str(job.get("id", ""))
    if not SAFE_ARG.match(jid):
        return "id must be letters, digits, dot, dash, underscore or colon"
    if job.get("cmd") not in ALLOWED:
        return f"command {job.get('cmd')!r} not allowed (allowed: {sorted(ALLOWED)})"
    args = job.get("args", [])
    if not isinstance(args, list) or len(args) > MAX_ARGS:
        return "args must be a list of at most 40 strings"
    for a in args:
        if not isinstance(a, str) or not SAFE_ARG.match(a):
            return f"argument {a!r} has characters outside [A-Za-z0-9_.:-]"
    return None


def _git(repo: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout)


def run_job(job: dict, root: Path, repo: Path, pull_log: str, timeout_s: int, workers: int | None = None) -> dict:
    out = root / "outbox" / job["id"]
    out.mkdir(parents=True, exist_ok=True)
    status = dict(id=job["id"], cmd=job["cmd"], args=job.get("args", []), started=_now())
    log = [pull_log] if pull_log else []
    head = _git(repo, "rev-parse", "--short", "HEAD")
    status["git_head"] = head.stdout.strip()
    data = root / "data"
    cmd = [sys.executable, "-m", "roborcv.cli", "--data", str(data), job["cmd"], *job.get("args", [])]
    extra = {"process": ["--export", str(out)], "calibrate-auto": ["--export", str(out)], "frames": ["--out", str(out)], "rpm": ["--out", str(out)], "sheet": ["--out", str(out)], "overlay": ["--out", str(out)],
             "clip": ["--out", str(out / "clips")], "export": ["--out", str(out)]}
    cmd += extra.get(job["cmd"], [])
    logf = out / "log.txt"
    with open(logf, "w", encoding="utf-8") as fh:            # written live, so progress is visible
        fh.write("\n".join(log) + "\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        env = dict(os.environ, **({"ROBORCV_WORKERS": str(workers)} if workers else {}))
        win = os.name == "nt"
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True, cwd=str(repo), env=env,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if win else 0,
                                start_new_session=not win)
        try:
            status["exit_code"] = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            status["exit_code"] = None
            status["error"] = f"timed out after {timeout_s} s"
    status["finished"] = _now()
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a timed-out job and every process it started (its camera processes would otherwise run on,
    orphaned, after the job itself is killed)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=60)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.kill()
        proc.wait(timeout=30)
    except Exception:  # noqa: BLE001
        pass


def default_parallel() -> int:
    """Fights to run at once: a fight runs up to 6 camera processes, and 4 cores stay free for the
    computer's owner."""
    return max(1, ((os.cpu_count() or 2) - 4) // 7)


def main(root: str, pull: bool = False, poll_s: float = 5.0, timeout_s: int = 3 * 3600, once: bool = False,
         parallel: int | None = None) -> None:
    from concurrent.futures import ThreadPoolExecutor
    rootp = Path(root).expanduser()
    inbox, outbox, done = rootp / "inbox", rootp / "outbox", rootp / "inbox" / "done"
    for d in (inbox, outbox, done, rootp / "data"):
        d.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    me = Path(__file__).resolve()
    my_hash = _hash(me)
    parallel = parallel or default_parallel()
    per_job = max(1, min(6, ((os.cpu_count() or 2) - 4) // parallel))
    print(f"roborcv worker watching {inbox} (repo {repo}, pull={pull}; up to {parallel} jobs at once, "
          f"{per_job} processes each)", flush=True)
    pool = ThreadPoolExecutor(parallel)
    running: dict[str, object] = {}
    fetched, behind = 0.0, False
    while True:
        for name, fut in list(running.items()):
            if fut.done():
                try:
                    st = fut.result()
                    print(f"finished {st['id']} exit={st.get('exit_code')}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"job {name} failed in the worker: {e}", flush=True)
                if (inbox / name).exists():
                    shutil.move(str(inbox / name), str(done / name))
                del running[name]
        waiting = [jf for jf in sorted(inbox.glob("*.json")) if jf.name not in running]
        # new code is pulled only between jobs: a pull under a running fight would mix old and new code
        # (its camera processes import the package afresh). While jobs run, the worker only fetches to
        # see whether new code is waiting, and if so starts nothing new until they finish.
        if pull and running and waiting and not behind and time.time() - fetched > 60:
            fetched = time.time()
            if _git(repo, "fetch", "-q").returncode == 0:
                behind = _git(repo, "rev-list", "--count", "HEAD..@{u}").stdout.strip() not in ("", "0")
        pull_log = ""
        if not running and waiting:
            if pull and (repo / ".git").exists():
                r = _git(repo, "pull", "--ff-only")
                pull_log = "$ git pull --ff-only\n" + r.stdout + r.stderr
                behind = False
            if _changed(me, my_hash):
                print("worker code updated by git pull: restarting", flush=True)
                os.execv(sys.executable, [sys.executable, "-m", "roborcv.cli", "worker", "--root", str(rootp)]
                         + (["--pull"] if pull else []) + (["--parallel", str(parallel)] if parallel != default_parallel() else []))
        if not behind:
            for jf in waiting[:parallel - len(running)]:
                try:
                    job = json.loads(jf.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    job, why = {}, f"unreadable job file: {e}"
                else:
                    why = check_job(job)
                if why:
                    bad = outbox / f"rejected_{jf.stem}.json"
                    bad.write_text(json.dumps(dict(file=jf.name, reason=why, at=_now()), indent=2), encoding="utf-8")
                    print(f"rejected {jf.name}: {why}", flush=True)
                    shutil.move(str(jf), str(done / jf.name))
                    continue
                print(f"running {job['id']}: {job['cmd']} {' '.join(job.get('args', []))}", flush=True)
                running[jf.name] = pool.submit(run_job, job, rootp, repo, pull_log, timeout_s, per_job)
        if once and not running and not any(inbox.glob("*.json")):
            pool.shutdown()
            return
        time.sleep(poll_s)
