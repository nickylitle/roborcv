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
           "overlay", "owners"}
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
    """Run one checked job as `python -m roborcv.cli` and return its status (exit code, times, code
    version). Output and log.txt go to outbox/<id>; a job over timeout_s is killed."""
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
        # UTF-8 output: robot names hold letters that Windows' own encoding cannot print
        env = dict(os.environ, PYTHONIOENCODING="utf-8", **({"ROBORCV_WORKERS": str(workers)} if workers else {}))
        win = os.name == "nt"
        # Below-normal priority (inherited by the camera processes): the fights use every idle core, and
        # whatever the computer's owner is doing gets a core as soon as it asks.
        if not win and shutil.which("nice"):
            cmd = ["nice", "-n", "10", *cmd]
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True, cwd=str(repo), env=env,
                                creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                                if win else 0, start_new_session=not win)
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


def _no_quickedit() -> None:
    """Windows: a click in a console window starts a text selection ("Select" in its title), and while it
    is up every program printing to that window is paused. The worker prints at every job, so one click
    would freeze it. QuickEdit is switched off for this console."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)                                   # standard input
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)  # QuickEdit off, extended flags on
    except Exception:  # noqa: BLE001
        pass


def _beat(root: Path, **kw) -> None:
    """worker_status.json: who is running, what, and when it last looked (read from afar to tell a live
    worker from a stopped one)."""
    tmp = root / "worker_status.json.tmp"
    tmp.write_text(json.dumps(dict(pid=os.getpid(), time=_now(), unix=time.time(), **kw), indent=2), encoding="utf-8")
    # Windows refuses the replace while another program has the status file open (someone reading it):
    # try a few times, then skip this beat; the next one is 5 s away.
    for _ in range(5):
        try:
            tmp.replace(root / "worker_status.json")
            return
        except PermissionError:
            time.sleep(0.1)


def default_parallel() -> int:
    """Fights to run at once: a fight runs up to 6 camera processes, and 4 cores stay free for the
    computer's owner. One fight cannot use more than about 6 cores (one process per camera, and the hit
    and audio stages run on one), so more fights at once beat more cores per fight."""
    return max(1, ((os.cpu_count() or 2) - 4) // 6)


def main(root: str, pull: bool = False, poll_s: float = 5.0, timeout_s: int = 3 * 3600, once: bool = False,
         parallel: int | None = None) -> None:
    """Run jobs from root/inbox until stopped (once: until the inbox is empty). pull: update the code
    between jobs. parallel: fights at a time (None: from the CPU count)."""
    import traceback
    from concurrent.futures import ThreadPoolExecutor
    rootp = Path(root).expanduser()
    inbox, outbox, done = rootp / "inbox", rootp / "outbox", rootp / "inbox" / "done"
    claimed = inbox / "running"              # a job file moves here when a worker takes it: no other can
    for d in (inbox, outbox, done, claimed, rootp / "data"):
        d.mkdir(parents=True, exist_ok=True)
    try:
        other = json.loads((rootp / "worker_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        other = {}
    if other.get("pid") not in (None, os.getpid()) and not other.get("stopped") and time.time() - other.get("unix", 0) < 30:
        print(f"another worker (pid {other['pid']}) is running on {rootp}: not starting a second", flush=True)
        return
    for jf in claimed.glob("*.json"):        # taken by a worker that stopped mid-job: run it again
        jf.replace(inbox / jf.name)
    _no_quickedit()

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(rootp / "worker.log", "a", encoding="utf-8") as fh:
            fh.write(f"{_now()} {msg}\n")

    repo = Path(__file__).resolve().parents[1]
    me = Path(__file__).resolve()
    my_hash = _hash(me)
    parallel = parallel or default_parallel()
    per_job = max(1, min(6, ((os.cpu_count() or 2) - 4) // parallel))
    head = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip() if (repo / ".git").exists() else ""
    log(f"roborcv worker watching {inbox} (repo {repo} at {head or '?'}, pull={pull}; up to {parallel} jobs at "
        f"once, {per_job} processes each)")
    pool = ThreadPoolExecutor(parallel)
    running: dict[str, object] = {}
    fetched, behind = 0.0, False
    while True:
        try:
            for name, fut in list(running.items()):
                if fut.done():
                    try:
                        st = fut.result()
                        log(f"finished {st['id']} exit={st.get('exit_code')}")
                    except Exception as e:  # noqa: BLE001
                        log(f"job {name} failed in the worker: {e}")
                    if (claimed / name).exists():
                        shutil.move(str(claimed / name), str(done / name))
                    del running[name]
            waiting = sorted(inbox.glob("*.json"))
            _beat(rootp, running=sorted(running), waiting=len(waiting), git_head=head)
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
                    head = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
                if _changed(me, my_hash):
                    log("worker code updated by git pull: restarting")
                    _beat(rootp, stopped=True)
                    os.execv(sys.executable, [sys.executable, "-m", "roborcv.cli", "worker", "--root", str(rootp)]
                             + (["--pull"] if pull else [])
                             + (["--parallel", str(parallel)] if parallel != default_parallel() else []))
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
                        log(f"rejected {jf.name}: {why}")
                        shutil.move(str(jf), str(done / jf.name))
                        continue
                    try:
                        jf.replace(claimed / jf.name)      # the claim: another worker can no longer see it
                    except OSError:
                        continue
                    log(f"running {job['id']}: {job['cmd']} {' '.join(job.get('args', []))}")
                    running[jf.name] = pool.submit(run_job, job, rootp, repo, pull_log, timeout_s, per_job)
            if once and not running and not any(inbox.glob("*.json")):
                pool.shutdown()
                _beat(rootp, stopped=True)
                return
        except Exception:  # noqa: BLE001     # a surprise is logged, and the worker carries on
            log("worker error:\n" + traceback.format_exc())
        time.sleep(poll_s)
