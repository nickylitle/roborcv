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

ALLOWED = {"process", "clip", "calibrate-auto", "frames", "rpm", "export", "validate", "fights", "summary", "sheet"}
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


def run_job(job: dict, root: Path, repo: Path, pull: bool, timeout_s: int) -> dict:
    out = root / "outbox" / job["id"]
    out.mkdir(parents=True, exist_ok=True)
    status = dict(id=job["id"], cmd=job["cmd"], args=job.get("args", []), started=_now())
    log = []
    if pull and (repo / ".git").exists():
        r = subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], capture_output=True, text=True, timeout=120)
        log.append("$ git pull --ff-only\n" + r.stdout + r.stderr)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    status["git_head"] = head.stdout.strip()
    data = root / "data"
    cmd = [sys.executable, "-m", "roborcv.cli", "--data", str(data), job["cmd"], *job.get("args", [])]
    extra = {"process": ["--export", str(out)], "calibrate-auto": ["--export", str(out)], "frames": ["--out", str(out)], "rpm": ["--out", str(out)], "sheet": ["--out", str(out)],
             "clip": ["--out", str(out / "clips")], "export": ["--out", str(out)]}
    cmd += extra.get(job["cmd"], [])
    logf = out / "log.txt"
    with open(logf, "w", encoding="utf-8") as fh:            # written live, so progress is visible
        fh.write("\n".join(log) + "\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        try:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True,
                               timeout=timeout_s, cwd=str(repo))
            status["exit_code"] = r.returncode
        except subprocess.TimeoutExpired:
            status["exit_code"] = None
            status["error"] = f"timed out after {timeout_s} s"
    status["finished"] = _now()
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def main(root: str, pull: bool = False, poll_s: float = 5.0, timeout_s: int = 3 * 3600, once: bool = False) -> None:
    rootp = Path(root).expanduser()
    inbox, outbox, done = rootp / "inbox", rootp / "outbox", rootp / "inbox" / "done"
    for d in (inbox, outbox, done, rootp / "data"):
        d.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    me = Path(__file__).resolve()
    my_hash = _hash(me)
    print(f"roborcv worker watching {inbox} (repo {repo}, pull={pull})", flush=True)
    while True:
        for jf in sorted(inbox.glob("*.json")):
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
            else:
                print(f"running {job['id']}: {job['cmd']} {' '.join(job.get('args', []))}", flush=True)
                st = run_job(job, rootp, repo, pull, timeout_s)
                print(f"finished {job['id']} exit={st.get('exit_code')}", flush=True)
            shutil.move(str(jf), str(done / jf.name))
            if _changed(me, my_hash):
                print("worker code updated by git pull: restarting", flush=True)
                os.execv(sys.executable, [sys.executable, "-m", "roborcv.cli", "worker", "--root", str(rootp)]
                         + (["--pull"] if pull else []))
        if once:
            return
        time.sleep(poll_s)
