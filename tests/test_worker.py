"""Tests of roborcv/worker.py."""
import pytest


def test_worker_runs_jobs_side_by_side(tmp_path, monkeypatch):
    """The laptop worker runs several jobs at once, refuses bad ones, and files every job as done."""
    import json
    import threading
    import time as _t
    from roborcv import worker
    live, peak, lock = [0], [0], threading.Lock()

    def fake(job, root, repo, pull_log, timeout_s, workers=None):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        _t.sleep(0.4)
        with lock:
            live[0] -= 1
        return dict(id=job["id"], exit_code=0)

    monkeypatch.setattr(worker, "run_job", fake)
    (tmp_path / "inbox").mkdir()
    for i in range(3):
        (tmp_path / "inbox" / f"j{i}.json").write_text(json.dumps({"id": f"j{i}", "cmd": "process", "args": ["a", "b"]}))
    (tmp_path / "inbox" / "bad.json").write_text(json.dumps({"id": "bad", "cmd": "rm", "args": []}))
    worker.main(str(tmp_path), poll_s=0.05, once=True, parallel=2)
    assert peak[0] == 2
    assert sorted(f.name for f in (tmp_path / "inbox" / "done").glob("*.json")) == ["bad.json", "j0.json", "j1.json", "j2.json"]
    assert (tmp_path / "outbox" / "rejected_bad.json").exists()


def test_worker_never_runs_a_job_twice(tmp_path, monkeypatch):
    """A second worker started while one is alive does not start; a job a stopped worker had taken is run
    again; a live worker leaves a heartbeat that says it is alive and when it stopped."""
    import json
    import os
    import time as _t
    from roborcv import worker
    ran = []
    monkeypatch.setattr(worker, "run_job", lambda job, *a, **k: ran.append(job["id"]) or dict(id=job["id"], exit_code=0))
    (tmp_path / "inbox" / "running").mkdir(parents=True)
    job = json.dumps({"id": "j0", "cmd": "process", "args": ["a", "b"]})
    (tmp_path / "inbox" / "j0.json").write_text(job)
    (tmp_path / "worker_status.json").write_text(json.dumps({"pid": os.getpid() + 1, "unix": _t.time()}))
    worker.main(str(tmp_path), poll_s=0.05, once=True)
    assert ran == [] and (tmp_path / "inbox" / "j0.json").exists()          # the other worker is alive
    (tmp_path / "worker_status.json").write_text(json.dumps({"pid": os.getpid() + 1, "unix": _t.time() - 60}))
    (tmp_path / "inbox" / "j0.json").replace(tmp_path / "inbox" / "running" / "j0.json")   # taken, never finished
    worker.main(str(tmp_path), poll_s=0.05, once=True)
    assert ran == ["j0"] and (tmp_path / "inbox" / "done" / "j0.json").exists()
    beat = json.loads((tmp_path / "worker_status.json").read_text())
    assert beat["pid"] == os.getpid() and beat["stopped"]


def test_worker_heartbeat_survives_a_locked_status_file(tmp_path, monkeypatch):
    """Windows refuses to replace a file another program has open: the heartbeat retries, then skips."""
    import json
    from pathlib import Path
    from roborcv import worker
    calls = []
    real = Path.replace

    def locked(self, target, fail=[3]):
        calls.append(1)
        if fail[0]:
            fail[0] -= 1
            raise PermissionError("in use")
        return real(self, target)
    monkeypatch.setattr(Path, "replace", locked)
    worker._beat(tmp_path, waiting=1)                       # locked 3 times, then written
    assert len(calls) == 4 and json.loads((tmp_path / "worker_status.json").read_text())["waiting"] == 1
    monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("in use")))
    worker._beat(tmp_path, waiting=2)                       # locked throughout: skipped, no error
    assert json.loads((tmp_path / "worker_status.json").read_text())["waiting"] == 1


@pytest.mark.skipif(__import__("os").name == "nt", reason="process groups are POSIX here")
def test_worker_timeout_stops_the_whole_job(tmp_path):
    """A timed-out job's camera processes must not run on, orphaned."""
    import os
    import subprocess
    import sys
    import time
    from roborcv import worker
    pid_file = tmp_path / "child.pid"
    code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.05)
    child = int(pid_file.read_text())
    worker._kill_tree(proc)
    assert proc.poll() is not None
    for _ in range(60):
        try:
            os.kill(child, 0)
            if open(f"/proc/{child}/status").read().find("State:\tZ") >= 0:
                break                      # killed, waiting to be reaped
        except (ProcessLookupError, FileNotFoundError):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the job's own child process is still running")


def test_worker_runs_fights_at_low_priority(tmp_path, monkeypatch):
    """A job runs below normal priority, so the computer's owner keeps a responsive machine, and prints
    UTF-8, so a robot name with an unusual letter does not stop it."""
    import os
    import subprocess
    from roborcv import worker
    seen = {}

    class FakeProc:
        def __init__(self, cmd, **kw):
            seen.update(kw, cmd=cmd)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(worker, "_git", lambda *a: subprocess.CompletedProcess(a, 0, "abc", ""))
    monkeypatch.setattr(worker.subprocess, "Popen", FakeProc)
    worker.run_job({"id": "j0", "cmd": "process", "args": ["a", "b"]}, tmp_path, tmp_path, "", 10)
    assert seen["env"]["PYTHONIOENCODING"] == "utf-8"
    if os.name == "nt":
        assert seen["creationflags"] & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    elif worker.shutil.which("nice"):
        assert seen["cmd"][:3] == ["nice", "-n", "10"]
