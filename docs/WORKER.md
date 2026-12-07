# The worker: let a Claude chat run roborcv on your computer

A Claude chat that runs in the cloud cannot reach BrettZone's video hosts. The worker bridges that: it
runs on your own computer, takes job files from a folder, runs them, and writes the results back to
the folder. The chat only ever writes job files and reads results. Video stays on your machine and is
streamed, never stored.

You don't need the worker if you run Claude Code locally on the same computer (see the README).
It is still handy there for long batches, because it runs them from a clean clone while you keep
editing another one.

## Start it

Use a clone that you don't edit by hand: with `--pull` the worker fast-forwards it to the latest
`main` between jobs. Set it up once with the setup script (see the README), then:

```
# Windows (PowerShell), from that clone
.\.venv\Scripts\roborcv worker --root $HOME\roborcv_work --pull

# macOS or Linux
.venv/bin/roborcv worker --root ~/roborcv_work --pull
```

- `--parallel N` sets how many fights run at once. The default comes from the core count (3 on 24
  cores), and the worker always leaves 4 cores free. Fights run at below-normal priority, so the
  computer stays usable while they take every idle core.
- Only one worker runs per folder: a second one exits.
- Leave the window open. Closing it stops the worker and the jobs it is running. Unfinished jobs go
  back to the inbox at the next start. Ctrl+C in that window stops it too.

To watch it, open a second PowerShell window in a clone and run
`powershell -ExecutionPolicy Bypass -File scripts\worker_watch.ps1`. It refreshes every 5 s: whether
the worker is alive, each running job's time against the usual time for that command (from
`worker.log`), the queue and the last finished jobs. It only reads files, so closing it is safe.

## The folder

| Path | What it holds |
|---|---|
| `inbox/` | Job files waiting to run, taken in name order |
| `inbox/running/` | Jobs claimed by the worker |
| `outbox/<job id>/` | `log.txt` (written live), `status.json`, and the job's results |
| `data/` | The worker's API cache and SQLite results |
| `worker_status.json` | Heartbeat: what is running, how many jobs wait, the git commit in use |
| `worker.log` | One line per job started and finished |

## Job files

One JSON file per job in `inbox/`:

```json
{"id": "larg-supernova-1", "cmd": "process", "args": ["nhrl_oct26_12lb", "W-11", "--fine", "--contact"]}
```

- **Allowed commands:** `process`, `clip`, `calibrate-auto`, `frames`, `rpm`, `export`, `validate`,
  `fights`, `summary`, `sheet`, `overlay`. Anything else is refused.
- **Arguments** may only use letters, digits and `. _ : -`; robot names take underscores for spaces.
- The worker adds the output folder itself (`--export`, `--out`), so results land in `outbox/<id>/`.
- `roborcv.worker.check_job(job)` says why a job would be refused, before you queue it.

**Safety:** the worker only runs these commands with checked arguments, never through a shell, and it
only pulls the clone it runs from. That is why it can be fed by a chat.

## Connect a Claude chat

In the Claude desktop app, open the chat, choose **Add folder** from the **+** menu, and pick the
worker's folder (for example `roborcv_work` in your home folder). The chat can then write job files
into `inbox/` and read `outbox/` and `worker_status.json`.

The chat sees new code only after it is pushed to GitHub, since the worker runs `main`. A job queued
right after a push runs on the new code once the worker has pulled, which it does when nothing else
is running.
