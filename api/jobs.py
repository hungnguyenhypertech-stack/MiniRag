"""
Background jobs (eval runs started from the Studio).

A job runs eval_cli.py as a separate process, so the numbers are exactly the ones eval_cli prints in
the terminal, and a long agentic run does not block the API. eval_cli saves its result in eval_runs/
and in var/minirag.db by itself; the job only keeps the log and finds the saved file at the end.
Jobs live in memory: restarting the API forgets running jobs (their results are still saved).
"""

import hashlib
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def eval_id_for(file_name: str) -> str:
    """The id runstore.record_eval_file gives a file (same rule, so the Studio can link to it)."""
    return "file-" + hashlib.sha1(file_name.encode()).hexdigest()[:12]


def _new_job(kind: str, label: str, args: list[str]) -> dict:
    job = {"job_id": uuid.uuid4().hex[:12], "kind": kind, "label": label, "args": args, "status": "running",
           "started": time.time(), "finished": None, "lines": deque(maxlen=400), "eval_run_id": None,
           "returncode": None, "progress": None, "stop": False}
    with _lock:
        _jobs[job["job_id"]] = job
    return job


def running() -> dict | None:
    """The job that is still running, if any (one eval at a time: they compete for the same models)."""
    return next((public(j) for j in _jobs.values() if j["status"] == "running"), None)


def start(kind: str, args: list[str], label: str) -> dict:
    job = _new_job(kind, label, args)
    threading.Thread(target=_run, args=(job,), daemon=True, name=f"job-{job['job_id']}").start()
    return public(job)


def _run(job: dict) -> None:
    cmd = [sys.executable, "-u", str(PROJECT_DIR / "eval" / "eval_cli.py"), *job["args"]]
    process = subprocess.Popen(cmd, cwd=PROJECT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               bufsize=1)
    job["pid"] = process.pid
    for line in process.stdout:
        line = line.rstrip()
        if not line or "Loading weights" in line:
            continue
        job["lines"].append(line)
        progress = re.match(r"\s*\[(\d+)/(\d+)\]", line)
        if progress:
            job["progress"] = [int(progress.group(1)), int(progress.group(2))]
        saved = re.search(r"Saved: (?:eval_runs/)?(\S+\.json)", line)
        if saved:
            job["eval_run_id"] = eval_id_for(Path(saved.group(1)).name)
    job["returncode"] = process.wait()
    job["finished"] = time.time()
    # eval_cli exits with 1 when recall@5 dropped against --compare: the run itself still worked.
    job["status"] = "done" if job["eval_run_id"] else "failed"


def public(job: dict) -> dict:
    out = {k: v for k, v in job.items() if k != "lines"}
    out["log"] = list(job["lines"])[-60:]
    out["elapsed_s"] = round((job["finished"] or time.time()) - job["started"], 1)
    return out


def request_stop(job_id: str) -> dict | None:
    """Ask a thread job to stop after its current step (the job decides when it can, see start_thread)."""
    job = _jobs.get(job_id)
    if job and job["status"] == "running":
        job["stop"] = True
    return public(job) if job else None


def get(job_id: str) -> dict | None:
    job = _jobs.get(job_id)
    return public(job) if job else None


def all_jobs() -> list[dict]:
    return [public(j) for j in sorted(_jobs.values(), key=lambda j: -j["started"])]


def start_thread(kind: str, label: str, target) -> dict:
    """A job that runs inside the API process (it shares the loaded models and the Qdrant client,
    which matters in Qdrant local mode where only one process may open qdrant_local/).
    target(progress) gets a function that appends a log line and returns the eval_run_id.
    progress.stop_requested() is True after request_stop(): a long job checks it between steps."""
    job = _new_job(kind, label, [])
    job_id = job["job_id"]

    def progress(line: str) -> None:
        job["lines"].append(line)
        step = re.match(r"\s*\[(\d+)/(\d+)\]", line)
        if step:
            job["progress"] = [int(step.group(1)), int(step.group(2))]

    progress.stop_requested = lambda: job["stop"]

    def run():
        try:
            job["eval_run_id"] = target(progress)
            job["status"] = "done"
        except Exception as error:  # shown in the Studio, the API keeps running
            job["lines"].append(f"{type(error).__name__}: {error}")
            job["status"] = "failed"
        job["finished"] = time.time()

    threading.Thread(target=run, daemon=True, name=f"job-{job_id}").start()
    return public(job)
