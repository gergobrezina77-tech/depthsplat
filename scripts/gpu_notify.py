"""Send a WandB alert (email, if enabled in the W&B user settings) when a GPU job ends.

Called by `NOTIFY=1 scripts/gpu_job.sh` after the job: gpu_notify.py <session> <log> <exit_code>
"""
import sys
from pathlib import Path

import wandb

LOCK = "/tmp/depthsplat_gpu.lock"


def gpu_jobs_left() -> int:

    # Every job that waits for or holds the GPU lock has a live `flock <LOCK> ...` process.
    count = 0
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
        if len(argv) > 1 and Path(argv[0].decode(errors="replace")).name == "flock" and argv[1].decode(errors="replace") == LOCK:
            count += 1
    return count


def main() -> None:
    session, log, code = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    left = gpu_jobs_left()
    status = "done" if code == 0 else f"FAILED (exit={code})"
    queue = f"{left} GPU job(s) left: {min(left, 1)} running, {max(left - 1, 0)} waiting" if left else "GPU queue empty"
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
    run = wandb.init(
        entity="FelixGreg", project="depthsplat", name=f"alert-{session}", job_type="queue-alert",
        dir=log.parent, settings=wandb.Settings(silent=True),
    )
    run.alert(
        title=f"{session[:30]} {status}, {left} left",
        text=f"{queue}\nlog: {log.resolve()}\n\nlast log lines:\n{tail}",
        level="INFO" if code == 0 else "ERROR",
    )
    run.finish()


if __name__ == "__main__":
    main()
