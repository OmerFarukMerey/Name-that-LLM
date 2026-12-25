"""Start private Kaggle GPU runs one after another, inside the free weekly quota.

    python kaggle/bicluster/gpu_queue.py "2026-12-26 00:00:20" [--after <kernel>,<kernel>] ntl-kimi-train:5400 ntl-stack-a:12500 ...

Waits (wall clock) for the UTC time, then pushes kaggle/bicluster/<kernel> in the given order. `:seconds` is the most a run is
expected to take: a run starts only if the quota left covers it together with the runs that are still going (the account has
pay-to-scale switched on, so the free limit must never be crossed). At most two GPU sessions run at once (Kaggle refuses a
third; the push is then repeated). --after: the commits of the day's submissions go first (they need the same two sessions); the
queue starts when each of them has a finished run, or after two hours. A kernel whose metadata is not private is never pushed. Ends when every run has ended.
"""
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
RESERVE = 900                       # seconds of quota that stay unused
PATIENCE = 7200                     # seconds to wait for a late quota refresh before a run is dropped
now = lambda: datetime.now(timezone.utc).strftime("%H:%M:%S")


def call(args, timeout=150):
    try:
        r = subprocess.run([sys.executable, *args], cwd=TOOLS, capture_output=True, text=True, timeout=timeout)
        return "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def status(kernel):
    for _ in range(5):
        m = re.search(r"KernelWorkerStatus\.(\w+)", call(["kgl.py", "kernels", "status", f"omerfarukmerey/{kernel}"]))
        if m:
            return m.group(1)
        time.sleep(20)
    return "UNKNOWN"


def quota_left():
    for _ in range(5):
        t = call(["kglrun.py", sys.executable, "gpu_quota.py"])
        m = re.search(r"gpu_quota \{'timeUsed': '([\d.]+?)(?:\.0)?s'.*?'totalTimeAllowed': '(\d+)s'", t)
        if m:
            return float(m.group(2)) - float(re.match(r"\d+(?:\.\d+)?", m.group(1)).group(0))
        time.sleep(20)
    return 0.0


def main():
    start = datetime.strptime(sys.argv[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    args = sys.argv[2:]
    first = args.pop(args.index("--after") + 1).split(",") if "--after" in args else []
    todo = [(k.split(":")[0], float(k.split(":")[1])) for k in args if k != "--after"]
    for k, _ in todo:
        meta = json.loads((HERE / k / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True and meta["id"] == f"omerfarukmerey/{k}", k
        assert (HERE / k / meta["code_file"]).is_file(), k
    print(now(), "waiting for", start, "| then", todo, flush=True)
    while datetime.now(timezone.utc) < start:
        time.sleep(20)
    limit = time.time() + 7200
    while first and time.time() < limit:
        first = [k for k in first if status(k) not in ("COMPLETE", "ERROR")]
        if first:
            time.sleep(60)
    print(now(), "submissions committed" if not first else f"not waiting any longer for {first}", flush=True)
    going, idle = {}, time.time()   # kernel -> (expected end, seconds); since when nothing has been started or ended
    while todo or going:
        for k in list(going):
            s = status(k)
            if s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
                print(now(), k, s, flush=True)
                del going[k]
                idle = time.time()
        if todo and len(going) < 2:
            k, need = todo[0]
            promised = sum(max(0.0, end - time.time()) for end, _ in going.values())
            left = quota_left()
            if left < need + promised + RESERVE:
                if not going and time.time() - idle > PATIENCE:
                    print(now(), f"not started: {k} may need {need:.0f} s, {left:.0f} s of quota left", flush=True)
                    todo.pop(0)
                    continue
            else:
                out = call(["kgl.py", "kernels", "push", "-p", f"../bicluster/{k}"], 300)
                if "successfully pushed" in out:
                    print(now(), "started", k, f"({left:.0f} s of quota left)", flush=True)
                    going[k] = (time.time() + need, need)
                    todo.pop(0)
                    idle = time.time()
                    time.sleep(30)
                    continue
                print(now(), "push", k, "->", out.splitlines()[-1][:200] if out else "no answer", flush=True)
                time.sleep(45)      # a push that timed out may have gone through
                if status(k) in ("RUNNING", "QUEUED"):
                    print(now(), k, "is running", flush=True)
                    going[k] = (time.time() + need, need)
                    todo.pop(0)
                    continue
        time.sleep(60)
    print(now(), "ALL ENDED, quota left", round(quota_left()), "s", flush=True)


if __name__ == "__main__":
    main()
