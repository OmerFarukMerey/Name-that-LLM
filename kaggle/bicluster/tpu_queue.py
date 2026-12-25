"""Push private TPU runs one after another: only one TPU session per account may run or wait.

    python kaggle/bicluster/tpu_queue.py --after ntl-tpu-mistral ntl-tpu-mistral-qwen32:30500 ntl-tpu-phi4-q14:30500 [--dry]

Waits until the kernel named by --after has ended (or is gone), then pushes the next one if the free weekly TPU quota covers its
`:seconds`, waits for its end, and so on. A kernel whose metadata is not private is never pushed. --dry prints instead of pushing.
"""
import json
import re
import sys
import time

from gpu_queue import HERE, call, now

OVER = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED")
RESERVE = 600


def status(kernel):
    """The state of a kernel's latest run; GONE when Kaggle says three times in a row that there is no such kernel."""
    gone = 0
    for _ in range(8):
        t = call(["kgl.py", "kernels", "status", f"omerfarukmerey/{kernel}"])
        m = re.search(r"KernelWorkerStatus\.(\w+)", t)
        if m:
            return m.group(1)
        gone = gone + 1 if re.search(r"\b404\b|not found|Permission .* was denied", t, re.I) else 0
        if gone == 3:
            return "GONE"
        time.sleep(20)
    return "UNKNOWN"


def quota_left():
    for _ in range(5):
        m = re.search(r"tpu_quota \{'timeUsed': '([\d.]+?)s'.*?'totalTimeAllowed': '(\d+)s'", call(["kglrun.py", sys.executable, "gpu_quota.py"]))
        if m:
            return float(m.group(2)) - float(re.match(r"\d+(?:\.\d+)?", m.group(1)).group(0))
        time.sleep(20)
    return 0.0


def wait_for(kernel):
    last = None
    while True:
        s = status(kernel)
        if s != last:
            print(now(), kernel, s, flush=True)
            last = s
        if s in OVER or s == "GONE":
            return s
        time.sleep(240)


def main():
    args = sys.argv[1:]
    dry = "--dry" in args
    args = [a for a in args if a != "--dry"]
    after = args[args.index("--after") + 1] if "--after" in args else None
    todo = [(a.split(":")[0], float(a.split(":")[1])) for a in args if ":" in a]
    for k, _ in todo:
        meta = json.loads((HERE / k / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True and meta["enable_tpu"] and meta["id"] == f"omerfarukmerey/{k}", k
    print(now(), "TPU quota left", round(quota_left()), "s | after", after, "|", todo, flush=True)
    if after:
        wait_for(after)
    for k, need in todo:
        said = False
        while quota_left() < need + RESERVE:
            if not said:
                print(now(), f"{k} waits for quota ({quota_left():.0f} s left)", flush=True)
                said = True
            time.sleep(900)
        while True:
            if dry:
                print(now(), "would push", k, flush=True)
                break
            out = call(["kgl.py", "kernels", "push", "-p", f"../bicluster/{k}"], 300)
            print(now(), "push", k, "->", out.splitlines()[-1][:220] if out else "no answer", flush=True)
            time.sleep(60)
            if "successfully pushed" in out or status(k) in ("QUEUED", "RUNNING"):
                break
            time.sleep(540)
        if not dry:
            wait_for(k)
    print(now(), "ALL ENDED", flush=True)


if __name__ == "__main__":
    main()
