"""Start private Kaggle GPU runs one after another, inside the free weekly quota.

    python kaggle/bicluster/gpu_queue.py "2026-12-26 00:00:20" <list file>

The list file has one run per line, in the order of their importance, and may be edited while this runs:

    <kernel> <seconds> [after <kernel>,<kernel>]
    pause                                                  (nothing is started below this line: room for a submission's commit)
    # a comment

Waits (wall clock) for the UTC time, then pushes kaggle/bicluster/<kernel>, always the first run of the list that may start: every
kernel after "after" is COMPLETE (a run whose predecessor failed is dropped) and the quota covers it. <seconds> is the most a run is
expected to take: a run starts only if the quota left covers it together with the runs that are still going (the account has
pay-to-scale switched on, so the free limit must never be crossed). At most two GPU sessions run at once (Kaggle refuses a
third; the push is then repeated). A kernel whose metadata is not private is never pushed. Ends when every run of the list has ended.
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
ENDED = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED")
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


def read_list(path):
    """[(kernel, seconds, predecessors)] above the first "pause", and whether there is one."""
    out, paused = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.split("#")[0].split()
        if not w:
            continue
        if w[0] == "pause":
            paused = True
            break
        assert len(w) == 2 or (len(w) == 4 and w[2] == "after"), line
        meta = json.loads((HERE / w[0] / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True and meta["id"] == f"omerfarukmerey/{w[0]}" and (HERE / w[0] / meta["code_file"]).is_file(), w[0]
        out.append((w[0], float(w[1]), w[3].split(",") if len(w) == 4 else []))
    return out, paused


def main():
    start, path = datetime.strptime(sys.argv[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc), sys.argv[2]
    todo, _ = read_list(path)
    print(now(), "waiting for", start, "| then", todo, flush=True)
    while datetime.now(timezone.utc) < start:
        time.sleep(20)
    going, ended, dropped, idle, told = {}, {}, set(), time.time(), None      # kernel -> expected end; kernel -> status
    while True:
        for k in list(going):
            s = status(k)
            if s in ENDED:
                print(now(), k, s, flush=True)
                del going[k]
                ended[k], idle = s, time.time()
        try:
            todo, paused = read_list(path)
            todo = [t for t in todo if t[0] not in going and t[0] not in ended and t[0] not in dropped]
        except Exception as e:  # noqa: BLE001
            print(now(), "the list cannot be read, nothing is started:", repr(e)[:200], flush=True)
            time.sleep(60)
            continue
        if not todo and not going and not paused:
            break
        if told != [t[0] for t in todo]:
            told = [t[0] for t in todo]
            print(now(), "to do:", told, "| pause" if paused else "", flush=True)
        left = quota_left() if todo and len(going) < 2 else 0.0
        for k, need, before in todo:
            if len(going) >= 2:
                break
            if any(b in going or b in [t[0] for t in todo] for b in before):
                continue                                                       # a run it needs is still to come (an older one may be COMPLETE)
            state = {b: "ERROR" if b in dropped else ended.get(b) or status(b) for b in before}
            if any(v in ENDED[1:] for v in state.values()):
                print(now(), "dropped", k, state, flush=True)
                dropped.add(k)
                break
            if any(v != "COMPLETE" for v in state.values()):
                continue
            promised = sum(max(0.0, end - time.time()) for end in going.values())
            if left < need + promised + RESERVE:
                if not going and time.time() - idle > PATIENCE:
                    print(now(), f"not started: {k} may need {need:.0f} s, {left:.0f} s of quota left", flush=True)
                    dropped.add(k)
                break                                                          # nothing less important takes the quota of this one
            out = call(["kgl.py", "kernels", "push", "-p", f"../bicluster/{k}"], 300)
            if "successfully pushed" not in out:
                print(now(), "push", k, "->", out.splitlines()[-1][:200] if out else "no answer", flush=True)
                time.sleep(45)                                                 # a push that timed out may have gone through
                if status(k) not in ("RUNNING", "QUEUED"):
                    break
            print(now(), "started", k, f"({left:.0f} s of quota left)", flush=True)
            going[k], idle = time.time() + need, time.time()
            time.sleep(30)
            break
        time.sleep(60)
    print(now(), "ALL ENDED", ended, "quota left", round(quota_left()), "s", flush=True)


if __name__ == "__main__":
    main()
