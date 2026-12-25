"""Follow one TPU session and put the next one into the queue (one TPU session per account, queued ones included).

    python kaggle/bicluster/tpu_next.py <running or queued launcher> <next launcher> <folder with the next code bundle> "<note>"

1. waits until the current launcher runs, then 20 minutes more: it has fetched its code from ntl-tpu-code by then;
2. uploads the next bundle to that private dataset and checks the served archive;
3. waits until the current launcher has ended and pushes the next one, if the free TPU quota covers another session.
Both launchers are private; nothing else is changed. Ends after the push, or with a reason.
"""
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import build_tpu_launch as L
from gpu_queue import call, status

HERE = Path(__file__).resolve().parent
NEED, RESERVE = 31000, 600                                  # seconds of a full session, seconds that stay unused
say = lambda *a: print(datetime.now(timezone.utc).strftime("%m-%d %H:%M:%S"), *a, flush=True)


def tpu_left():
    for _ in range(5):
        m = re.search(r"tpu_quota \{'timeUsed': '([\d.]+?)(?:\.0)?s'.*?'totalTimeAllowed': '(\d+)s'", call(["kglrun.py", sys.executable, "gpu_quota.py"]))
        if m:
            return float(m.group(2)) - float(re.match(r"\d+(?:\.\d+)?", m.group(1)).group(0))
        time.sleep(20)
    return 0.0


def main():
    now, then, folder, note = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(), sys.argv[4]
    meta = json.loads((HERE / then / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["is_private"] is True and meta["id"] == f"omerfarukmerey/{then}" and meta["enable_tpu"], then
    stamp = json.loads((folder / "stamp.json").read_text(encoding="utf-8"))
    say("following", now, "| then", then, "with the bundle of", stamp["built"], [j[0] for j in stamp["jobs"]])
    while (s := status(now)) in ("QUEUED", "UNKNOWN"):
        time.sleep(240)
    say(now, s)
    if s == "RUNNING":
        time.sleep(1200)
    L.CODE = folder
    for _ in range(6):
        if L.upload("live", note):
            break
    else:
        say("the bundle could not be uploaded: stopping before the push")
        sys.exit(1)
    while (s := status(now)) in ("RUNNING", "QUEUED", "UNKNOWN"):
        time.sleep(180)
    say(now, "has ended:", s)
    left = tpu_left()
    if left < NEED + RESERVE:
        say(f"not pushed: {left:.0f} s of free TPU quota left, a session may need {NEED} s")
        sys.exit(2)
    for _ in range(80):
        out = call(["kglrun.py", str(Path(sys.executable).parent / "kaggle"), "kernels", "push", "-p", f"../bicluster/{then}"], 300)
        if "successfully pushed" in out:
            say("pushed", then, f"({left:.0f} s of free TPU quota left)")
            return
        say("push:", out.splitlines()[-1][:200] if out else "no answer")
        time.sleep(90)
        if status(then) in ("RUNNING", "QUEUED"):
            say(then, "is in the queue")
            return
    sys.exit(3)


if __name__ == "__main__":
    main()
