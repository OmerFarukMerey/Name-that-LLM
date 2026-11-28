"""Checks a committed fork before it is submitted: the pulled latest version's code cells equal the local build, its
output has submission.parquet with the visible test's rows, the committed prefix_variant_stage.py equals the build's
stage cell, and the log has no traceback. Run through kglrun.py for auth.

    python kglrun.py python verify_commit.py <kernel slug> <local build dir> <scratch dir>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

slug, build, scratch = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
name = slug.split("/")[1]
code = lambda nb: "".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                          for c in nb["cells"] if c["cell_type"] == "code")
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
local = json.loads((build / f"{name}.ipynb").read_text(encoding="utf-8"))
pull, out = scratch / "pull", scratch / "out"
pull.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
kg = [sys.executable, str(Path(__file__).resolve().parent / "kgl.py")]
subprocess.run(kg + ["kernels", "pull", slug, "-p", str(pull), "-m"], check=True, capture_output=True)
subprocess.run(kg + ["kernels", "output", slug, "-p", str(out)], check=True, capture_output=True)
pulled = json.loads(next(pull.glob("*.ipynb")).read_text(encoding="utf-8"))
ok = {"pulled code == build": code(pulled) == code(local)}
print("code sha: build", sha(code(local)), "pulled", sha(code(pulled)))
subs = list(out.rglob("submission.parquet"))
ok["submission.parquet"] = bool(subs)
if subs:
    s = pd.read_parquet(subs[0])
    ok["columns id, model"] = s.columns.tolist() == ["id", "model"]
    print("submission rows", len(s), s.model.value_counts().to_dict())
stage = [c["source"] for c in local["cells"] if c["cell_type"] == "code"
         and c["source"].startswith("%%writefile /kaggle/working/prefix_variant_stage.py\n")]
committed = list(out.rglob("prefix_variant_stage.py"))
if stage:
    ok["committed stage == build"] = bool(committed) and committed[0].read_text(encoding="utf-8").rstrip("\n") == stage[0].split("\n", 1)[1].rstrip("\n")
logs = list(out.glob("*.log"))
text = logs[0].read_text(encoding="utf-8", errors="replace") if logs else ""
ok["log present"] = bool(logs)
ok["no traceback"] = "Traceback" not in text
print(json.dumps(ok, indent=1))
print("ALL OK" if all(ok.values()) else "CHECK FAILED")
