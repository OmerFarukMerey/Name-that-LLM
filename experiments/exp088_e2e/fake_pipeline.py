"""Stand-in for run_pipeline.py in the stage end-to-end test: serves real train readings for the query texts.
flash / glm53 = our prefix-B runs (ntl-glmllp-*), flasho = exp051's independent old-prefix Flash run; features at
--max-text-tokens via exp050's copy of features.py. Checks the prefix and user turn each tag must get."""
import argparse, json, os, sys
from pathlib import Path
R = Path("/Users/ofm/Desktop/Kaggle/Name-that-LLM")
sys.path[:0] = [str(R / "experiments"), str(R / "src")]
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
for k in ("--bin", "--segs", "--csv", "--out", "--tag", "--work", "--seq-batch", "--state-dtype", "--max-text-tokens",
          "--prefix", "--budget-s", "--user-template", "--shrink-min", "--ubatch-div"):
    ap.add_argument(k)
ap.add_argument("--pack", action="store_true"); ap.add_argument("--prefetch", action="store_true")
a = ap.parse_args()
import exp050_glm_ll_head as X, exp065_user_prefix as P, exp051_glm_cut160 as Y
q = pd.read_csv(a.csv, dtype={"id": str})
ids, texts, cut = q.id.tolist(), q.text.fillna("").astype(str).tolist(), int(a.max_text_tokens)
print(json.dumps({"tag": a.tag, "n": len(ids), "cut": cut, "prefix": a.prefix, "user": a.user_template,
                  "budget": a.budget_s}), flush=True)
gr = R / "outputs/glm_runs"
if a.tag in ("flash", "glm53"):
    assert "{user}" in a.prefix and a.user_template, "B passes need the user turn"
    sc = P.load_prefix(gr / f"dl_glmllp_{a.tag}/out", a.tag, ids)
elif a.tag == "flasho":
    assert "{user}" not in a.prefix and a.user_template is None and "Reasoning Effort: Max" in a.prefix, a.prefix
    if os.environ.get("FAKE_FAIL_O"):
        sys.exit(int(os.environ["FAKE_FAIL_O"]))
    sc = Y.load(Y.D160, "flash", ids)
else:
    raise SystemExit(f"unknown tag {a.tag}")
sc = [s[:cut] for s in sc]
names = [c for c in pd.read_csv(R / "outputs/pb115_lumibee/flash_features.csv", nrows=1).columns if c != "id"]
f = pd.DataFrame(X.features(sc, texts, cut))[names]
f.insert(0, "id", ids)
f.to_csv(Path(a.out) / f"{a.tag}_features.csv", index=False)
off = np.zeros(len(sc) + 1, np.int64); off[1:] = np.cumsum([len(s) for s in sc])
np.savez(Path(a.out) / f"{a.tag}_scores.npz", ids=np.asarray(ids, dtype="U"), offsets=off,
         scores=np.concatenate(sc).astype(np.float32))
(Path(a.out) / f"{a.tag}_timing.json").write_text(json.dumps({"tag": a.tag, "n_done": len(ids)}))
