"""Stand-in for run_pipeline.py in build_qrr's stage end-to-end test: serves real train readings for the query rows.
B rows (plain ids) = our prefix-B runs (ntl-glmllp-*), R rows (id + '#r') = our prefix-R runs (ntl-glmllpr-*). Checks
the user turn of every row: B rows no request, R rows ntl-promptrec's request + ' ' (NTL_REC_ROWS, as the patched
runner reads it). FAKE_DROP_<TAG>=n drops the last n rows, as the runner's shrink does when a pass runs slow."""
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
import exp050_glm_ll_head as X, exp065_user_prefix as P
q = pd.read_csv(a.csv, dtype={"id": str})
ids, texts, cut = q.id.tolist(), q.text.fillna("").astype(str).tolist(), int(a.max_text_tokens)
assert a.tag in ("flash", "glm53") and "{user}" in a.prefix and a.user_template
rows = os.environ.get("NTL_REC_ROWS")
recs = json.load(open(rows, encoding="utf-8")) if rows else [""] * len(ids)
assert len(recs) == len(ids)
REQ = json.load(open(R / "outputs/exp087/promptrec/out/promptrec.json", encoding="utf-8"))
n_r = 0
for i, r in zip(ids, recs):
    if i.endswith("#r"):
        assert r == REQ[i[:-2]] + " ", (i, r)
        n_r += 1
    else:
        assert r == "" and n_r == 0, "B rows come first and carry no request"
drop = int(os.environ.get(f"FAKE_DROP_{a.tag.upper()}", "0"))
if drop:
    ids, texts = ids[:len(ids) - drop], texts[:len(texts) - drop]
print(json.dumps({"tag": a.tag, "n": len(ids), "n_r": n_r, "dropped": drop, "cut": cut, "budget": a.budget_s}), flush=True)
gr = R / "outputs/glm_runs"
base = [i[:-2] if i.endswith("#r") else i for i in ids]
sb = dict(zip(base, P.load_prefix(gr / f"dl_glmllp_{a.tag}/out", a.tag, base)))
sr = dict(zip(base, P.load_prefix(gr / f"dl_glmllpr_{a.tag}/out", a.tag, base)))
sc = [(sr if i.endswith("#r") else sb)[b][:cut] for i, b in zip(ids, base)]
names = [c for c in pd.read_csv(R / "outputs/pb115_lumibee/flash_features.csv", nrows=1).columns if c != "id"]
f = pd.DataFrame(X.features(sc, texts, cut))[names]
f.insert(0, "id", ids)
f.to_csv(Path(a.out) / f"{a.tag}_features.csv", index=False)
off = np.zeros(len(sc) + 1, np.int64); off[1:] = np.cumsum([len(s) for s in sc])
np.savez(Path(a.out) / f"{a.tag}_scores.npz", ids=np.asarray(ids, dtype="U"), offsets=off,
         scores=np.concatenate(sc).astype(np.float32))
(Path(a.out) / f"{a.tag}_timing.json").write_text(json.dumps({"tag": a.tag, "n_done": len(ids), "shrinks": []}))
