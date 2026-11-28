"""End-to-end run of build_qrr's patched v1_stage.py main() on a held-out train fold (a prompt fold of the default
split plays the test), with fake_pipeline.py / fake_promptrec.py serving real train readings and requests: the commit
run never reaches the stage (FAST_COMMIT), so this is the only run of the new code before the hidden rerun.
    E2E_WORK=<scratch dir> PYTHONPATH=src python experiments/exp090_e2e/run_e2e.py <mode> [fold]
    mode: none (RR off: the upstream) | on | off (too little time for R) | failq (request pass exits 1) |
          dropf (the Flash pass drops its last 30 rows) | dropg (the GLM-5.3 pass drops every R row and 5 B rows)"""
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = Path("/Users/ofm/Desktop/Kaggle/Name-that-LLM")
sys.path[:0] = [str(R / "experiments"), str(R / "src"), str(R / "kaggle/nlm")]
import numpy as np, pandas as pd
mode = sys.argv[1]
fold = int(sys.argv[2]) if len(sys.argv) > 2 else 1
W = Path(os.environ.get("E2E_WORK", "/tmp")) / f"qrr_e2e_{mode}_{fold}"; W.mkdir(parents=True, exist_ok=True)
import build_qrr as Q
src = [c for c in Q.load()["cells"] if c["cell_type"] == "code" and c["source"].startswith(Q.STAGE)][0]["source"]
for a_, b_ in Q.PATCHES:
    assert src.count(a_) == 1; src = src.replace(a_, b_)
V1 = W / "v1"; V1.mkdir(exist_ok=True)
(V1 / "v1_stage.py").write_text(src.split("\n", 1)[1])
(V1 / "v1_token_features.py").write_bytes(Q.payload_file("v1_token_features.py"))
(V1 / "ll_model.json").write_bytes(Q.payload_file("ll_model.json"))
rr = W / "rr_train"; rr.mkdir(exist_ok=True)
for n, df in Q.rr_train().items():
    df.to_csv(rr / n, index=False, float_format="%.9g")
import exp079_lv724_clean as C
from ntl.cv import prompt_folds
X = C.X
folds = prompt_folds(C.prompts)
te = folds == fold
C.train.loc[te, ["id", "text"]].to_csv(W / "test.csv", index=False)
C.train.loc[~te, ["id", "prompt_id", "text", "model"]].to_csv(W / "train.csv", index=False)
nlm = np.load(X.E.NLM_OOF)
members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))[te]
np.savez(W / "final-logits.npz", ids=np.asarray(C.train.id[te].astype(str), dtype="U"),
         labels=np.asarray(C.LABELS, dtype="U"), logits=zl)
env = dict(os.environ)
if mode != "none":
    env.update(NTL_RR_TRAIN=str(rr), NTL_RR_QWEN="/nonexistent/qwen3-8b", NTL_RR_SCRIPT=str(HERE / "fake_promptrec.py"),
               NTL_RR_FMAX="0.20", NTL_RR_CMIN="0.25")
if mode == "failq":
    env["FAKE_FAIL_Q"] = "1"
n_te = int(te.sum())
if mode == "dropf":
    env["FAKE_DROP_FLASH"] = "30"
if mode == "dropg":
    env["FAKE_DROP_GLM53"] = str(int(0.20 * n_te) + 5)
# off: ~220 s left after the 180 s reserve, less than 1.1 x the request pass's 240 s fixed cost; B still fits
deadline = time.monotonic() + (400 if mode == "off" else 8 * 3600)
cost = ["--fixed-s-flash", "0.1", "--row-s-flash", "1e-6", "--fixed-s-glm53", "0.1", "--row-s-glm53", "1e-6"]
cmd = [sys.executable, str(V1 / "v1_stage.py"), "--test-csv", str(W / "test.csv"), "--final-logits", str(W / "final-logits.npz"),
       "--post-logits", str(W / "prefix-votes.npz"), "--pb115-dir", str(R / "outputs/pb115_lumibee"), "--train-csv", str(W / "train.csv"),
       "--hybrid-alpha", "0.50", "--max-cover", "0.40", "--out", str(W / "submission.parquet"), "--report", str(W / "report.json"),
       "--bin", "/nonexistent", "--pipeline", str(HERE / "fake_pipeline.py"), "--flash-segs", "/nonexistent/f*.gguf",
       "--glm53-segs", "/nonexistent/g*.gguf", "--model", str(V1 / "ll_model.json"), "--work", str(W / "work"),
       "--outdir", str(W / "out"), "--deadline-mono", repr(deadline), "--seq-batch", "8", "--ubatch-div", "1",
       "--priority-order", "--shrink"] + cost
code = subprocess.call(cmd, env=env, cwd=str(W))
print("exit", code)
rep = json.loads((W / "report.json").read_text())
print({k: v for k, v in rep.items() if not isinstance(v, dict)})
sub = pd.read_parquet(W / "submission.parquet")
y = C.train.set_index("id").loc[sub.id, "model"]
from ntl.metrics import balanced_accuracy
print(f"fold {fold} {mode}: BA stack", round(balanced_accuracy(y.values, np.asarray(C.LABELS)[zl.argmax(1)]), 4),
      "after stage", round(balanced_accuracy(y.values, sub.model.values), 4))
