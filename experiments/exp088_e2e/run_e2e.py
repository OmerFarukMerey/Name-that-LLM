"""End-to-end run of build_qro's patched v1_stage.py main() on a held-out train fold (prompt fold 1 of the default
split plays the test) with fake_pipeline.py serving real train readings: the commit run never reaches the stage
(FAST_COMMIT), so this is the only run of the new code before the hidden rerun.
    E2E_WORK=<scratch dir> PYTHONPATH=src python experiments/exp088_e2e/run_e2e.py <mode>
    mode: none (view O off) | on | skip (no time left for it) | fail (its pass exits 1); fold: 0-4 (default 1)"""
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = Path("/Users/ofm/Desktop/Kaggle/Name-that-LLM")
sys.path[:0] = [str(R / "experiments"), str(R / "src"), str(R / "kaggle/nlm")]
import numpy as np, pandas as pd
mode = sys.argv[1]
fold = int(sys.argv[2]) if len(sys.argv) > 2 else 1
W = Path(os.environ.get("E2E_WORK", "/tmp")) / f"qro_e2e_{mode}_{fold}"; W.mkdir(parents=True, exist_ok=True)
import build_qro as Q
src = [c for c in Q.load()["cells"] if c["cell_type"] == "code" and c["source"].startswith(Q.STAGE)][0]["source"]
for a_, b_ in Q.PATCHES:
    assert src.count(a_) == 1; src = src.replace(a_, b_)
V1 = W / "v1"; V1.mkdir(exist_ok=True)
(V1 / "v1_stage.py").write_text(src.split("\n", 1)[1])
import base64, io, re, tarfile   # v1_token_features.py and ll_model.json from the upstream's payload cell
pay = [c for c in Q.load()["cells"] if c["cell_type"] == "code" and c["source"].startswith(Q.PAYLOAD)][0]["source"]
(V1 / "v1_token_features.py").write_bytes(base64.b64decode(re.search(
    r"\(V1_DIR / 'v1_token_features.py'\).write_bytes\(base64.b64decode\('([^']+)'\)\)", pay).group(1)))
tar = tarfile.open(fileobj=io.BytesIO(base64.b64decode(re.search(r'V1_PAYLOAD = "([^"]+)"', pay).group(1))), mode="r:gz")
(V1 / "ll_model.json").write_bytes(tar.extractfile("ll_model.json").read())
import exp079_lv724_clean as C, exp051_glm_cut160 as Y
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
names = [c for c in pd.read_csv(R / "outputs/pb115_lumibee/flash_features.csv", nrows=1).columns if c != "id"]
o = pd.DataFrame(X.features(Y.load(Y.D512, "flash", C.ids), C.texts, 64))[names]; o.insert(0, "id", C.ids)
o.to_csv(W / "vo_train.csv", index=False)
env = dict(os.environ)
if mode != "none":
    env.update(NTL_VO_CUT="64", NTL_VO_TRAIN=str(W / "vo_train.csv"))
if mode == "fail":
    env["FAKE_FAIL_O"] = "1"
deadline = time.monotonic() + (400 if mode == "skip" else 8 * 3600)
# skip: ~220 s left after the 180 s reserve; Flash's fixed cost 150 s lets Flash + GLM-5.3 fit (1.1 x 151 s) but not
# view O after them (1.25 x 150 s)
cost = ["--fixed-s-flash", "178" if mode == "skip" else "0.1", "--row-s-flash", "1e-6", "--fixed-s-glm53", "0.1",
        "--row-s-glm53", "1e-6"]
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
print(f"fold {fold} {mode}: BA stack", balanced_accuracy(y.values, np.asarray(C.LABELS)[zl.argmax(1)]), "after stage", balanced_accuracy(y.values, sub.model.values))
