"""exp145: the 27B reader a TPU session trained, read on two T4s in 4 bits as a submission would (r27_context.py), against the TPU's own
evaluation of the same passages: accuracy, agreement, tokens per second, with and without labelled topic twins in front.

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_q38_check.py [<kernel>:<tag>/<checkpoint>] [passages]     -> ntl-q38-check (GPU, private)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = r'''import glob, hashlib, json, os, subprocess, sys, time
import numpy as np, pandas as pd
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
KERNEL, TAG, CKPT, N = "__KERNEL__", "__TAG__", "__CKPT__", __N__
ck = os.path.dirname(find(f"{KERNEL}/{TAG}/{CKPT}/adapter_config.json"))
out = os.path.dirname(os.path.dirname(ck))
with np.load(f"{out}/{TAG}/eval_{CKPT}.npz", allow_pickle=False) as z:
    E = {k: z[k] for k in z.files if k.startswith("stack__")}
st = pd.read_parquet(find("stack_rows.parquet")).set_index("id")
ids, groups, y = E["stack__ids"].astype(str), E["stack__groups"], E["stack__y"]
some = np.random.default_rng(0).permutation(np.unique(groups))
size = pd.Series(groups).value_counts().reindex(some).cumsum()
pick = np.flatnonzero(np.isin(groups, some[: int((size <= N).sum())]))                         # whole groups
labels = sorted(st.model.unique())
assert (np.array(labels)[y] == st.model.loc[ids].to_numpy()).all()
os.makedirs("/kaggle/temp/check", exist_ok=True)
pd.DataFrame(dict(id=ids[pick], text=st.text.loc[ids[pick]].to_numpy())).to_csv("/kaggle/temp/check/q.csv", index=False)
np.save("/kaggle/temp/check/g.npy", np.unique(groups[pick], return_inverse=True)[1])
# the labelled answers the TPU looked up
p = pd.read_parquet(find("passages.parquet", "ntl-twins-index"), columns=["text", "model"])
h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
o = np.argsort(h)
with np.load(find("eval_refs.npz"), allow_pickle=False) as z:
    q, rank, want = (z[f"stack__{k}"] for k in ("q", "rank", "h"))
at = o[np.minimum(np.searchsorted(h[o], want), len(o) - 1)]
new = np.full(len(ids), -1)
new[pick] = np.arange(len(pick))
ok = (h[at] == want) & (new[q] >= 0)
use, ref = np.unique(at[ok], return_inverse=True)
data = [t.encode() for t in p.text.iloc[use]]
guess = np.array(labels)[E["stack__plain"].argmax(1)][pick]
np.savez("/kaggle/temp/check/refs.npz", q=new[q[ok]], rank=rank[ok], ref=ref, label=p.model.iloc[use].to_numpy().astype("U"), guess=guess.astype("U"),
         text_bytes=np.frombuffer(b"".join(data), np.uint8), text_at=np.cumsum([0] + [len(b) for b in data]))
say(len(pick), "passages in", len(np.unique(groups[pick])), "groups,", len(use), "labelled answers,", round(float((h[at] == want).mean()), 3), "of all found")
mount = lambda owner, slug: next(p for p in (f"/kaggle/input/datasets/{owner}/{slug}", f"/kaggle/input/{slug}") if os.path.isdir(p))
wheels = os.path.dirname(os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/name-that-llm-artifacts/qwen38-offline-linux/*.whl", recursive=True))[0])))
spec = dict(name="bicl_q38", ckpt=ck, labels=labels, reference=mount("takasuh168", "qwen38-27b-nf4-name-that-llm"), shards=[f"{mount('nischaydnk', f'ntl-27b-nf4-shard{i}')}/model-{i:05d}-of-00004.safetensors" for i in range(1, 5)],
            wheels_assets=wheels, max_k=6, max_pass_len=448, temp=1.0,
            variants=[dict(by_family=True, shown_only=True), dict(by_family=True, shown_only=True, max_k_shown=1), dict(by_family=True, shown_only=True, most=4)])
code = subprocess.run([sys.executable, "-u", "r27_context.py", "--query", "/kaggle/temp/check/q.csv", "--groups", "/kaggle/temp/check/g.npy", "--spec", json.dumps(spec), "--refs", "/kaggle/temp/check/refs.npz",
                       "--out", "/kaggle/working/t4.npz"], env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")).returncode
assert code == 0, code
r = np.load("/kaggle/working/t4.npz")
assert r["ids"].astype(str).tolist() == ids[pick].tolist()
t = y[pick]
ba = lambda s, m: float(np.mean([(s[m][t[m] == c].argmax(1) == c).mean() for c in sorted(set(t[m]))]))
nll = lambda s, m: float(-s[m][np.arange(m.sum()), t[m]].mean())
every = np.ones(len(pick), bool)
for name, a, b, m in (("without labelled answers", r["without"], E["stack__plain"][pick], every), ("with them", r["shown"], E["stack__shown"][pick], r["has"] & E["stack__has"][pick])):
    a, b = a.astype(float), b.astype(float)
    say(f"{name}: {m.sum()} passages | accuracy T4 {(a[m].argmax(1) == t[m]).mean():.4f}, TPU {(b[m].argmax(1) == t[m]).mean():.4f} | balanced {ba(a, m):.4f} / {ba(b, m):.4f} | NLL {nll(a, m):.4f} / {nll(b, m):.4f} | "
        f"same decision {(a[m].argmax(1) == b[m].argmax(1)).mean():.4f} | mean difference of the true author's log-probability {np.abs(a[m][np.arange(m.sum()), t[m]] - b[m][np.arange(m.sum()), t[m]]).mean():.4f}")
for k, name in enumerate(("one vendor per sequence", "one passage per sequence", "one vendor per sequence, four labelled answers at most")):
    m = r[f"v{k}__has"] & r["has"]
    s = r[f"v{k}__shown"].astype(float)
    say(f"{name}: {m.sum()} passages, {float(r[f'v{k}__seconds']):.0f} s | accuracy {(s[m].argmax(1) == t[m]).mean():.4f} against {(r['shown'][m].argmax(1) == t[m]).mean():.4f} by prompt group and {(r['without'][m].argmax(1) == t[m]).mean():.4f} without | "
        f"NLL {nll(s, m):.4f} / {nll(r['shown'].astype(float), m):.4f} / {nll(r['without'].astype(float), m):.4f}")
say("passages read with labelled answers: T4", round(float(r["has"].mean()), 3), "TPU", round(float(E["stack__has"][pick].mean()), 3), "| seconds of reading", round(float(r["seconds"])))
say("DONE")
'''


def main(what, n):
    from build_readereval import DOCKER

    kernel, path = what.split(":")
    tag, ckpt = path.split("/")
    name = "ntl-q38-check"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__KERNEL__", kernel).replace("__TAG__", tag).replace("__CKPT__", ckpt).replace("__N__", str(n))
    compile(run, name, "exec")
    like = json.loads((HERE / "ntl-newreaders" / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb27 = json.loads((HERE / "ntl-newreaders" / "ntl-newreaders.ipynb").read_text(encoding="utf-8"))["cells"]
    stage = next("".join(c["source"]) for c in nb27 if "".join(c["source"]).startswith("%%writefile r27_stage.py"))
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp145: the retrained 27B reader on two T4s against the TPU. Private."}, code(stage),
                    code("%%writefile r27_context.py\n" + (HERE / "r27_context.py").read_text(encoding="utf-8")), code(run)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    meta = dict(like, id=f"omerfarukmerey/{name}", title=name, code_file=f"{name}.ipynb", is_private=True, enable_gpu=True, enable_internet=False, docker_image=DOCKER,
                kernel_sources=[f"omerfarukmerey/{kernel}", "omerfarukmerey/ntl-twins-index", "omerfarukmerey/ntl-extra-prep"], model_sources=[],
                dataset_sources=[d for d in like["dataset_sources"] if any(k in d for k in ("ntl-27b-nf4-shard", "qwen38-27b-nf4-name-that-llm", "native24", "artifacts", "olmo2"))])
    (HERE / name).mkdir(exist_ok=True)
    (HERE / name / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name, meta["dataset_sources"], meta["kernel_sources"], meta.get("machine_shape"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ntl-tpu-a:q38c/all", int(sys.argv[2]) if len(sys.argv) > 2 else 500)
