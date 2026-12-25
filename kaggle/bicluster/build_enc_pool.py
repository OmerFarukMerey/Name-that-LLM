"""exp153: ModernBERT-large on the whole pool (enc_pool.py), a private training kernel on two T4s.

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_enc_pool.py data <scratch dir>     the private dataset ntl-pool-own
    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_enc_pool.py kernels                ntl-mbert-pool and its CPU rehearsal
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = "ntl-pool-own"
MODEL = "answerdotai/ModernBERT-large"

RUN = r'''import glob, json, os, subprocess, sys, time
T0 = time.time()
D = os.path.dirname(sorted(glob.glob("/kaggle/input/**/ntl-pool-own/pool.parquet", recursive=True))[0])
comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
args = dict(__ARGS__, pool=D + "/pool.parquet", official=comp + "/train.csv", sets=dict(stack=D + "/stack.parquet", fresh=D + "/fresh.parquet"), out="/kaggle/working/mbert")
print(json.dumps(args), flush=True)
from huggingface_hub import snapshot_download
for k in range(4):
    try:
        args["model"] = snapshot_download(args["model"], allow_patterns=["*.json", "*.safetensors", "*.txt"] if not args.get("tiny") else ["*.json", "*.txt"])
        break
    except Exception as e:
        print("download", k, repr(e)[:200], flush=True)
        time.sleep(30)
print("model files", os.listdir(args["model"]), f"{time.time() - T0:.0f} s", flush=True)
env = dict(os.environ, TOKENIZERS_PARALLELISM="true", OMP_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29511", "enc_pool.py", json.dumps(args)], env=env)
print("exit", r.returncode, f"{time.time() - T0:.0f} s", flush=True)
'''

CHECK = r'''# the saved model must give the same log-probabilities as the trainer
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, torch, enc_pool
d = pd.read_parquet(args["sets"]["stack"])
t = time.time()
m = enc_pool.Reader("/kaggle/working/mbert", "cuda:0" if torch.cuda.is_available() else "cpu")
k = 400 if args.get("tiny") else len(d)
z = m(d.text[:k])
w = np.load("/kaggle/working/mbert/pred_full.npz", allow_pickle=False)
assert w["stack__id"][:k].astype(str).tolist() == d.id[:k].astype(str).tolist() and w["labels"].astype(str).tolist() == m.labels
print("reload:", k, "passages in", round(time.time() - t), "s; largest difference", float(np.abs(z - w["stack"][:k]).max()), "| same answers", float((z.argmax(1) == w["stack"][:k].argmax(1)).mean()))
print({f: os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk("/kaggle/working/mbert") for f in fs})
'''


def data(S):
    import numpy as np
    import pandas as pd

    p = pd.read_parquet(S + "/ngram/pool.parquet")
    h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
    p = p[~np.isin(h, np.load(HERE / "ntl-tpu-code/near_official.npy"))].reset_index(drop=True)            # extra passages on official topics
    labels = sorted(pd.read_csv(HERE.parents[1] / "data/raw/train.csv").model.unique())
    out = HERE / DATA
    out.mkdir(exist_ok=True)
    pd.DataFrame(dict(text=p.text, y=p.model.map({l: i for i, l in enumerate(labels)}).astype("int8"), key=pd.factorize(p.key)[0].astype("int32"), style=p["style"].astype("float32"))).to_parquet(out / "pool.parquet", index=False)
    for n in ("stack", "fresh"):
        pd.read_parquet(S + f"/ngram/{n}.parquet")[["id", "text", "model"]].to_parquet(out / f"{n}.parquet", index=False)
    (out / "dataset-metadata.json").write_text(json.dumps(dict(title=DATA, id=f"omerfarukmerey/{DATA}", licenses=[dict(name="other")]), indent=1))
    print(len(p), "passages;", {f.name: round(f.stat().st_size / 2 ** 20, 1) for f in out.iterdir()})


def kernel(name, gpu, **args):
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp153: ModernBERT-large fine-tuned on the whole public pool, then on the official passages. Private training run."},
             code("%%writefile enc_pool.py\n" + (HERE / "enc_pool.py").read_text(encoding="utf-8")), code(RUN.replace("__ARGS__", repr(dict(args, model=MODEL)))), code(CHECK)]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=4)
    d = HERE / name
    d.mkdir(exist_ok=True)
    (d / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    m = dict(id=f"omerfarukmerey/{name}", title=name, code_file=f"{name}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=gpu, enable_tpu=False, enable_internet=True,
             dataset_sources=[f"omerfarukmerey/{DATA}"], competition_sources=["name-that-llm"], kernel_sources=[], model_sources=[], keywords=[])
    if gpu:
        m["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print("built", name, args)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data(sys.argv[2])
    else:
        kernel("ntl-mbert-pool", True, seconds=10800, tokens=4096, every=200)
        kernel("ntl-mbert-dry", False, tiny=True, limit=6000, seconds=150, tokens=2048, every=40, measure=20, epochs2=1)
