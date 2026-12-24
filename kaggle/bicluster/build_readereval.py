"""exp096: further Bi-Cluster readers on the rows and prompt groups of an earlier fresh evaluation.

ntl-fresheval-s3 saved every member's terms and the pipeline's prompt groups for 1,460 fresh rows. This kernel rebuilds
the same test file (same seed), checks it against that run's ids and labels, and runs more readers through
bicl_worker.py on the same groups, so their terms join the saved ones offline (experiments/exp095_fresh_blend.py).
Each reader is first checked on train rows its checkpoint saw (3 prompts, clusters of 4).

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_readereval.py mistral [gemma olmo ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_fresheval import FRESH  # noqa: E402

HERE = Path(__file__).resolve().parent
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
SEED, SOURCE = 3, "omerfarukmerey/ntl-fresheval-s3"
# tag -> (reader name, checkpoint folder in stupidxie/ntl-v24-assets, Kaggle model, folder name to find it by, 4-bit)
READERS = {
    "mistral": ("bicl_mistral", "cluster_mistral24b_soup_v20_v18r_final",
                "mistral-ai/mistral-small-24b/Transformers/mistral-small-24b-base-2501/1", "mistral-small-24b-base-2501", True),
    "gemma": ("bicl_gemma", "cluster_gemma4_31b_soup3_v21r_final", "google/gemma-4/Transformers/gemma-4-31b/1", "gemma-4-31b", True),
    "olmo": ("bicl_olmo", "cluster_olmo32b_v22clean_448_final",
             "esthermaria/olmo-3-1-32b-instruct/Transformers/32b-instruct-bf16/1", "32b-instruct-bf16", True),
    # exp104: a sixth 18-class reader, in the team's earlier dataset stupidxie/ntl-v20-models (no weight published)
    "qwen32": ("bicl_qwen32", "cluster_qwen32b_v23_soup_final", "qwen-lm/qwen-3/Transformers/32b/1", "/32b/", True),
}
# the two readers of the submissions again, with the passages of each cluster in reverse order (a second reading)
READERS.update({
    "phi4r": ("bicl_phi4_rev", "cluster_phi4_soup3_v22_v18r12_final", "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1",
              "nyxkrage-uploaded", False),
    "q14r": ("bicl_q14_rev", "cluster_q14_soup_v20_v18r_final", "qwen-lm/qwen-3/Transformers/14b-base/1", "14b-base", False),
})
# exp109: the v23 soups of stupidxie/ntl-v20-models, 40-45% of each a newer training run (..._v23_448_reg) that none of the
# readers in use contains. The 4-bit ones read our NF4 copies.
READERS.update({
    "phi4v23": ("bicl_phi4_v23", "cluster_phi4_v23_soup_final", "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1", "nyxkrage-uploaded", False),
    "q14v23": ("bicl_q14_v23", "cluster_q14_v23_soup_final", "qwen-lm/qwen-3/Transformers/14b-base/1", "14b-base", False),
    "mistralv23": ("bicl_mistral_v23", "cluster_mistral24b_v23_soup_final", "omerfarukmerey/ntl-mistral-nf4-p", "/mistral-nf4/", True),
    "gemmav23": ("bicl_gemma_v23", "cluster_gemma4_31b_v23_soup_final", "omerfarukmerey/ntl-gemma-nf4", "/gemma-nf4/", True),
    "olmov23": ("bicl_olmo_v23", "cluster_olmo32b_v23_soup_final", "omerfarukmerey/ntl-olmo-nf4", "/olmo-nf4/", True),
})
CLAUDE = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]
# family specialists of stupidxie/ntl-v20-models: tag -> (name, checkpoint folder, Kaggle model, folder to find it by, family)
SPECIALISTS = {
    "claude5phi4": ("bicl_claude5_phi4", "cluster_claude5_phi4_v23_soup_final",
                    "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1", "nyxkrage-uploaded", CLAUDE),
    "claude5q14": ("bicl_claude5_q14", "cluster_claude5_q14_v23_soup_final",
                   "qwen-lm/qwen-3/Transformers/14b-base/1", "14b-base", CLAUDE),
    "gemflash": ("bicl_gemflash", "cluster_gemflash_phi4_soup3_v22_v18r_final",
                 "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1", "nyxkrage-uploaded",
                 ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]),
}

RUN = r'''import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd
SPECS = __SPECS__
terms = next(p for p in glob.glob("/kaggle/input/**/terms.npz", recursive=True) if "fresheval" in p)
z = np.load(terms, allow_pickle=False)
test = pd.read_csv("/kaggle/temp/freshdata/test.csv", dtype={"id": str})
truth = pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
ref = pd.read_csv(os.path.join(os.path.dirname(terms), "fresh_truth.csv"), dtype={"id": str})
assert z["ids"].astype(str).tolist() == test.id.tolist() == truth.id.tolist()
assert ref[["id", "prompt_id", "model"]].equals(truth[["id", "prompt_id", "model"]]), "the fresh rows differ from the earlier run"
labels = z["labels"].astype(str).tolist()
y = truth.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
cls = sorted(set(y.tolist()))
ba = lambda pred: float(np.mean([(pred[y == c] == c).mean() for c in cls]))
os.makedirs("/kaggle/temp/re", exist_ok=True)
np.save("/kaggle/temp/re/groups.npy", z["groups"])
comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
tr = pd.read_csv(comp + "/train.csv", dtype={"id": str})
tr = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:3])].reset_index(drop=True)
# one worker call per reader (one model load): the train rows first, then the fresh rows
both = pd.concat([tr[["id", "text"]], test[["id", "text"]]], ignore_index=True)
both.to_csv("/kaggle/temp/re/query.csv", index=False)
gtr = np.unique(tr.prompt_id, return_inverse=True)[1]
np.save("/kaggle/temp/re/groups_both.npy", np.concatenate([gtr, z["groups"] + gtr.max() + 1]))
ytr = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
root = lambda d: next((p for p in (f"/kaggle/input/datasets/stupidxie/{d}", f"/kaggle/input/{d}") if os.path.isdir(p)), "")
n = len(tr)

for name, ckpt, find, quant in SPECS:
    base = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if find in p)[0])
    ck = next(p for p in (f"{root('ntl-v24-assets')}/{ckpt}/{ckpt}", f"{root('ntl-v20-models')}/{ckpt}") if os.path.isfile(p + "/meta.json"))
    spec = dict(name=name, path=base, ckpt=ck, quant_4bit=quant, labels=labels, reverse=name.endswith("_rev"), precopy=quant, max_cluster_tokens=1900 if quant else 1280)
    print("==", name, base, flush=True)
    t = time.time()
    tmp = f"/kaggle/temp/re/{name}.npz"
    code = subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/re/query.csv",
                           "--groups", "/kaggle/temp/re/groups_both.npy", "--spec", json.dumps(spec), "--out", tmp]).returncode
    if code:
        print(f"READER FAILED: {name} exit {code}", flush=True)
        continue
    r = np.load(tmp)
    assert r["ids"].astype(str).tolist() == both.id.tolist()
    print(f"{name}: in-sample accuracy {float((r['plain'][:n].argmax(1) == ytr).mean()):.3f} on {n} train rows", flush=True)
    plain, cent, multi = r["plain"][n:], r["cent"][n:], r["multi"][n:]
    np.savez(f"/kaggle/working/{name}.npz", ids=test.id.values.astype("U"), plain=plain, cent=cent, multi=multi, seconds=r["seconds"])
    print(f"{name}: fresh rows plain BA {ba(plain.argmax(1)):.4f}, centred head on rows in clusters "
          f"{float((cent.argmax(1) == y)[multi].mean()):.4f}, {float(r['seconds']):.0f} s in the reader, {time.time() - t:.0f} s in all", flush=True)

# family specialists: the fresh rows whose saved base blend gives the family >= 0.06, clustered among themselves
lp = sum(z[k].astype(np.float64) for k in z.files if k.startswith("lp__"))
lp = lp / max(1, sum(np.abs(z[k]).max() > 0 for k in z.files if k.startswith("lp__")))
P = np.exp(lp - lp.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
v20 = next((p for p in ("/kaggle/input/datasets/stupidxie/ntl-v20-models", "/kaggle/input/ntl-v20-models") if os.path.isdir(p)), None)
for name, ckpt, find, family in SPECIALISTS:
    base = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if find in p)[0])
    fam = [labels.index(l) for l in family]
    rows = np.flatnonzero(P[:, fam].sum(1) >= 0.06)
    np.save(f"/kaggle/temp/re/{name}_rows.npy", rows)
    print("==", name, base, f"{len(rows)} / {len(test)} rows with family mass >= 0.06", flush=True)
    t = time.time()
    out = f"/kaggle/working/{name}.npz"
    spec = dict(name=name, path=base, ckpt=f"{v20}/{ckpt}", own_labels=True)
    code = subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/freshdata/test.csv",
                           "--groups", "/kaggle/temp/re/groups.npy", "--rows", f"/kaggle/temp/re/{name}_rows.npy",
                           "--spec", json.dumps(spec), "--out", out]).returncode
    if code:
        print(f"SPECIALIST FAILED: {name} exit {code}", flush=True)
        continue
    r = np.load(out)
    infam = np.isin(y[rows], fam)
    pred = np.asarray(fam)[r["plain"].argmax(1)]
    print(f"{name}: accuracy inside the family on the {int(infam.sum())} family rows it read {float((pred == y[rows])[infam].mean()):.4f}; "
          f"the blend's own split there {float((np.asarray(fam)[P[rows][:, fam].argmax(1)] == y[rows])[infam].mean()):.4f}; {time.time() - t:.0f} s", flush=True)
'''


def build(tags):
    name = "ntl-readereval-" + "-".join(tags)
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    spec_tags = [t for t in tags if t in SPECIALISTS]
    tags = [t for t in tags if t in READERS]
    specs = [(READERS[t][0], READERS[t][1], READERS[t][3], READERS[t][4]) for t in tags]
    fam_specs = [(SPECIALISTS[t][0], SPECIALISTS[t][1], SPECIALISTS[t][3], SPECIALISTS[t][4]) for t in spec_tags]
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {name}\n\nexp096: Bi-Cluster readers {[s[0] for s in specs]} (stupidxie/ntl-v24-assets) on the fresh rows "
              f"and prompt groups of {SOURCE}. Private experiment."},
             code("%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")),
             code("%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")),
             code(FRESH.replace("__SEED__", str(SEED))),
             code(RUN.replace("__SPECS__", repr(specs)).replace("for name, ckpt, find, family in SPECIALISTS:",
                                                                 f"for name, ckpt, find, family in {fam_specs!r}:"))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": ["stupidxie/ntl-v24-assets", "kirderf/ntl-proxy-gens",
                                "lightningv08/ntl-olmo2-native24-final-inference-assets"]
            + (["stupidxie/ntl-v20-models"] if spec_tags or any("_v23_" in READERS[t][1] for t in tags) else []),
            "competition_sources": ["name-that-llm"],
            "kernel_sources": [SOURCE] + sorted({READERS[t][2] for t in tags if READERS[t][2].startswith("omerfarukmerey/")}),
            "model_sources": sorted({READERS[t][2] for t in tags if not READERS[t][2].startswith("omerfarukmerey/")} | {SPECIALISTS[t][2] for t in spec_tags}),
            "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4",
            "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells")


if __name__ == "__main__":
    build(sys.argv[1:] or ["mistral"])
