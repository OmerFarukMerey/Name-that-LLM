"""exp125: for every prompt of the pool, the prompts most like it (for near-twin mates in the training clusters).

TF-IDF of the passages (words without stop words), averaged per prompt; the ten closest other prompts by cosine.

    python kaggle/bicluster/build_near.py            -> ntl-pool-near (CPU kernel, private): near_prompts.npz
    python kaggle/bicluster/build_near.py local <pool.parquet> <adisak parquet> <barney csv> <out.npz>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

CORE = r'''import sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from pool_keys import prompt_keys


def near_prompts(pool_file, regroup, out, exclude=("kirderf/", "coltondowning/"), k=10, chunk=1500):
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
    pool = pd.read_parquet(pool_file)
    pool = pool[~pool.source_dataset.str.startswith(tuple(exclude))]
    pool = pool[pool.text.str.split().str.len().between(30, 300)].reset_index(drop=True)
    key, single = prompt_keys(pool, regroup, log)
    pool, key = pool[~single].reset_index(drop=True), key[~single]
    names, g = np.unique(key, return_inverse=True)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.02, max_features=150000, dtype=np.float32).fit_transform(pool.text)
    G = sp.csr_matrix((np.ones(len(g), np.float32), (g, np.arange(len(g)))), shape=(len(names), len(g)))
    C = (G @ X).tocsr()
    # the 60 heaviest words of a prompt carry its topic; the rest only slows the products down
    for i in range(C.shape[0]):
        a, b = C.indptr[i], C.indptr[i + 1]
        if b - a > 60:
            d = C.data[a:b]
            d[d < np.partition(d, -60)[-60]] = 0
    C.eliminate_zeros()
    C = sp.diags(1 / np.maximum(np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()), 1e-9)).astype(np.float32) @ C
    C, T = C.tocsr(), C.T.tocsr()
    log(f"{len(pool)} passages, {len(names)} prompts, {C.nnz / C.shape[0]:.0f} words per prompt")
    idx, sim = np.full((len(names), k), -1, np.int32), np.zeros((len(names), k), np.float32)
    for s in range(0, len(names), chunk):
        D = (C[s:s + chunk] @ T).toarray()
        D[np.arange(len(D)), np.arange(s, s + len(D))] = 0
        top = np.argpartition(-D, k, 1)[:, :k]
        v = np.take_along_axis(D, top, 1)
        o = np.argsort(-v, 1)
        idx[s:s + chunk], sim[s:s + chunk] = np.take_along_axis(top, o, 1), np.take_along_axis(v, o, 1)
    idx[sim <= 0] = -1
    np.savez_compressed(out, keys=names.astype("U"), neighbours=idx, sim=sim)
    log("closest prompt, similarity quantiles 10/25/50/75/90%:", np.quantile(sim[:, 0], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
        "| share with a neighbour above 0.2/0.3/0.4/0.5:", [(round(float((sim[:, 0] > t).mean()), 3)) for t in (0.2, 0.3, 0.4, 0.5)])
    return pool, g, names, idx, sim
'''


def kernel():
    sys.path.insert(0, str(HERE.parent / "nlm"))
    from build_tpu_reader import ADISAK, BARNEY

    name = "ntl-pool-near"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = CORE + f'''

import glob
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
near_prompts(find("clean_pool_v1.parquet"), {{"{ADISAK}": find("name_that_llm_generated_passages.parquet"), "{BARNEY}": find("passages.csv", "five-models")}}, "/kaggle/working/near_prompts.npz")
print("DONE")
'''
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp125: near-twin prompts of the public pool. Private."},
                    code("%%writefile pool_keys.py\n" + (HERE / "pool_keys.py").read_text(encoding="utf-8")), code(run)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "keywords": [], "dataset_sources": ["oporstone/ntl-clean-pool-v1", ADISAK, BARNEY],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name)


if __name__ == "__main__":
    if sys.argv[1:2] == ["local"]:
        sys.path.insert(0, str(HERE))
        ns = {}
        exec(CORE, ns)
        from build_tpu_reader import ADISAK, BARNEY

        pool, g, names, idx, sim = ns["near_prompts"](sys.argv[2], {ADISAK: sys.argv[3], BARNEY: sys.argv[4]}, sys.argv[5])
        import numpy as np

        rng, first = np.random.default_rng(0), {}
        for i, v in enumerate(g):
            first.setdefault(int(v), i)
        for lo, hi in ((0.15, 0.2), (0.2, 0.25), (0.25, 0.3), (0.3, 0.4), (0.4, 0.55), (0.55, 0.9)):
            c = np.flatnonzero((sim[:, 0] >= lo) & (sim[:, 0] < hi))
            print(f"-- similarity {lo}-{hi}: {len(c)} prompts")
            for a in rng.choice(c, min(3, len(c)), replace=False):
                print(f"   {sim[a, 0]:.2f} | {pool.text[first[a]][:120]!r} | {pool.text[first[int(idx[a, 0])]][:120]!r}")
    else:
        kernel()
