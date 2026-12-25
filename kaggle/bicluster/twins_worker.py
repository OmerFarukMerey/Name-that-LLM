"""The topic-twin votes of the test passages (twins.py), in a process of their own: the index takes about 5 GB of memory.

    python twins_worker.py --query query.csv --index <folder of ntl-twins-index> --out twins.npz [--which trees|linear|both|family] [--model <folder>]
        [--ridge <weight> --ridge_top 120 --workers 4]

family: the choice inside a vendor's models from trees fitted for it (ntl-twins-model, its folder as --model; exp134i)

out: ids, z (rows x 18, log-odds per model, mean 0 in a row; label order in `labels`), closest (similarity of the nearest prompt)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import twins

T0 = time.time()
log = lambda *a: print(f"[twins {time.time() - T0:5.0f}s]", *a, flush=True)


def model_scores(folder, F, names, which, labels=None):
    m = np.load(folder + "/model.npz", allow_pickle=False)
    assert m["names"].astype(str).tolist() == list(names), "the model was fitted on other votes"
    out = []
    if which == "family":
        import lightgbm as lgb

        c = m["cols"]
        rows = np.concatenate([F.reshape(-1, F.shape[2]), np.tile(np.arange(18), len(F))[:, None]], 1).astype(np.float32)
        read = lambda f: lgb.Booster(model_file=f"{folder}/{f}.txt").predict(rows).reshape(-1, 18)
        return twins.combine(F[:, :, c] / m["sd"][c] @ m["w"], read("trees"), read("trees_family"), labels)
    if which in ("linear", "both"):
        c = m["cols"]
        out.append(F[:, :, c] / m["sd"][c] @ m["w"])
    if which in ("trees", "both"):
        import lightgbm as lgb

        rows = np.concatenate([F.reshape(-1, F.shape[2]), np.tile(np.arange(18), len(F))[:, None]], 1).astype(np.float32)
        out.append(lgb.Booster(model_file=folder + "/trees.txt").predict(rows).reshape(-1, 18))
    return np.mean([twins.centred(z) for z in out], 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--which", default="trees")
    p.add_argument("--model", default="")
    p.add_argument("--ridge", type=float, default=0.0)          # exp140: weight of the classifiers fitted per passage (twins_ridge.py), 0: without
    p.add_argument("--ridge_top", type=int, default=120)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    q = pd.read_csv(a.query, dtype={"id": str})
    q["text"] = q.text.fillna("").astype(str)
    x = twins.Index.load(a.index + "/index")
    log("index loaded:", len(x.label), "passages,", len(x.members), "prompts, views", list(x.mat))
    P = x.pairs(q.text)
    log("pairs", len(P["q"]))
    F, names = twins.features(P, len(q), x.labels)
    z = model_scores(a.model or a.index, F.astype(np.float32), names, a.which, x.labels)
    found = F[:, :, names.index("closest")][:, 0]
    if a.ridge:
        try:
            import twins_ridge

            del P
            r = twins_ridge.scores(x, q.text, top=a.ridge_top, workers=a.workers, log=log)
            assert r.shape == z.shape and np.isfinite(r).all()
            log("ridge done; its decisions differ from the votes' on", int((r.argmax(1) != z.argmax(1)).sum()), "of", len(q))
            z = z + a.ridge * r
        except Exception as e:  # noqa: BLE001
            log("RIDGE LEFT OUT, the votes stay:", repr(e)[:300])
    z[found <= 0] = 0.0                                          # a passage without any twin gets no vote
    assert np.isfinite(z).all() and z.shape == (len(q), 18)
    np.savez(a.out + ".tmp.npz", ids=q.id.to_numpy().astype("U"), z=z.astype(np.float32), closest=found.astype(np.float32), labels=np.array(x.labels))
    os.replace(a.out + ".tmp.npz", a.out)
    log("closest prompt: quantiles", np.quantile(found, [0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist(), "| spread of the votes", round(float(z.std()), 3))


if __name__ == "__main__":
    main()
