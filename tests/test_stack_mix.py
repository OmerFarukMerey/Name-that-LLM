"""The learned mix (kaggle/bicluster/stack_mix.py) against the features its weights are fitted on, and its fallbacks."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bicluster"))
import stack_mix as M  # noqa: E402

LABELS = ["claude-a", "claude-b", "gemini-a", "gemini-b", "gpt-a", "gpt-b", "gpt-c", "kimi-k3"]


def _data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    K = len(LABELS)
    LP = {"svc": rng.normal(size=(n, K)), "deb": rng.normal(size=(n, K))}
    BICL = {k: dict(plain=M.lsm(rng.normal(size=(n, K)) * 2), cent=M.lsm(rng.normal(size=(n, K))), multi=rng.random(n) < 0.7,
                    rows=np.ones(n, bool)) for k in ("bicl_x", "bicl_y")}
    BICL["bicl_y"]["rows"] = rng.random(n) < 0.6
    P = np.exp(M.lsm(rng.normal(size=(n, K))))
    return LP, BICL, P


def test_score_is_the_weighted_sum_of_centred_terms():
    LP, BICL, _ = _data()
    part = dict(name="p", scale=1.3, terms=[["svc", 0.4, {"gpt": 0.2}], ["bicl_x", 0.5, {}], ["bicl_x_cent", 0.1, {"claude": -0.05}]])
    s, has = M.score(part, LABELS, LP, BICL)
    want = np.zeros_like(s)
    for v, w, inside in ((LP["svc"], 0.4, {"gpt": [4, 5, 6]}), (BICL["bicl_x"]["plain"], 0.5, {}),
                         (BICL["bicl_x"]["cent"] * BICL["bicl_x"]["multi"][:, None], 0.1, {"claude": [0, 1]})):
        for i in range(len(v)):
            want[i] += w * (v[i] - v[i].mean())
            for f, idx in inside.items():
                want[i, idx] += {"gpt": 0.2, "claude": -0.05}[f] * (v[i, idx] - v[i, idx].mean())
    assert has.all() and np.abs(s - 1.3 * want).max() < 1e-10


def test_parts_are_used_in_order_and_the_rest_keeps_the_old_mix():
    LP, BICL, P = _data()
    full = dict(name="full", terms=[["svc", 0.4, {}], ["bicl_x", 0.5, {}], ["bicl_y", 0.7, {"gemini": 0.3}]])
    small = dict(name="small", terms=[["svc", 0.9, {}], ["bicl_x", 0.5, {}]])
    out = M.apply(P, LABELS, LP, BICL, [full, small], log=lambda *a: None)
    read = BICL["bicl_y"]["rows"]
    a, b = (np.exp(M.lsm(M.score(p, LABELS, LP, BICL)[0])) for p in (full, small))
    assert np.allclose(out[read], a[read]) and np.allclose(out[~read], b[~read])
    only = M.apply(P, LABELS, LP, BICL, [full], log=lambda *a: None)
    assert np.allclose(only[~read], P[~read])


def test_a_missing_member_leaves_the_part_out():
    LP, BICL, P = _data()
    part = dict(name="full", terms=[["svc", 0.4, {}], ["bicl_z_cent", 0.5, {}]])
    lines = []
    out = M.apply(P, LABELS, LP, BICL, [part], log=lambda *a: lines.append(" ".join(map(str, a))))
    assert np.allclose(out, P) and any("left out" in l for l in lines)
