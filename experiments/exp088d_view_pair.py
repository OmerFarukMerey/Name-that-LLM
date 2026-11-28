"""exp088d: token-aligned contrasts between the two Flash readings. View O (exp088b/c) adds a second Flash reading's
aggregate columns; here also exp078's paired() block (31 per-token contrasts, the PB-115 pair block) between the
prefix-B Flash reading and view O over the first 64 tokens: where the user turn moved each token's probability. Free at
test time (both readings' per-token scores are already on disk). Cross-run as exp088b (fit: lumibee B + exp050 O,
scored: ours + exp051 O); B Flash per-token scores are identical across runs (exp088), so ours serve both sides.
    python experiments/exp088d_view_pair.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp051_glm_cut160 as Y  # noqa: E402
import exp079_lv724_clean as C  # noqa: E402
import exp087_prefix_r as R87  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

X, B, P = C.X, C.B, C.P
GR = C.R / "outputs" / "glm_runs"
LB = C.R / "outputs" / "pb115_lumibee"
K = 64


def main():
    ids = C.ids
    cols = lambda sc: pd.DataFrame(X.features(sc, C.texts, K))[C.names].to_numpy(np.float64)
    M_l, _ = C.lumi_design(LB)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    sb = P.load_prefix(GR / "dl_glmllp_flash/out", "flash", ids)
    fb = pd.DataFrame(X.features(sb, C.texts, B.CUT))[C.names].to_numpy(np.float64)
    dj = [C.names.index(c) for c in X.HIS["diff_features"]]
    so = {"fit": Y.load(Y.D512, "flash", ids), "sc": Y.load(Y.D160, "flash", ids)}
    view = {k: np.hstack([cols(v), cols(v)[:, dj] - fb[:, dj]]) for k, v in so.items()}
    pair = {k: np.asarray([B.paired(b[:K], o[:K]) for b, o in zip(sb, v)], dtype=np.float64) for k, v in so.items()}
    designs = {"B": (M_l, M_o),
               "B+O64": (np.hstack([M_l, view["fit"]]), np.hstack([M_o, view["sc"]])),
               "B+O64+P": (np.hstack([M_l, view["fit"], pair["fit"]]), np.hstack([M_o, view["sc"], pair["sc"]])),
               "B+P": (np.hstack([M_l, pair["fit"]]), np.hstack([M_o, pair["sc"]]))}
    for tag, (a, b) in designs.items():
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), tag
    R87.evaluate(designs, temper=True)


if __name__ == "__main__":
    main()
