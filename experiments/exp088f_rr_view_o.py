"""exp088f: does exp087's RR (Flash and GLM-5.3 both read after the reconstructed request: +0.0025 replay, 4/4 splits,
same run) add to exp088's view O at 64 tokens? Same-run heads (ours -> ours), entropy-matched to B:
  B        PB-115 under prefix B (the deployed columns)
  B+O64    + Flash old prefix (exp051's run), first 64 tokens: 24 columns + the O - B contrasts of the diff features
  RR       PB-115 under prefix R (ntl-glmllpr-{flash,glm53})
  RR+O64   RR + the same view O columns, contrasts against R's Flash reading
  B+RR     PB-115 under B + RR's 115 columns (two extra passes at test time: an upper bound, not deployable)
Readouts as exp087.

    python experiments/exp088f_rr_view_o.py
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


def cols(scores, cut):
    return pd.DataFrame(X.features(scores, C.texts, cut))[C.names].to_numpy(np.float64)


def main():
    ids = C.ids
    MB, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    MR, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    fb = cols(P.load_prefix(GR / "dl_glmllp_flash/out", "flash", ids), B.CUT)
    fr = cols(P.load_prefix(GR / "dl_glmllpr_flash/out", "flash", ids), B.CUT)
    o = cols(Y.load(Y.D160, "flash", ids), 64)
    dj = [C.names.index(c) for c in X.HIS["diff_features"]]
    designs = {"B": MB, "B+O64": np.hstack([MB, o, o[:, dj] - fb[:, dj]]), "RR": MR,
               "RR+O64": np.hstack([MR, o, o[:, dj] - fr[:, dj]]), "B+RR": np.hstack([MB, MR])}
    for k, M in designs.items():
        assert np.isfinite(M).all(), k
    R87.evaluate(designs, temper=True)


if __name__ == "__main__":
    main()
