"""exp088: extra Flash prefixes as added columns, not replacements. exp087 found Flash under a reconstructed request
(prefix R) much worse than prefix B on its own (GLM-trio block BA 0.755 -> 0.703, replay -0.012 on 4/4 splits); the
request explains the opening of every model's text, not GLM's. As extra columns next to B, the gap between the two
readings (how much the request explains a text: lp(text | R) - lp(text | B)) is a style feature of its own, and the old
prefix (no user turn, the 512-cut ntl-glmll run) is a third view of the same text. Designs, all fitted and scored on
the same runs out of fold (ours -> ours):
  B       Flash B + GLM-5.3 B (the deployed PB-115 columns)
  B+R     + Flash R's 24 columns + the R - B contrasts of the diff features
  B+O     + Flash old prefix's 24 columns + the O - B contrasts
  B+OG    + Flash and GLM-5.3 old prefix (24 + 24)
  B+R+O   both extra Flash views
Readouts as exp087 (head 18-class BA, trio block BA, GLM pair AUC, queue-ramp replay over 4 splits, k2 / mix draws).

    python -I experiments/exp088_prefix_stack.py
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


def cols(scores):
    return pd.DataFrame(X.features(scores, C.texts, B.CUT))[C.names].to_numpy(np.float64)


def main():
    ids = C.ids
    base, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    fb = cols(P.load_prefix(GR / "dl_glmllp_flash/out", "flash", ids))
    fr = cols(P.load_prefix(GR / "dl_glmllpr_flash/out", "flash", ids))
    fo = cols(Y.load(Y.D512, "flash", ids))
    go = cols(Y.load(Y.D512, "glm53", ids))
    dj = [C.names.index(c) for c in X.HIS["diff_features"]]
    designs = {"B": base,
               "B+R": np.hstack([base, fr, fr[:, dj] - fb[:, dj]]),
               "B+O": np.hstack([base, fo, fo[:, dj] - fb[:, dj]]),
               "B+OG": np.hstack([base, fo, go]),
               "B+R+O": np.hstack([base, fr, fr[:, dj] - fb[:, dj], fo, fo[:, dj] - fb[:, dj]])}
    for k, M in designs.items():
        assert np.isfinite(M).all(), k
    R87.evaluate(designs)


if __name__ == "__main__":
    main()
