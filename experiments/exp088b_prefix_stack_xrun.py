"""exp088b: does exp088's extra old-prefix view survive a new GLM run? The hidden test is always a fresh run, so the
heads are fitted on one run and scored on another, as deployed (exp079's lumi -> ours):
  fitted on  lumibee's prefix-B run (outputs/pb115_lumibee) + the old-prefix run of exp050 (512 cut)
  scored on  our prefix-B run (ntl-glmllp)                  + the old-prefix run of exp051 (160 cut, its own decode)
The extra view is cut at 160 / 64 / 32 tokens (a test-time second pass over the openings only would cost ~40% / 25%
of a full Flash pass):
  B        PB-115 (115 columns)
  B+Ok     + Flash old prefix's 24 columns and the O - B diff contrasts, first k tokens
  B+OGk    + Flash and GLM-5.3 old prefix (24 + 24), first k tokens
  nulls    B+dup: B's own 24 Flash columns again (more columns, no new reading); B+perm160: B+O160 with the extra
           view's rows permuted (columns that carry nothing about the text)
Readouts as exp087.

    python experiments/exp088b_prefix_stack_xrun.py [temper] [reverse]
temper: heads at B's mean entropy (exp088c); reverse: fitted on the scored side and scored on the fitting side (exp088e)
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


def cols(scores, cut):
    return pd.DataFrame(X.features(scores, C.texts, cut))[C.names].to_numpy(np.float64)


def main():
    ids = C.ids
    M_l, _ = C.lumi_design(LB)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    # the B Flash columns the contrasts are taken against: lumibee's own csv (fitting side), ours (scored side)
    lf = pd.read_csv(LB / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids][C.names].to_numpy(np.float64)
    of = cols(P.load_prefix(GR / "dl_glmllp_flash/out", "flash", ids), B.CUT)
    dj = [C.names.index(c) for c in X.HIS["diff_features"]]
    old = {side: {t: Y.load(d, t, ids) for t in ("flash", "glm53")} for side, d in (("fit", Y.D512), ("sc", Y.D160))}
    designs = {"B": (M_l, M_o), "B+dup": (np.hstack([M_l, lf]), np.hstack([M_o, of]))}
    perm = np.random.default_rng(88).permutation(len(ids))
    for k in (160, 64, 32):
        o = {side: {t: cols(v, k) for t, v in old[side].items()} for side in old}
        designs[f"B+O{k}"] = (np.hstack([M_l, o["fit"]["flash"], o["fit"]["flash"][:, dj] - lf[:, dj]]),
                              np.hstack([M_o, o["sc"]["flash"], o["sc"]["flash"][:, dj] - of[:, dj]]))
        designs[f"B+OG{k}"] = (np.hstack([M_l, o["fit"]["flash"], o["fit"]["glm53"]]),
                               np.hstack([M_o, o["sc"]["flash"], o["sc"]["glm53"]]))
        if k == 160:
            designs["B+perm160"] = tuple(np.hstack([M[:, :M_l.shape[1]], M[perm, M_l.shape[1]:]])
                                         for M in designs["B+O160"])
    for tag, (a, b) in designs.items():
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), tag
    if "reverse" in sys.argv[1:]:
        designs = {tag: (b, a) for tag, (a, b) in designs.items()}
    R87.evaluate(designs, temper="temper" in sys.argv[1:])


if __name__ == "__main__":
    main()
