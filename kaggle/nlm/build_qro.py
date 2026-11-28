"""Fork of the Code-tab top (mathleteutd's "Name That LLM | GLM Queue Ramp from Alpha 0.50", 0.730) with exp088's
view O: after the stage's GLM-5.3 pass, a third pass reads the same selected texts with GLM-5.3-Flash again under the
stage's own prefix (Reasoning Effort: Max, no user turn), first VO_CUT tokens, and the PB-115 head is fitted with that
reading's 24 columns plus its diff-feature contrasts against the prefix-B Flash reading (145 columns instead of 115).
exp088 / exp088b: +0.0026 replay over 4 splits on one run, and it held fitted on one run and scored on another. The pass
runs only if it fits before the stage's deadline (1.25x its cost-model estimate); if it is skipped or fails, the head is
PB-115 alone, exactly as upstream. Train features of view O: ntl-glmllpo-flash (the deployed binary and runner, cut 160),
shipped inside the notebook. Every other cell is the upstream's, byte for byte.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_qro.py [cut]
"""
import base64
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from build_ntl40 import meta, write
from build_qr730 import META, URL, load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PO = ROOT / "outputs" / "glm_runs" / "dl_glmllpo_flash" / "out"
STAGE = "%%writefile /kaggle/working/prefix_variant_stage.py\n"
PAYLOAD = "if not FAST_COMMIT:\n    # ---- ours, V1 setup and checks (docs/12_v1_verosimilitud_glm.md, fase 2) ----\n"

VIEW_O = '''
# ---- ours (exp088): view O, a second GLM-5.3-Flash reading of the selected texts ----
VO_CUT = int(os.environ.get('NTL_VO_CUT', '0'))
VO_TRAIN = os.environ.get('NTL_VO_TRAIN', '')


def view_o(a, frame, sel, sel_ids, tpc, left, save):
    """Flash again on the selected texts under the stage's own prefix (no user turn), first VO_CUT tokens. Returns
    their features indexed by id, or None when it would not fit before the deadline or fails (PB-115 alone then)."""
    if not VO_CUT or not VO_TRAIN:
        return None
    try:
        rows = np.minimum(frame.text.str.len().to_numpy()[sel] * tpc * 1.05, VO_CUT) + 13
        est = a.fixed_s_flash + a.row_s_flash * float(rows.sum())
        if 1.25 * est > left():
            save(view_o='skipped', view_o_est_s=est, left_s=left())
            return None
        query = Path(a.work) / 'v1_query_flasho.csv'
        frame.iloc[sel][['id', 'text']].to_csv(query, index=False)
        cmd = [sys.executable, a.pipeline, '--bin', a.bin, '--segs', a.flash_segs, '--csv', str(query), '--out', a.outdir,
               '--tag', 'flasho', '--work', str(Path(a.work) / 'state_o'), '--seq-batch', str(a.seq_batch),
               '--state-dtype', 'auto', '--max-text-tokens', str(VO_CUT), '--prefix', PREFIX,
               '--budget-s', f'{min(left(), 2.0 * est):.0f}']   # a pass twice its estimate is stopped
        if a.ubatch_div > 1:
            cmd += ['--ubatch-div', str(a.ubatch_div)]
        t = time.monotonic()
        with open(Path(a.outdir) / 'flasho_pipeline.txt', 'w') as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        f = pd.read_csv(Path(a.outdir) / 'flasho_features.csv', dtype={'id': str}).set_index('id') if code == 0 else None
        if f is None or not set(sel_ids) <= set(f.index):
            save(view_o=f'failed (exit {code})', view_o_s=time.monotonic() - t, left_s=left())
            return None
        save(view_o='done', view_o_s=time.monotonic() - t, view_o_est_s=est, left_s=left())
        return f.loc[sel_ids]
    except Exception as e:
        print(f'view O failed, PB-115 alone: {e!r}', flush=True)
        return None


def main():'''

COLS_O = '''    assert np.isfinite(X_te).all() and X_te.shape == (len(sel_ids), 115)
    if feats_o is not None:   # ours (exp088): + view O's 24 columns and its diff contrasts against B's Flash reading
        try:
            o_tr = pd.read_csv(VO_TRAIN, dtype={'id': str}).set_index('id').loc[tr_ids]
            o_cols, diff = list(o_tr.columns), list(spec['diff_features'])
            ox = lambda o, fb: np.hstack([o[o_cols].to_numpy(np.float64),
                                          o[diff].to_numpy(np.float64) - fb[diff].to_numpy(np.float64)])
            A_tr, A_te = ox(o_tr, tr_feats['flash']), ox(feats_o.loc[sel_ids], feats_te['flash'].loc[sel_ids])
            assert len(o_cols) == 24 and np.isfinite(A_tr).all() and np.isfinite(A_te).all()
            X_tr, X_te = np.hstack([X_tr, A_tr]), np.hstack([X_te, A_te])
            print('PB-115 + view O:', X_tr.shape, X_te.shape, flush=True)
        except Exception as e:
            print(f'view O columns failed, PB-115 alone: {e!r}', flush=True)
'''

PATCHES = [
    ("\n\ndef main():", VIEW_O),
    ("def fit_and_predict_pb115(pb115_dir, train_csv, feats_te, sel_ids, flash_npz, glm53_npz, labels):",
     "def fit_and_predict_pb115(pb115_dir, train_csv, feats_te, sel_ids, flash_npz, glm53_npz, labels, feats_o=None):"),
    ("    assert np.isfinite(X_te).all() and X_te.shape == (len(sel_ids), 115)\n", COLS_O),
    ("    feats = {t: pd.read_csv(Path(a.outdir) / f'{t}_features.csv', dtype={'id': str}).set_index('id')\n",
     "    feats_o = view_o(a, frame, sel, sel_ids, tpc, left, save)   # ours (exp088)\n"
     "    feats = {t: pd.read_csv(Path(a.outdir) / f'{t}_features.csv', dtype={'id': str}).set_index('id')\n"),
    ("                Path(a.outdir) / 'flash_scores.npz', Path(a.outdir) / 'glm53_scores.npz', labels,\n",
     "                Path(a.outdir) / 'flash_scores.npz', Path(a.outdir) / 'glm53_scores.npz', labels, feats_o=feats_o,\n"),
    ("            member_mode = f'pb115_lr_lgb_direct3 ({time.monotonic() - t_pb:.1f}s)'\n",
     "            member_mode = f'pb115_lr_lgb_direct3 ({time.monotonic() - t_pb:.1f}s)' + (\n"
     "                ' + view O' if feats_o is not None else '')\n"),
]

SETUP = '''if not FAST_COMMIT and V1_ENABLED:
    # ---- ours (exp088): view O's train features (ntl-glmllpo-flash: GLM-5.3-Flash under the stage's own prefix,
    # this binary and runner, first {cut} tokens of every train text), for the stage's third pass ----
    import gzip
    _vo = Path('/kaggle/temp/v1_view_o_train.csv')
    _vo.write_bytes(gzip.decompress(base64.b64decode("{b64}")))
    assert hashlib.sha256(_vo.read_bytes()).hexdigest() == "{sha}"
    V1_ENV['NTL_VO_CUT'], V1_ENV['NTL_VO_TRAIN'] = '{cut}', str(_vo)
    print('view O: train features', pd.read_csv(_vo).shape, 'cut', {cut}, flush=True)
'''


def train_view(cut):
    """id + the 24 feature columns of every train text, first `cut` tokens of the ntl-glmllpo-flash reading."""
    f = pd.read_csv(PO / "flash_features.csv", dtype={"id": str})
    if cut != 160:
        sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
        import exp050_glm_ll_head as X
        import exp065_user_prefix as P
        from ntl.data import load_train
        tr = load_train()
        ids, texts = tr.id.astype(str).tolist(), tr.text.fillna("").astype(str).tolist()
        sc = P.load_prefix(PO, "flash", ids)
        g = pd.DataFrame(X.features(sc, texts, cut))
        f = pd.concat([pd.Series(ids, name="id"), g[[c for c in f.columns if c != "id"]]], axis=1)
    assert f.shape == (2699, 25) and np.isfinite(f.iloc[:, 1:].to_numpy()).all()
    return f


def fork(nb, name, cut):
    cells = [dict(c) for c in nb["cells"]]
    st = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(STAGE)]
    pl = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(PAYLOAD)]
    assert len(st) == 1 and len(pl) == 1 and pl[0] > st[0], (st, pl)
    s = cells[st[0]]["source"]
    for a, b in PATCHES:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    cells[st[0]] = dict(cells[st[0]], source=s)
    buf = io.StringIO()
    train_view(cut).to_csv(buf, index=False, float_format="%.9g")
    raw = buf.getvalue().encode()
    setup = SETUP.format(cut=cut, b64=base64.b64encode(gzip.compress(raw, mtime=0)).decode(),
                         sha=hashlib.sha256(raw).hexdigest())
    cells.insert(pl[0] + 1, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": setup})
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nmathleteutd's public [GLM Queue Ramp from Alpha 0.50]({URL}) with exp088's view O: a third "
            f"GLM stage pass reads the selected texts with GLM-5.3-Flash under the stage's own prefix (first {cut} "
            "tokens) and the PB-115 head gets that reading's columns; skipped when it would not fit. Private."}
    return dict(nb, cells=[head] + cells)


def build(name, cut):
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    write(name, fork(load(), name, cut), m)


if __name__ == "__main__":
    cut = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    build(f"ntl-qro{cut}", cut)
