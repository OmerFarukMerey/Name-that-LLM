"""Fork of the Code-tab top (mathleteutd's "Name That LLM | GLM Queue Ramp from Alpha 0.50", 0.730) with exp090's
B+RR head: the top of the GLM queue is read a second time by GLM-5.3-Flash and GLM-5.3 after the user request a
Qwen3-8B pass reconstructs from each text (exp087's prefix R), and those texts get a head fitted on both readings
(PB-115 under prefix B + the same 115 columns under prefix R, 230 columns). exp088f-h, same run: +0.0059 replay at the
full queue, +0.0050 with the B cover lowered to 0.30 and R on the top 20%; all 4 splits.

How the stage changes (everything else is the upstream's, byte for byte):
  - plan: R rows for the top k texts of the queue (k <= NTL_RR_FMAX of the test) take priority over B cover above
    NTL_RR_CMIN; both fit before the deadline by the stage's own cost model (1.1x, as the upstream plans B), plus
    the Qwen3-8B request pass. Too little time for 50 R texts: the upstream plan, unchanged.
  - Qwen3-8B (attached to the upstream already) writes one request per R text, in a subprocess with a time limit,
    with the prompt and decoding ntl-promptrec used for the train texts (kaggle/glmll/build_promptrec.py).
  - the R rows (id + '#r', same text) follow the B rows in the same Flash and GLM-5.3 passes, so each model loads
    once; the runner's user turn is the request + the 0.716's length instruction for those rows (a per-row patch
    of run_pipeline.py, inert without NTL_REC_ROWS). The runner's shrink keeps a prefix of its input, so a slow
    pass drops R rows before any B row.
  - head: rows read both ways get the B+RR head (train: the upstream's PB-115 features + our RR train runs,
    ntl-glmllpr-{flash,glm53}, at the stage's cut, in the dataset omerfarukmerey/ntl-rr-train, sha256-pinned),
    entropy-matched on those rows to PB-115; every other row keeps PB-115. Any failure on the R side (missing or
    changed train files included) leaves the upstream's PB-115 path.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_qrr.py [fmax] [cmin]
"""
import base64
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from build_ntl40 import meta, write
from build_qr730 import META, URL, load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "kaggle" / "glmll")]
import build_promptrec as PR  # noqa: E402

GR = ROOT / "outputs" / "glm_runs"
STAGE = "%%writefile /kaggle/working/prefix_variant_stage.py\n"
RR_DATASET = "omerfarukmerey/ntl-rr-train"
RR_DIR = HERE / "rr_train_ds"
RR_NAMES = ("flash_features.csv", "glm53_features.csv", "paired_token_features.csv")
PAYLOAD = "if not FAST_COMMIT:\n    # ---- ours, V1 setup and checks (docs/12_v1_verosimilitud_glm.md, fase 2) ----\n"
CUT = 160
USERS_LINE = "    users = [a.user_template.format(n_words=len(t.split())) for t in texts]\n"
USERS_RR = ("    _rows = os.environ.get('NTL_REC_ROWS')   # ours (exp090): per-row request prefixes (R rows of a merged pass)\n"
            "    _rec = json.load(open(_rows, encoding='utf-8')) if _rows else None\n"
            "    assert _rec is None or len(_rec) == len(texts), 'NTL_REC_ROWS must list every row'\n"
            "    users = [a.user_template.format(n_words=len(t.split())) if _rec is None else\n"
            "             _rec[i] + a.user_template.format(n_words=len(t.split())) for i, t in enumerate(texts)]\n")

RR_CODE = '''
# ---- ours (exp090): R rows (the request reconstructed by Qwen3-8B + the length instruction) on the top of the queue ----
RR_TRAIN = os.environ.get('NTL_RR_TRAIN', '')
RR_QWEN = os.environ.get('NTL_RR_QWEN', '')
RR_SCRIPT = os.environ.get('NTL_RR_SCRIPT', '')
RR_FMAX = float(os.environ.get('NTL_RR_FMAX', '0.20'))
RR_CMIN = float(os.environ.get('NTL_RR_CMIN', '0.25'))
RR_EXTRA = 40                        # rows a request adds to a text's R row, for planning (requests run 15-35 tokens)
RR_Q_FIXED, RR_Q_ROW = 240.0, 0.45   # Qwen3-8B on T4 x2: load + per text (ntl-promptrec: 2,699 texts in 1,065 s)


def plan_rr(a, frame, ids, order, rows_i, cum, left, save):
    """(n_b, R ids, their requests) when at least min_texts R rows fit with the B rows before the deadline, else
    None. R rows go to the top k of the queue (k <= RR_FMAX of the test) before B cover above RR_CMIN; the B cover
    then grows to what fits, at most max_cover. Runs the Qwen3-8B request pass."""
    if not (RR_TRAIN and RR_QWEN and RR_SCRIPT):
        return None
    try:
        n = len(ids)
        cum_r = np.cumsum(rows_i[order] + RR_EXTRA)
        c_min, c_max = min(int(RR_CMIN * n), n), min(int(a.max_cover * n), n)
        cost = lambda k, m: 1.1 * (a.fixed_s_flash + a.fixed_s_glm53 + (a.row_s_flash + a.row_s_glm53) * (
            cum[m - 1] + cum_r[k - 1]) + RR_Q_FIXED + RR_Q_ROW * k)
        k = np.arange(1, min(int(RR_FMAX * n), c_max) + 1)
        ok = cost(k, np.maximum(k, c_min)) <= left()
        n_r = int(k[ok].max()) if ok.any() else 0
        if n_r < a.min_texts:
            save(rr='off', rr_reason=f'only {n_r} R texts fit', left_s=left())
            return None
        m = np.arange(max(n_r, c_min), c_max + 1)
        n_b = int(m[cost(n_r, m) <= left()].max())
        r_ids = [ids[i] for i in order[:n_r]]
        query = Path(a.work) / 'v1_query_rr.csv'
        Path(a.work).mkdir(parents=True, exist_ok=True)
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        frame.iloc[order[:n_r]][['id', 'text']].to_csv(query, index=False)
        out = Path(a.work) / 'v1_rr_requests.json'
        q_est = RR_Q_FIXED + RR_Q_ROW * n_r
        t = time.monotonic()
        with open(Path(a.outdir) / 'rr_requests.txt', 'w') as log:
            code = subprocess.call([sys.executable, RR_SCRIPT, '--model', RR_QWEN, '--csv', str(query), '--out', str(out)],
                                   stdout=log, stderr=subprocess.STDOUT, timeout=2.0 * q_est)
        rec = json.loads(out.read_text(encoding='utf-8')) if code == 0 else {}
        if not all(isinstance(rec.get(i), str) and rec[i].strip(' .') for i in r_ids):
            save(rr=f'requests failed (exit {code})', rr_q_s=time.monotonic() - t, left_s=left())
            return 'fallback'
        save(rr='planned', rr_n=n_r, rr_n_b=n_b, rr_q_s=time.monotonic() - t, rr_q_est_s=q_est, left_s=left())
        return {'n_b': n_b, 'ids': r_ids, 'rec': {i: rec[i] for i in r_ids}}
    except Exception as e:
        print(f'RR plan failed, upstream plan: {e!r}', flush=True)
        save(rr=f'plan failed: {e!r}'[:200])
        return 'fallback'


def rr_matrix(d, spec, ids, feats=None, paired=None, suffix=''):
    """PB-115 columns of `ids` from a train dir (flash/glm53_features.csv + paired_token_features) or from the
    stage's test features (R rows carry the '#r' suffix in the paired table)."""
    if feats is None:
        feats = {t: pd.read_csv(Path(d) / f'{t}_features.csv', dtype={'id': str}).set_index('id').loc[ids]
                 for t in ('flash', 'glm53')}
        p = Path(d) / 'paired_token_features.parquet'
        paired = pd.read_parquet(p) if p.exists() else pd.read_csv(Path(d) / 'paired_token_features.csv',
                                                                   dtype={'id': str}).set_index('id')
    X54 = build_54_matrix(feats, ids, spec['features_54'], spec['diff_features'])
    X61 = paired.loc[[i + suffix for i in ids]][spec['features_61']].to_numpy(np.float64)
    return np.hstack([X54, X61])


def apply_rr(a, ll, m3, feats, feats_r, sel_ids, r_ids, labels):
    """ll / m3 with the rows of r_ids replaced by the B+RR head (PB-115 under B and under R, 230 columns, the PB-115
    head's settings), scaled on those rows to PB-115's mean entropy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    import v1_token_features as vtf
    spec = json.loads((Path(a.pb115_dir) / 'spec.json').read_text())
    tr = pd.read_csv(a.train_csv, dtype={'id': str})
    tr_ids = tr['id'].tolist()
    y = tr['model'].map({l: i for i, l in enumerate(labels)}).to_numpy(dtype=np.int64)
    X_tr = np.hstack([rr_matrix(a.pb115_dir, spec, tr_ids), rr_matrix(RR_TRAIN, spec, tr_ids)])
    p = vtf.extract_paired_score_features(Path(a.outdir) / 'flash_scores.npz', Path(a.outdir) / 'glm53_scores.npz')
    X_te = np.hstack([rr_matrix(None, spec, r_ids, feats, p), rr_matrix(None, spec, r_ids, feats_r, p, '#r')])
    assert X_tr.shape == (len(tr_ids), 230) and X_te.shape == (len(r_ids), 230)
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    sc = StandardScaler().fit(X_tr)
    A, Bm = sc.transform(X_tr), sc.transform(X_te)
    p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(A, y).predict_proba(Bm)
    p_gb = np.mean([lgb.LGBMClassifier(
        objective='multiclass', num_class=len(labels), n_estimators=220, learning_rate=0.03, num_leaves=15,
        min_child_samples=25, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=sd,
        verbose=-1, n_jobs=4).fit(A, y).predict_proba(Bm) for sd in (42, 1042, 2042)], 0)
    ll_r = np.log(np.clip(0.55 * p_lr + 0.45 * p_gb, 1e-8, 1.0))
    pos = {s: j for j, s in enumerate(sel_ids)}
    rows = np.array([pos[i] for i in r_ids])
    h = lambda L: float(-(np.exp(L) * L).sum(1).mean())
    h_ref = h(ll[rows])
    lo, hi = 0.05, 20.0
    for _ in range(60):   # entropy falls as the scale grows
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if h(log_softmax(mid * ll_r, 1)) > h_ref else (lo, mid)
    ll_r = log_softmax(np.sqrt(lo * hi) * ll_r, 1)
    agree = float((ll_r.argmax(1) == ll[rows].argmax(1)).mean())
    ll, m3 = ll.copy(), m3.copy()
    ll[rows] = ll_r
    m3[rows] = marginal_logodds(ll_r, labels)
    assert np.isfinite(ll).all() and np.isfinite(m3).all()
    return ll, m3, {'rr_scale': float(np.sqrt(lo * hi)), 'rr_h_ref': h_ref, 'rr_agree_pb115': agree}


def main():'''

PLAN = '''    n_sel = int(min(fits.sum(), int(a.max_cover * len(ids))))
    rr = plan_rr(a, frame, ids, order, rows_i, cum, left, save)   # ours (exp090)
    if rr == 'fallback':   # the request pass took time: the upstream plan on the time left now
        rr = None
        fits = 1.1 * (a.fixed_s_flash + a.fixed_s_glm53 + (a.row_s_flash + a.row_s_glm53) * cum) <= left()
        n_sel = int(min(fits.sum(), int(a.max_cover * len(ids))))
    elif rr is not None:
        n_sel = rr['n_b']
'''

GLM_FIT = '''        if tag == 'glm53':
            if rr:   # ours (exp090): R rows that do not fit GLM-5.3 go first (they follow every B row)
                cum_r = np.cumsum(rows_i[[ids.index(i) for i in rr['ids']]] + RR_EXTRA)
                k = int((1.1 * (a.fixed_s_glm53 + a.row_s_glm53 * (cum[n_sel - 1] + cum_r)) <= left()).sum())
                rr['ids'] = rr['ids'][:k]
                if k < a.min_texts:
                    save(rr=f'dropped before GLM-5.3 ({k} fit)', left_s=left())
                    rr = None
'''

QUERY = '''        frame.iloc[sel][['id', 'text']].to_csv(query, index=False)
        env_p = None
        if rr:   # ours (exp090): R rows after the B rows, the request before the length instruction
            qr = frame.set_index('id').loc[rr['ids'], ['text']].reset_index()
            qr['id'] = qr['id'] + '#r'
            pd.concat([frame.iloc[sel][['id', 'text']], qr], ignore_index=True).to_csv(query, index=False)
            recs = Path(a.work) / f'v1_rec_rows_{tag}.json'
            recs.write_text(json.dumps([''] * len(sel) + [rr['rec'][i] + ' ' for i in rr['ids']]), encoding='utf-8')
            env_p = dict(os.environ, NTL_REC_ROWS=str(recs))
'''

SHRINK = '''            done = set(pd.read_csv(Path(a.outdir) / f'{tag}_features.csv', dtype={'id': str}).id)
            if rr:   # ours (exp090): the R rows the pass kept (a prefix of them), then the B rows as upstream
                kept = [i for i in rr['ids'] if i + '#r' in done]
                done = {i for i in done if not i.endswith('#r')}
                rr['ids'] = kept if kept == rr['ids'][:len(kept)] and len(done) == n_sel else []
                if len(rr['ids']) < a.min_texts:
                    save(rr=f'{tag} kept {len(kept)} R rows', left_s=left())
                    rr = None
'''

FEATS = '''    feats_r = None
    if rr:   # ours (exp090)
        try:
            feats_r = {t: f.loc[[i + '#r' for i in rr['ids']]].set_axis(rr['ids']) for t, f in feats.items()}
        except KeyError as e:
            print(f'RR features missing, PB-115 alone: {e!r}', flush=True)
            rr = None
    for t, f in feats.items():
'''

HEAD = '''    else:
        ll = member_logp(model, feats, sel_ids)[:, [model['classes'].index(c) for c in labels]]
    if rr and feats_r is not None and member_mode.startswith('pb115'):   # ours (exp090)
        try:
            t_rr = time.monotonic()
            ll, ll_m3_override, rr_info = apply_rr(a, ll, ll_m3_override, feats, feats_r, sel_ids, rr['ids'], labels)
            member_mode += f' + RR ({len(rr["ids"])} texts, {time.monotonic() - t_rr:.1f}s)'
            save(rr='applied', rr_n=len(rr['ids']), **rr_info)
        except Exception as e:
            print(f'RR head failed, PB-115 alone: {e!r}', flush=True)
            save(rr=f'head failed: {e!r}'[:200])
'''

PATCHES = [
    ("\n\ndef main():", RR_CODE),
    ("    n_sel = int(min(fits.sum(), int(a.max_cover * len(ids))))\n", PLAN),
    ("        if tag == 'glm53':\n", GLM_FIT),
    ("        frame.iloc[sel][['id', 'text']].to_csv(query, index=False)\n", QUERY),
    ("            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)\n",
     "            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env_p)\n"),
    ("            done = set(pd.read_csv(Path(a.outdir) / f'{tag}_features.csv', dtype={'id': str}).id)\n", SHRINK),
    ("    for t, f in feats.items():\n", FEATS),
    ("    else:\n        ll = member_logp(model, feats, sel_ids)[:, [model['classes'].index(c) for c in labels]]\n", HEAD),
]

SETUP = '''# ---- ours (exp090): R rows on the top of the GLM queue (requests by Qwen3-8B, B+RR head) ----
import glob, hashlib, json, os
_rr_found = {{}}   # our RR train features (private dataset {dataset}), found by their sha256
for _n, _sha in {files}.items():
    for _p in sorted(glob.glob('/kaggle/input/**/{slug}/**/' + _n, recursive=True)):
        if hashlib.sha256(open(_p, 'rb').read()).hexdigest() == _sha:
            _rr_found[_n] = _p
            break
print('RR train files found:', len(_rr_found), '/ {nfiles}', flush=True)
if not FAST_COMMIT and V1_ENABLED:
    _rr = Path('/kaggle/temp/v1_rr_train'); _rr.mkdir(parents=True, exist_ok=True)
    for _n, _p in _rr_found.items():
        (_rr / _n).write_bytes(open(_p, 'rb').read())
    _rp = V1_DIR / 'run_pipeline.py'
    _src = _rp.read_text(encoding='utf-8')
    assert _src.count({users_line!r}) == 1, 'run_pipeline.py user-turn line changed'
    _rp.write_text(_src.replace({users_line!r}, {users_rr!r}), encoding='utf-8')
    Path('/kaggle/temp/v1_promptrec.py').write_text({promptrec!r}, encoding='utf-8')
    _q = sorted(p for p in glob.glob('/kaggle/input/**/qwen-3/**/8b/**/config.json', recursive=True)
                if json.load(open(p)).get('architectures') == ['Qwen3ForCausalLM'])
    _on = bool(_q) and len(_rr_found) == {nfiles}
    if _on:
        V1_ENV.update(NTL_RR_TRAIN=str(_rr), NTL_RR_QWEN=os.path.dirname(_q[0]), NTL_RR_SCRIPT='/kaggle/temp/v1_promptrec.py',
                      NTL_RR_FMAX='{fmax}', NTL_RR_CMIN='{cmin}')
    print('RR:', 'on' if _on else 'off (no Qwen3-8B or train files)', _q[:1], sorted(_rr_found), flush=True)
'''

PROMPTREC_MAIN = '''

if __name__ == '__main__':
    import argparse, json, time
    import pandas as pd
    ap = argparse.ArgumentParser()
    for k in ('--model', '--csv', '--out'):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    t = time.time()
    df = pd.read_csv(a.csv, dtype={'id': str})
    rec = reconstruct(a.model, df.text.fillna('').astype(str).tolist())
    json.dump(dict(zip(df.id, rec)), open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'{len(rec)} requests in {time.time() - t:.0f} s; e.g. {rec[:2]}', flush=True)
'''


def payload_file(name):
    """A file of the upstream's V1 payload (tar.gz in the setup cell; v1_token_features.py written apart)."""
    pay = [c for c in load()["cells"] if c["cell_type"] == "code" and c["source"].startswith(PAYLOAD)][0]["source"]
    if name == "v1_token_features.py":
        return base64.b64decode(re.search(r"\(V1_DIR / 'v1_token_features.py'\).write_bytes\(base64.b64decode\('([^']+)'\)\)",
                                          pay).group(1))
    tar = tarfile.open(fileobj=io.BytesIO(base64.b64decode(re.search(r'V1_PAYLOAD = "([^"]+)"', pay).group(1))), mode="r:gz")
    return tar.extractfile(name).read()


def rr_train(cut=CUT):
    """Our RR train runs (ntl-glmllpr-{flash,glm53}, cut 512) as the stage reads its test rows: the 24 per-model
    columns at the first `cut` tokens (exp050's copy of features.py) and the 61 paired columns from the payload's own
    v1_token_features.py on the scores cut at `cut`."""
    sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
    import exp050_glm_ll_head as X
    import exp065_user_prefix as P
    from ntl.data import load_train
    import importlib.util
    import tempfile
    tr = load_train()
    ids, texts = tr.id.astype(str).tolist(), tr.text.fillna("").astype(str).tolist()
    names = [c for c in pd.read_csv(ROOT / "outputs/pb115_lumibee/flash_features.csv", nrows=1).columns if c != "id"]
    out, sc = {}, {}
    for t in ("flash", "glm53"):
        sc[t] = [s[:cut] for s in P.load_prefix(GR / f"dl_glmllpr_{t}/out", t, ids)]
        f = pd.DataFrame(X.features(sc[t], texts, cut))[names]
        f.insert(0, "id", ids)
        assert f.shape == (2699, 25) and np.isfinite(f.iloc[:, 1:].to_numpy()).all()
        out[f"{t}_features.csv"] = f
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "vtf.py").write_bytes(payload_file("v1_token_features.py"))
        spec = importlib.util.spec_from_file_location("vtf_payload", Path(d) / "vtf.py")
        vtf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vtf)
        for t in ("flash", "glm53"):
            off = np.zeros(len(ids) + 1, np.int64)
            off[1:] = np.cumsum([len(s) for s in sc[t]])
            np.savez(Path(d) / f"{t}.npz", ids=np.asarray(ids, dtype="U"), offsets=off, scores=np.concatenate(sc[t]))
        p = vtf.extract_paired_score_features(Path(d) / "flash.npz", Path(d) / "glm53.npz")
    f61 = json.loads((ROOT / "outputs/pb115_lumibee/spec.json").read_text())["features_61"]
    p = p.loc[ids][f61]
    assert p.shape == (2699, 61) and np.isfinite(p.to_numpy()).all()
    out["paired_token_features.csv"] = p.rename_axis("id").reset_index()
    return out


def rr_files():
    """The RR train CSVs as shipped (bytes by name); written once to RR_DIR for the private dataset, then read back
    from there, so the notebook's sha256 values are the uploaded files'."""
    if not all((RR_DIR / n).is_file() for n in RR_NAMES):
        RR_DIR.mkdir(parents=True, exist_ok=True)
        for n, df in rr_train().items():
            (RR_DIR / n).write_bytes(df.to_csv(index=False, float_format="%.9g").encode())
        (RR_DIR / "dataset-metadata.json").write_text(json.dumps(
            {"title": RR_DATASET.split("/")[1], "id": RR_DATASET, "licenses": [{"name": "CC0-1.0"}]}, indent=2) + "\n")
    return {n: (RR_DIR / n).read_bytes() for n in RR_NAMES}


def fork(nb, name, fmax, cmin):
    cells = [dict(c) for c in nb["cells"]]
    st = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(STAGE)]
    pl = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(PAYLOAD)]
    assert len(st) == 1 and len(pl) == 1 and pl[0] > st[0], (st, pl)
    s = cells[st[0]]["source"]
    for a, b in PATCHES:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    cells[st[0]] = dict(cells[st[0]], source=s)
    assert payload_file("run_pipeline.py").decode().count(USERS_LINE) == 1
    files = {n: hashlib.sha256(raw).hexdigest() for n, raw in rr_files().items()}
    setup = SETUP.format(files=repr(files), dataset=RR_DATASET, slug=RR_DATASET.split("/")[1], nfiles=len(files),
                         users_line=USERS_LINE, users_rr=USERS_RR,
                         promptrec=PR.PROMPTREC.format(ask=PR.ASK) + PROMPTREC_MAIN, fmax=fmax, cmin=cmin)
    cells.insert(pl[0] + 1, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": setup})
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nmathleteutd's public [GLM Queue Ramp from Alpha 0.50]({URL}) with exp090's B+RR head: the top "
            f"of the GLM queue (up to {fmax:.0%} of the test, B cover at least {cmin:.0%}) is read a second time after "
            "the user request Qwen3-8B reconstructs from each text, and those texts get a head fitted on both "
            "readings; the upstream's path whenever that does not fit or fails. Private."}
    return dict(nb, cells=[head] + cells)


def build(name, fmax, cmin):
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    assert "qwen-lm/qwen-3/Transformers/8b/1" in m["model_sources"]
    m["dataset_sources"].append(RR_DATASET)
    write(name, fork(load(), name, fmax, cmin), m)


if __name__ == "__main__":
    fmax = float(sys.argv[1]) if len(sys.argv) > 1 else 0.20
    cmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    build(f"ntl-qrr{round(100 * fmax)}c{round(100 * cmin)}", fmax, cmin)
