"""Fork of ranjeet258's public 0.720 (Name That LLM | Sibling Odds, version 1) with a Kimi-K3 likelihood stage (exp076,
k3_src/k3_stage.py) after the V1 GLM stage. Changes to the upstream code cells:
  - GSQ off (--gsq_share 0: the Qwen3.8-27B GSQ pass, ~55 min, is skipped; GSQ at 3% is not a lever, the 0.689 code
    scored 0.689-0.693 with and without it);
  - V1 reads at most K3_V1_MAX_COVER (0.20) of the test: the scored 0.720 read ~18% (its pessimistic cost constants on
    ~2.1 h); without the cap, GSQ's time would go to more GLM cover instead of K3;
  - two cells before the V1 stage (k3_stage.py; the K3 settings and the head's train matrix, base64) and two after it
    (the K3 stage, scoring rerun only; its smoke test, commit only).
The K3 stage takes only the time V1 leaves before K3_END_H (8.75 h), scores at most K3_N_MAX passages, updates
FINAL_LOGITS, V1's prefix votes and the submission on its rows consistently (the apex cell then runs as upstream), and
on any failure leaves the three files as they were.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_k3so.py <ntl-segrun sha256> [fixed_s=..] [text_s=..] ...
"""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = HERE / "upstream_ranjeet_sibodds_v1.ipynb"
UPSTREAM_SHA = "cbc0e9895c52069b"
META = HERE / "upstream_ranjeet_sibodds_v1.meta.json"
URL = "https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds"
MODULE = HERE / "k3_src" / "k3_stage.py"
HEAD = ROOT / "outputs" / "exp076" / "k3_head_train.npz"
SEGS = ["xerneas/kimik3-q1-ntl-segs-a", "xerneas/kimik3-q1-ntl-segs-b", "xerneas/kimik3-q1-ntl-segs-c"]
K3BIN = "omerfarukmerey/ntl-k3bin"
V1_RUN = "# ---- ours, V1 stage: likelihood of the test, blended into the S10 log-probs ----\n"
V1_PREFETCH = "    _cmd += ['--prefetch'] if V1_PREFETCH else []\n"
V1_CAP = "    _cmd += ['--max-cover', repr(K3_V1_MAX_COVER)]   # ours (exp076): V1 at most this share; K3 takes the rest\n"
GSQ_OLD, GSQ_NEW = "'--gsq_share', '0.03'", "'--gsq_share', '0'"

# timings: ntl-k3check (64 texts, 160 tokens) and teddybrown414's two train chunks; filled in by build(**costs)
COSTS = dict(fixed_s=1800.0, text_s=9.5, q4b_s=240.0, q38_s=1500.0)

STAGE = r'''# ---- ours (exp076): Kimi-K3 likelihood stage, after the V1 GLM stage ----
# V1 reads at most K3_V1_MAX_COVER of the test (the scored 0.720's V1 read ~18% with GSQ on and planned with pessimistic
# costs); with GSQ off it ends early and this stage takes the time left before K3_END_H. On the rows the stack leans
# kimi-k3 on (P > K3_T_MIN) outside V1's queue (top 30% by GLM mass) and not read by V1, most kimi first: Kimi-K3
# (xerneas' UD-Q1_0 segments, our ntl-k3bin build of ntl-segrun) and Qwen3-4B-Base [+ Qwen3.8-27B NF4 if there is time]
# likelihoods -> an 18-class head (LR + HistGBM, fitted here on teddybrown414's train scores) -> zl + W / T' ll on those
# rows of FINAL_LOGITS, of V1's prefix votes and of the submission; the apex cell then runs as upstream. Any failure
# leaves the three files untouched.
K3_REPORT = {{}}


def _k3_bin():
    hits = [p for p in glob.glob('/kaggle/input/**/ntl-k3bin/**/ntl-segrun', recursive=True)
            if hashlib.sha256(open(p, 'rb').read()).hexdigest() == K3_BIN_SHA]
    assert hits, 'K3: no ntl-segrun with our build sha256'
    dst = '/kaggle/temp/k3-bin'
    if not os.path.exists(dst):
        shutil.copytree(os.path.dirname(hits[0]), dst)   # input mounts may drop the executable bit
        os.chmod(dst + '/ntl-segrun', 0o755)
    return dst


if K3_ENABLED and not FAST_COMMIT:
    _k3_t0 = time.time()
    try:
        import k3_stage
        with np.load(FINAL_LOGITS, allow_pickle=False) as _z:
            _k3_ids = _z['ids'].astype(str)
            _k3_zlab = _z['labels'].astype(str).tolist()
            _k3_raw = np.asarray(_z['logits'], dtype=np.float64)
        _k3_labels = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
        _k3_perm = [_k3_zlab.index(l) for l in _k3_labels]
        _k3_zl = k3_stage.log_softmax(_k3_raw[:, _k3_perm])
        _k3_test = pd.read_csv(V1_TEST_CSV, dtype={{'id': str}})
        assert _k3_test.id.tolist() == _k3_ids.tolist()
        _k3_texts = _k3_test.text.fillna('').astype(str).tolist()
        _k3_h0 = json.loads((V1_DIR / 'll_model.json').read_text())['entropy_ref']
        _k3_rep = V1_OUT / 'report.json'
        _k3_v1 = json.loads(_k3_rep.read_text()).get('status') if _k3_rep.exists() else None
        _k3_votes = None
        if _k3_v1 == 'applied':
            with np.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v:
                assert _v['ids'].astype(str).tolist() == _k3_ids.tolist()
                assert _v['labels'].astype(str).tolist() == _k3_zlab
                _k3_votes = np.asarray(_v['logits'], dtype=np.float64)
        _k3_cand = k3_stage.candidates(_k3_zl, _k3_labels, K3_T_MIN)
        if _k3_votes is not None:   # a row V1 read carries its likelihood: leave it to V1
            _k3_zf = k3_stage.log_softmax(_k3_raw)
            _k3_cand = _k3_cand[np.abs(_k3_votes[_k3_cand] - _k3_zf[_k3_cand]).max(1) < 1e-9]
        _k3_end = NB_T0 + K3_END_H * 3600
        _k3_budget = _k3_end - time.time() - K3_Q4B_S - 120
        _k3_disk = int(0.8 * shutil.disk_usage('/kaggle/temp').free / (2 * (k3_stage.CUT + 40) * 7168 * 9 * 4))
        _k3_n = int(min(len(_k3_cand), K3_N_MAX, _k3_disk, max(0.0, (_k3_budget - K3_FIXED_S) / K3_TEXT_S)))
        K3_REPORT.update(start_h=round((_k3_t0 - NB_T0) / 3600, 3), v1=_k3_v1, budget_s=round(_k3_budget),
                         candidates=len(_k3_cand), disk_n=_k3_disk, n=_k3_n)
        print('K3 plan:', K3_REPORT, flush=True)
        if _k3_n < K3_N_MIN:
            raise RuntimeError(f'K3: {{_k3_n}} texts fit, fewer than {{K3_N_MIN}}')
        _k3_sel = _k3_cand[:_k3_n]
        _k3_sel_texts = [_k3_texts[i] for i in _k3_sel]
        json.dump(_k3_sel_texts, open('/kaggle/temp/k3-texts.json', 'w'))
        _k3_cmd = lambda what, out, *extra: [sys.executable, 'k3_stage.py', what, '--texts', '/kaggle/temp/k3-texts.json',
                                             '--out', out, *extra]
        _k3_deadline = _k3_end - K3_Q4B_S - 60
        _r = subprocess.run(_k3_cmd('k3', '/kaggle/temp/k3.npz', '--bin', _k3_bin(), '--work', '/kaggle/temp/k3-work',
                                    '--deadline', repr(_k3_deadline)), timeout=max(60.0, _k3_deadline + 120 - time.time()))
        assert _r.returncode == 0, f'K3 scoring exit code {{_r.returncode}}'
        K3_REPORT['k3_s'] = round(time.time() - _k3_t0)
        _r = subprocess.run(_k3_cmd('q4b', '/kaggle/temp/k3-q4b.npz', '--model', model_dir('/qwen-3/', '/4b-base/')),
                            timeout=max(60.0, _k3_end - time.time()))
        assert _r.returncode == 0, f'Qwen3-4B scoring exit code {{_r.returncode}}'
        _k3_f38 = None
        if time.time() + K3_Q38_S < _k3_end:
            try:
                _k3_root = next(p for p in glob.glob('/kaggle/input/**/name-that-llm-artifacts', recursive=True)
                                if os.path.isdir(p + '/qwen38-27b-nf4'))
                subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q',
                                '--disable-pip-version-check', '--target', '/kaggle/temp/k3-q38py',
                                *sorted(glob.glob(_k3_root + '/qwen38-offline-linux/*.whl'))], check=True)
                _r = subprocess.run(_k3_cmd('q38', '/kaggle/temp/k3-q38.npz', '--model', _k3_root + '/qwen38-27b-nf4'),
                                    env=dict(os.environ, PYTHONPATH='/kaggle/temp/k3-q38py'),
                                    timeout=max(60.0, _k3_end - time.time()))
                assert _r.returncode == 0, f'Qwen3.8-27B scoring exit code {{_r.returncode}}'
                _k3_f38 = k3_stage.feature_frame(k3_stage.load_scores('/kaggle/temp/k3-q38.npz'), _k3_sel_texts)
            except Exception as _e:
                K3_REPORT['q38_error'] = repr(_e)
        _k3_fk = k3_stage.feature_frame(k3_stage.load_scores('/kaggle/temp/k3.npz'), _k3_sel_texts)
        _k3_f4 = k3_stage.feature_frame(k3_stage.load_scores('/kaggle/temp/k3-q4b.npz'), _k3_sel_texts)
        _k3_pred, _k3_hl = k3_stage.fit_head('/kaggle/temp/k3_head_train.npz', _k3_f38 is not None)
        assert _k3_hl == _k3_labels, (_k3_hl, _k3_labels)
        _k3_x = k3_stage.design(_k3_fk, _k3_f4, _k3_f38)
        _k3_ok, _k3_col, _k3_share = k3_stage.plausible(_k3_x, '/kaggle/temp/k3_head_train.npz', _k3_f38 is not None)
        K3_REPORT.update(guard_column=_k3_col, guard_share=round(_k3_share, 3))
        assert _k3_ok, f'K3 guard: {{_k3_col}} in the train range for only {{_k3_share:.1%}} of the texts'
        _k3_ll = _k3_pred(_k3_x)
        assert np.isfinite(_k3_ll).all() and _k3_ll.shape == (_k3_n, 18)
        _k3_new = k3_stage.apply(_k3_zl, _k3_ll, _k3_sel, K3_W, _k3_h0)
        _k3_out = _k3_raw.copy()
        _k3_out[np.ix_(_k3_sel, _k3_perm)] = _k3_new[_k3_sel]   # the other rows keep the stack's own scores
        _k3_sub = pd.read_parquet(OUT)
        assert _k3_sub.id.astype(str).tolist() == _k3_ids.tolist()
        _k3_before = _k3_sub.model.to_numpy().copy()
        assert (_k3_before[_k3_sel] == np.asarray(_k3_labels)[_k3_zl[_k3_sel].argmax(1)]).all()
        _k3_after = _k3_before.copy()
        _k3_after[_k3_sel] = np.asarray(_k3_labels)[_k3_new[_k3_sel].argmax(1)]
        _k3_sub['model'] = _k3_after
        np.savez('/kaggle/temp/k3-final-logits.npz', ids=_k3_ids.astype('U'), labels=np.array(_k3_zlab), logits=_k3_out)
        if _k3_votes is not None:
            _k3_vout = _k3_votes.copy()
            _k3_vout[np.ix_(_k3_sel, _k3_perm)] = _k3_new[_k3_sel]
            assert (np.asarray(_k3_zlab)[_k3_vout.argmax(1)] == _k3_after).all()
            np.savez_compressed('/kaggle/temp/k3-prefix-votes.npz', logits=_k3_vout, ids=_k3_ids.astype(str),
                                labels=np.asarray(_k3_zlab, dtype=str))
        _k3_sub.to_parquet('/kaggle/working/k3-submission.parquet', index=False)
        os.replace('/kaggle/temp/k3-final-logits.npz', FINAL_LOGITS)
        if _k3_votes is not None:
            os.replace('/kaggle/temp/k3-prefix-votes.npz', '/kaggle/temp/prefix-votes.npz')
        os.replace('/kaggle/working/k3-submission.parquet', OUT)
        _k3_moved = _k3_after != _k3_before
        K3_REPORT.update(status='applied', q38=_k3_f38 is not None, changed=int(_k3_moved.sum()),
                         to_kimi=int((_k3_moved & (_k3_after == 'kimi-k3')).sum()),
                         from_kimi=int((_k3_moved & (_k3_before == 'kimi-k3')).sum()))
    except Exception as _e:
        K3_REPORT.update(status='skipped', error=repr(_e))
    finally:
        shutil.rmtree('/kaggle/temp/k3-work', ignore_errors=True)
        K3_REPORT['seconds'] = round(time.time() - _k3_t0)
        Path('/kaggle/working/k3_report.json').write_text(json.dumps(K3_REPORT, indent=1))
        print('K3 stage:', K3_REPORT, flush=True)
'''

SMOKE = r'''# ---- ours (exp076): commit-time smoke test of the K3 stage (the scoring rerun skips this) ----
if FAST_COMMIT:
    import k3_stage
    _segs = k3_stage.segments()
    print('K3 segments:', len(_segs), round(sum(os.path.getsize(p) for p in _segs) / 2**30, 1), 'GiB', flush=True)
    _b = _k3_bin()
    _r = subprocess.run([_b + '/ntl-segrun'], capture_output=True, text=True,
                        env=dict(os.environ, LD_LIBRARY_PATH=_b + '/lib:' + os.environ.get('LD_LIBRARY_PATH', '')))
    assert 'usage' in (_r.stdout + _r.stderr).lower(), (_r.stdout + _r.stderr)[-500:]
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'))
    _labels = sorted(_tr.model.unique())
    for _q in (False, True):
        _p, _hl = k3_stage.fit_head('/kaggle/temp/k3_head_train.npz', _q)
        assert _hl == _labels
        (_x, _), _, _ = k3_stage.load_head_matrix('/kaggle/temp/k3_head_train.npz', _q)
        assert np.isfinite(_p(_x[:50])).all()
    _rng = np.random.default_rng(0)
    _zl = k3_stage.log_softmax(_rng.normal(size=(400, 18)) * 2)
    _c = k3_stage.candidates(_zl, _labels, 0.05)
    _new = k3_stage.apply(_zl, k3_stage.log_softmax(_rng.normal(size=(len(_c), 18))), _c, 1.0, 0.5692)
    assert np.allclose(_new[np.setdiff1d(np.arange(400), _c)], _zl[np.setdiff1d(np.arange(400), _c)])
    assert os.path.isdir(model_dir('/qwen-3/', '/4b-base/'))
    assert len(glob.glob('/kaggle/input/**/name-that-llm-artifacts/qwen38-offline-linux/*.whl', recursive=True)) >= 6
    print('K3 smoke test OK: binary, 23 segments, heads, stage math, Qwen3-4B-Base and Qwen3.8 wheels', flush=True)
'''


def settings_cell(bin_sha, costs):
    with np.load(HEAD, allow_pickle=False) as z:   # compact: x_q4b is x_q38's first 32 columns; float32 (1 MB limit)
        assert np.array_equal(z["x_q4b"], z["x_q38"][:, :z["x_q4b"].shape[1]])
        arrays = dict(x=z["x_q38"].astype(np.float32), y=z["y"].astype(np.int8), labels=z["labels"], cut=z["cut"],
                      names=z["names"], diff=z["diff"])
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode()
    return ("# ---- ours (exp076): K3 stage settings, and the head's train matrix (teddybrown414's Kimi-K3 train scores +\n"
            "# our Qwen3-4B / Qwen3.8-27B reference runs, 1,934 train passages) written to /kaggle/temp ----\n"
            "import base64, hashlib\n"
            "K3_ENABLED, K3_T_MIN, K3_W, K3_N_MIN, K3_N_MAX = True, 0.05, 1.0, 40, 400\n"
            "K3_V1_MAX_COVER, K3_END_H = 0.20, 8.75\n"
            f"K3_FIXED_S, K3_TEXT_S, K3_Q4B_S, K3_Q38_S = {costs['fixed_s']!r}, {costs['text_s']!r}, {costs['q4b_s']!r}, "
            f"{costs['q38_s']!r}   # ntl-k3check\n"
            f"K3_BIN_SHA = {bin_sha!r}   # ntl-k3bin's ntl-segrun\n"
            f"_K3_HEAD = {b64!r}\n"
            "_raw = base64.b64decode(_K3_HEAD)\n"
            f"assert hashlib.sha256(_raw).hexdigest() == {sha!r}\n"
            "os.makedirs('/kaggle/temp', exist_ok=True)\n"
            "open('/kaggle/temp/k3_head_train.npz', 'wb').write(_raw)\n"
            "del _K3_HEAD, _raw\n")


def trim_docs(cells, limit=20000):
    """Kaggle refuses notebook sources over 1 MB; the upstream alone is 1.02 MB, mostly documentation cells with
    embedded images. Markdown cells over `limit` characters are replaced by a one-line note (code is untouched)."""
    out = []
    for c in cells:
        if c["cell_type"] == "markdown" and len(c["source"]) > limit:
            c = dict(c, source="*(upstream documentation cell omitted here: Kaggle's 1 MB source limit; see the "
                               f"upstream notebook, {URL})*")
        out.append(c)
    return out


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def fork(nb, name, bin_sha, costs):
    cells = [dict(c) for c in nb["cells"]]
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    gsq = [i for i in code if GSQ_OLD in cells[i]["source"]]
    assert len(gsq) == 1 and cells[gsq[0]]["source"].count(GSQ_OLD) == 1
    cells[gsq[0]] = dict(cells[gsq[0]], source=cells[gsq[0]]["source"].replace(GSQ_OLD, GSQ_NEW))
    v1 = [i for i in code if cells[i]["source"].startswith(V1_RUN)]
    assert len(v1) == 1 and cells[v1[0]]["source"].count(V1_PREFETCH) == 1
    cells[v1[0]] = dict(cells[v1[0]], source=cells[v1[0]]["source"].replace(V1_PREFETCH, V1_PREFETCH + V1_CAP))
    module = "%%writefile k3_stage.py\n" + MODULE.read_text(encoding="utf-8")
    cells[v1[0] + 1:v1[0] + 1] = [cell(STAGE.format()), cell(SMOKE)]
    cells[v1[0]:v1[0]] = [cell(module), cell(settings_cell(bin_sha, costs))]
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nranjeet258's public [Name That LLM | Sibling Odds]({URL}) (version 1, public 0.720) with GSQ off, "
            "the GLM stage capped at 20% and a Kimi-K3 likelihood stage after it (ours, exp076). Private."}
    return dict(nb, cells=[head] + trim_docs(cells))


def build(name="ntl-k3so", bin_sha="", **costs):
    raw = UPSTREAM.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == UPSTREAM_SHA, "upstream changed"
    assert len(bin_sha) == 64, "the ntl-k3bin build's sha256 of ntl-segrun"
    nb = json.loads(raw)
    for c in nb["cells"]:
        c["source"] = text(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    up = json.loads(META.read_text(encoding="utf-8"))
    m = meta(name, up, True)
    m["dataset_sources"] = m["dataset_sources"] + SEGS
    m["kernel_sources"] = m["kernel_sources"] + [K3BIN]
    write(name, fork(nb, name, bin_sha, {**COSTS, **costs}), m)


if __name__ == "__main__":
    import sys
    build(bin_sha=sys.argv[1], **{k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])})
