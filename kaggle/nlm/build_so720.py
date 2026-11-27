"""Fork of ranjeet258's public 0.720 (Name That LLM | Sibling Odds, version 1, the scored and only version: the 0.716
with estopadilla's member, dennis6886's guarded Fable return and within-family likelihood odds) with one step of ours
at the end of the last cell: one label per prompt (exp075, so720_src/prompt_distinct.py). Every upstream code cell is
unchanged apart from that call; a cell writes our module and another smoke-tests it in the commit run, since the last
cell only runs in the scoring rerun. The call is wrapped so that a failure prints and leaves the labels as they are.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_so720.py
"""
import hashlib
import json
from pathlib import Path

from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream_ranjeet_sibodds_v1.ipynb"
UPSTREAM_SHA = "cbc0e9895c52069b"
META = HERE / "upstream_ranjeet_sibodds_v1.meta.json"
URL = "https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds"
MODULE = HERE / "so720_src" / "prompt_distinct.py"
DECISIONS = "%%writefile prefix_decisions.py\n"
APEX = "# ============================================================\n# 🏆 13. APEX GRANDMASTER V2"
ANCHOR = "        current_sub['model'] = current_preds\n"
CALL = """        # ours (exp075): one label per prompt; a failure leaves the labels as they are
        try:
            import prompt_distinct
            _pd_post = None
            if _report.get('status') == 'applied':
                with np.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v:
                    _pd_post = _v['logits'][:, [_v['labels'].tolist().index(c) for c in labels]]
            _pd_h0 = json.loads((V1_DIR / 'll_model.json').read_text())['entropy_ref']
            current_preds, _pd_rep = prompt_distinct.apply(
                current_preds, labels, base_lp, _pd_post, _pd_h0, query_df.text.fillna('').astype(str).tolist(),
                train_df.text.fillna('').astype(str).tolist())
            print('One label per prompt (ours, exp075):', _pd_rep, flush=True)
        except Exception as _e_pd:
            print('One label per prompt skipped:', repr(_e_pd), flush=True)
"""
SMOKE = """# ours (exp075): smoke test of prompt_distinct.py on 400 train texts with random scores (the last cell, which applies
# it, runs only in the scoring rerun)
import prompt_distinct
_pd_tr = pd.read_csv(os.path.join(DATA, 'train.csv'))
_pd_labels = sorted(_pd_tr.model.unique())
_pd_rng = np.random.default_rng(0)
_pd_rows = np.sort(_pd_rng.choice(len(_pd_tr), 400, replace=False))
_pd_lp = _pd_rng.normal(size=(400, 18))
_pd_out, _pd_rep = prompt_distinct.apply(np.asarray(_pd_labels, dtype=object)[_pd_lp.argmax(1)], _pd_labels, _pd_lp,
                                         None, 0.5692, _pd_tr.text.iloc[_pd_rows].fillna('').astype(str).tolist(),
                                         _pd_tr.text.fillna('').astype(str).tolist())
assert len(_pd_out) == 400 and set(_pd_out) <= set(_pd_labels) and _pd_rep['links'] > 0, _pd_rep
print('prompt_distinct smoke test OK:', _pd_rep, flush=True)
"""


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def fork(nb, name):
    cells = [dict(c) for c in nb["cells"]]
    find = lambda head: [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(head)]
    dec, apex = find(DECISIONS), find(APEX)
    assert len(dec) == 1 and len(apex) == 1 and dec[0] < apex[0]
    src = cells[apex[0]]["source"]
    assert src.count(ANCHOR) == 1 and "_report = json.loads" in src
    cells[apex[0]] = dict(cells[apex[0]], source=src.replace(ANCHOR, CALL + ANCHOR))
    module = "%%writefile prompt_distinct.py\n" + MODULE.read_text(encoding="utf-8")
    cells[dec[0] + 1:dec[0] + 1] = [cell(module), cell(SMOKE)]
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nranjeet258's public [Name That LLM | Sibling Odds]({URL}) (version 1, public 0.720), every "
            "upstream code cell unchanged apart from one call at the end of the last cell: one label per prompt "
            "(ours, exp075). Private."}
    return dict(nb, cells=[head] + cells)


def build():
    raw = UPSTREAM.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == UPSTREAM_SHA, "upstream changed"
    nb = json.loads(raw)
    for c in nb["cells"]:
        c["source"] = text(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    up = json.loads(META.read_text(encoding="utf-8"))
    name = "ntl-so720-pd"
    write(name, fork(nb, name), meta(name, up, True))


if __name__ == "__main__":
    build()
