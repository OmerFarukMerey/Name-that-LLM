"""ntl-sopb: ranjeet258's public 0.720 (Name That LLM | Sibling Odds, version 1) with only the GLM-stage head of
lumibee's public NTL Kiro v66 PB115 Hybrid Apex (team 0.721) ported in: the V1 stage fits PB-115 at run time on
lumibee's ntl-prefixb-full-115 train features (his 54 + 61 token-aligned Flash / GLM-5.3 features; 55% LR18 + 45%
3-seed LightGBM18, and a direct 3-class LR + LGB head) and blends 0.75 W/T' ll18 + 0.25 1.2/T3 m3 (m3 = the GLM pair's
log-odds against the other 16 classes, zero on those 16). exp078 + cross-run checks: +0.002 out of fold across GLM-5.3
runs (heads fitted on one run, scored on another), test-like draws +0.002 to +0.008.

v66's code is taken verbatim for six hunks (the two input checks' slug, PB115_DIR, the v1_stage.py source, its token-feature
module, the stage's command line, the commit smoke test). Everything else stays the 0.720's: the comp stack, V1's cost
constants, dennis6886's guarded Fable return, sibling odds, GSQ 3%.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_sopb.py
"""
import hashlib
import json
from pathlib import Path

from build_k3so import trim_docs
from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UPSTREAM, UPSTREAM_SHA = HERE / "upstream_ranjeet_sibodds_v1.ipynb", "cbc0e9895c52069b"
META = HERE / "upstream_ranjeet_sibodds_v1.meta.json"
V66, V66_SHA = HERE / "upstream_lumibee_v66.ipynb", "8eff81b93bd00c88"
URL = "https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds"
V66_URL = "https://www.kaggle.com/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex"
PB115 = "lumibee/ntl-prefixb-full-115"
SLUG_LIST, SLUG_NEW = ' "ntl-glm-likelihood-train",\n', ' "ntl-prefixb-full-115",\n'
STAGE_CELL = "%%writefile /kaggle/working/prefix_variant_stage.py"
SETUP_END = "print('setup', round(time.time() - NB_T0), 's')\n"
PB115_SETUP = ("PB115_DIR = os.path.dirname(first('/kaggle/input/**/paired_token_features.parquet'))\n"
               "assert os.path.isfile(os.path.join(PB115_DIR, 'spec.json')), PB115_DIR\n"
               "print('PB115_DIR  ', PB115_DIR)\n")
STAGE_WRITE = "_stage_path.write_bytes(Path('/kaggle/working/prefix_variant_stage.py').read_bytes())\n"
TOKFEAT = "(V1_DIR / 'v1_token_features.py').write_bytes(base64.b64decode('"
CMD_OLD = "'--final-logits', FINAL_LOGITS, '--out', OUT,"
CMD_NEW = ("'--final-logits', FINAL_LOGITS, '--post-logits', '/kaggle/temp/prefix-votes.npz', '--pb115-dir', PB115_DIR, "
           "'--train-csv', os.path.join(DATA, 'train.csv'), '--hybrid-alpha', '0.25', '--out', OUT,")
SMOKE_START = "if V1_ENABLED and FAST_COMMIT:\n    sys.path.insert(0, str(V1_DIR))\n"
SMOKE_END_LINE = "    print('PB115 0.719-base end-to-end smoke ok'"
DISPLAY = "display(pd.read_parquet(OUT).head())"


def load(path, sha):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == sha, f"{path.name} changed"
    nb = json.loads(raw)
    for c in nb["cells"]:
        c["source"] = text(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    return nb


def only(cells, pred, what):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(c["source"])]
    assert len(hits) == 1, (what, hits)
    return hits[0]


def replace_once(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new)


def v66_parts(v66):
    cells = v66["cells"]
    slugs = next(l for c in cells if c["cell_type"] == "code" for l in c["source"].splitlines(True)
                 if l.startswith('_SLUGS = ["'))
    stage = cells[only(cells, lambda s: s.startswith(STAGE_CELL), "v66 stage cell")]["source"]
    tok = next(l for l in cells[only(cells, lambda s: TOKFEAT in s, "v66 token features")]["source"].splitlines(True)
               if l.startswith(TOKFEAT))
    run = cells[only(cells, lambda s: CMD_NEW in s, "v66 V1 run cell")]["source"]
    assert only(cells, lambda s: PB115_SETUP in s, "v66 setup") is not None
    a = run.index(SMOKE_START)
    b = run.index("\n", run.index(SMOKE_END_LINE)) + 1
    return slugs, stage, tok, run[a:b]


def fork(nb, v66, name):
    slugs, stage, tok, smoke = v66_parts(v66)
    cells = [dict(c) for c in nb["cells"]]
    i = only(cells, lambda s: SLUG_LIST in s, "input check (list)")
    cells[i] = dict(cells[i], source=replace_once(cells[i]["source"], SLUG_LIST, SLUG_LIST + SLUG_NEW, "slug list"))
    i = only(cells, lambda s: any(l.startswith("_SLUGS = [\"") for l in s.splitlines()), "input check (line)")
    old = next(l for l in cells[i]["source"].splitlines(True) if l.startswith("_SLUGS = "))
    assert old.replace('"ntl-glm-likelihood-train", ', '"ntl-glm-likelihood-train", "ntl-prefixb-full-115", ') == slugs
    cells[i] = dict(cells[i], source=replace_once(cells[i]["source"], old, slugs, "slugs"))
    i = only(cells, lambda s: SETUP_END in s, "setup")
    cells[i] = dict(cells[i], source=replace_once(cells[i]["source"], SETUP_END, PB115_SETUP + SETUP_END, "setup"))
    i = only(cells, lambda s: s.startswith(STAGE_CELL), "stage cell")
    cells[i] = dict(cells[i], source=stage)
    i = only(cells, lambda s: STAGE_WRITE in s, "payload cell")
    cells[i] = dict(cells[i], source=replace_once(cells[i]["source"], STAGE_WRITE, STAGE_WRITE + tok, "token features"))
    i = only(cells, lambda s: CMD_OLD in s, "V1 run cell")
    src = replace_once(cells[i]["source"], CMD_OLD, CMD_NEW, "command line")
    cells[i] = dict(cells[i], source=replace_once(src, DISPLAY, smoke + DISPLAY, "smoke"))
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nranjeet258's public [Name That LLM | Sibling Odds]({URL}) (version 1, public 0.720) with the GLM "
            f"stage head of lumibee's public [NTL Kiro v66 PB115 Hybrid Apex]({V66_URL}) (PB-115 LR + LightGBM, hybrid "
            "0.25 marginal update) ported in; everything else unchanged. Private."}
    return dict(nb, cells=[head] + trim_docs(cells))   # Kaggle's 1 MB source limit


def build(name="ntl-sopb"):
    nb, v66 = load(UPSTREAM, UPSTREAM_SHA), load(V66, V66_SHA)
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    assert PB115 not in m["dataset_sources"]
    m["dataset_sources"] = m["dataset_sources"] + [PB115]
    write(name, fork(nb, v66, name), m)


if __name__ == "__main__":
    build()
