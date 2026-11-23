"""Forks of estopadilla's public 0.716 (upstream_estopadilla_716_v5: version 5, whose code cells equal the scored
version 3's) with our 320-token prefix head (exp065: our refit of his member on our own train run under his user-turn
prefix) in place of his 160-token member, and with fr, the Fable return in lumibee's post-processing: a text the stack
called GLM that the V1 stage moved to claude-fable-5 keeps the stage's answer (exp065's "return"; mzishran's V6 and
areebbb's rule without the margins). Every other code cell is the 0.716's. The 0.716's inputs minus its deleted kernel
source (dhananjayk2609's copy scored 0.717 without it); all public.

p160c03: our 160-token refit at C 0.3 (exp068: +0.002 to +0.003 out of fold over C 0.05 at every cover, in both stage
orders) instead of the 320-token head. Same cut as his member, so the stage reaches the same cover as the 0.716
whatever time it has (exp067: the 320 head pays only if the stage gets ~2.3 h or more).

p160c03-fr-t: + the stage's time model (exp070). The 0.716 plans its cover from V1_COST (glm689's constants, fixed
1350 s Flash + 1820 s GLM-5.3); his own rehearsal ran both passes in 2,965 s, under those fixed parts alone. Refitted
on that rehearsal and our two full train runs under his prefix, +15% on the fixed and +25% on the per-row parts; and
GLM-5.3 plans with its estimate scaled by Flash's measured over estimated time (at least 1), so a slow session plans
GLM-5.3 for the speed it has instead of shrinking mid-run. Simulated over 1.6-2.7 h left and sessions 0.8-1.6x our
measured speed, the cover is at least his everywhere but at >= 2.7 h (-0.3 to -1.0 points, where the curve is flat).
p160c1-fr-t: the same with the C 1 refit (exp068: as good as C 0.3 at 20% cover, -0.0004 at 30%).
fr-t: his member unchanged (no head cell) + the return + the planner: the planner without our member refit.

p320cl-fr: p320-fr with the head refitted without the 37 train rows whose GLM-5.3 scores the segment runner corrupted
(exp073: ~1% of texts, mostly the first slot of an 8-text decode batch, in every GLM-5.3 run including his own), and
the stage leaving test texts with that signature (Flash minus GLM-5.3 mean log p above 1.142 nats) at the S10 call.
Out of fold vs a head at his run's corruption level: +0.0048 / +0.0037 / +0.0037 / +0.0019 over 4 fold splits;
p320-fr's head (all rows) reads -0.0004 there.

    PYTHONPATH=src python kaggle/nlm/build_f716.py
"""
import hashlib
import json
from pathlib import Path

from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream_estopadilla_716_v5.ipynb"
UPSTREAM_SHA = "4907039b25d79639"
META = HERE / "upstream_estopadilla_716_v5.meta.json"
URL = "https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix"
HEADS = HERE.parents[1] / "outputs" / "exp050_glm_ll_head" / "heads"
V1_SETUP = "# ---- ours, V1 setup and checks (docs/12_v1_verosimilitud_glm.md, fase 2) ----\n"
APEX = "# ============================================================\n# 🏆 13. APEX GRANDMASTER V2"
FR = ("        _v1_glm_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])\n",
      "        _v1_glm_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])\n"
      "        # ours (exp065, mzishran's V6 / areebbb's Fable return): a text the stack called GLM that V1 moved to\n"
      "        # claude-fable-5 keeps V1's answer instead of the residual's, which is fitted on the pre-V1 log-probs\n"
      "        _fable_return = np.isin(np.asarray(labels)[base_lp.argmax(1)], ['glm-5.3', 'glm-5.3-flash']) & (\n"
      "            current_preds == 'claude-fable-5')\n"
      "        _v1_glm_mask |= _fable_return\n"
      "        print(f'Fable return: kept {int(_fable_return.sum())} V1 GLM-to-Fable moves', flush=True)\n")


PLAN = ("# ours (exp070): V1's time model refitted on estopadilla's rehearsal (360 texts: Flash 908 s, GLM-5.3 2,057 s)\n"
        "# and our runs of all train under his prefix (474,046 rows: 6,264 s / 10,915 s), +15% fixed and +25% per row; and\n"
        "# GLM-5.3 plans with its estimate scaled by Flash's measured / estimated time (at least 1)\n"
        "V1_COST = dict(fixed_s_flash=229.0, row_s_flash=0.0160, fixed_s_glm53=1017.0, row_s_glm53=0.02645)\n"
        "_p = V1_DIR / 'v1_stage.py'\n"
        "_s = _p.read_text()\n"
        "_a = '            m = int(min(n_sel, (1.1 * (a.fixed_s_glm53 + a.row_s_glm53 * cum[:n_sel]) <= left()).sum()))\\n'\n"
        "assert _s.count(_a) == 1, 'v1_stage.py is not the 0.716 payload'\n"
        "_p.write_text(_s.replace(_a, \"            _rate = float(np.clip(times['flash'] / est_f, 1.0, 2.0))  # ours (exp070)\\n\"\n"
        "                          '            save(glm53_rate=_rate)\\n' + _a.replace('(1.1 * (', '(1.1 * _rate * (')))\n"
        "print('V1 planner (ours, exp070):', V1_COST, '+ GLM-5.3 re-plan at the Flash rate', flush=True)\n")


SKIP = ("# ours (exp073): GLM-5.3's segment runner corrupts ~1% of texts (mostly the first slot of an 8-text decode\n"
        "# batch); a selected text whose GLM-5.3 mean log p is far below Flash's keeps the S10 call\n"
        "_p = V1_DIR / 'v1_stage.py'\n"
        "_s = _p.read_text()\n"
        "_a = '    after[sel] = (zl[sel] + w * ll).argmax(1)\\n'\n"
        "assert _s.count(_a) == 1, 'v1_stage.py is not the 0.716 payload'\n"
        "_p.write_text(_s.replace(_a, _a\n"
        "    + \"    _d = (feats['flash']['lp_mean'] - feats['glm53']['lp_mean']).to_numpy()  # ours (exp073)\\n\"\n"
        "    + \"    _bad = np.asarray(sel)[_d > float(model['skip_d_lp_mean'])]\\n\"\n"
        "    + \"    after[_bad] = before[_bad]\\n\"\n"
        "    + \"    save(skipped_corrupt=int(len(_bad)), skipped_ids=[ids[i] for i in _bad])\\n\"))\n"
        "print('V1 skip of corrupted GLM-5.3 rows (ours, exp073): d:lp_mean >', "
        "json.loads((V1_DIR / 'll_model.json').read_text())['skip_d_lp_mean'], flush=True)\n")


def fork(nb, name, W, fr, head="prefix_new320", cut=320, C=None, plan=False, skip=False):
    cells = [dict(c) for c in nb["cells"]]
    code = lambda head: [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(head)]
    setup, apex = code(V1_SETUP), code(APEX)
    assert len(setup) == 1 and len(apex) == 1
    if head is None:   # his member, as the payload ships it
        what, head_cell = "estopadilla's own 160-token prefix member, unchanged", None
    else:
        model = json.loads((HEADS / f"{head}.json").read_text(encoding="utf-8"))
        assert model["max_text_tokens"] == cut and model["C"] == (C or 0.05)
        his = json.loads((HERE.parent / "glmll" / "v1src716" / "ll_model.json").read_text(encoding="utf-8"))
        fitted = ("coef", "intercept", "mean", "scale", "source", "max_text_tokens", "C") + (
            ("train_rows", "skip_d_lp_mean") if skip else ())
        assert skip == ("skip_d_lp_mean" in model)
        assert {k: v for k, v in model.items() if k not in fitted} \
            == {k: v for k, v in his.items() if k not in fitted + ("train_changed_in_sample",)}
        model = dict(model, W=W)
        what = (f"our {cut}-token refit of estopadilla's prefix member on our own train run under his user-turn prefix "
                + (f"(exp065), " if C is None else f"at C {C:g} (exp068; his C 0.05), ") + f"W {W:g} (entropy_ref 0.569)"
                + (f", fitted without the {2699 - model['train_rows']} train rows with corrupted GLM-5.3 scores "
                   "(exp073)" if skip else ""))
        head_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": f"# ours: {what}\n(V1_DIR / 'll_model.json').write_text({json.dumps(model)!r})\n"}
    if fr:
        src = cells[apex[0]]["source"]
        assert src.count(FR[0]) == 1
        cells[apex[0]] = dict(cells[apex[0]], source=src.replace(*FR))
    plan_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": PLAN}
    skip_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": SKIP}
    cells[setup[0] + 1:setup[0] + 1] = ([head_cell] if head_cell else []) + ([plan_cell] if plan else []) + (
        [skip_cell] if skip else [])
    desc = f"the V1 stage's member is {what}" + (
        "; lumibee's post-processing keeps V1's GLM-to-Fable moves (exp065 'return')" if fr else "") + (
        "; V1 plans with our refitted time model and re-plans GLM-5.3 at Flash's measured rate (exp070)" if plan else "") + (
        "; V1 leaves texts with corrupted GLM-5.3 scores at the S10 call (exp073)" if skip else "")
    return dict(nb, cells=[{"cell_type": "markdown", "metadata": {}, "source":
                            f"# {name}\n\nestopadilla's public [0.716 | Robust GLM-5.3 Likelihood + User Prefix]({URL}) "
                            f"(version 5, code = the scored version 3), every other code cell unchanged; {desc}. "
                            "Private."}] + cells)


def build():
    raw = UPSTREAM.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == UPSTREAM_SHA, "upstream changed"
    nb = json.loads(raw)
    for c in nb["cells"]:
        c["source"] = text(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    up = json.loads(META.read_text(encoding="utf-8"))
    up = dict(up, kernel_sources=[k for k in up["kernel_sources"] if not k.startswith("deleted/")])
    for name, W, fr in (("ntl-f716-p320-fr", 1.5, True), ("ntl-f716-p320", 1.5, False)):
        write(name, fork(nb, name, W, fr), meta(name, up, True))
    name = "ntl-f716-p160c03-fr"
    write(name, fork(nb, name, 1.5, True, "prefix_new160_c03", 160, 0.3), meta(name, up, True))
    name = "ntl-f716-p160c03-fr-t"
    write(name, fork(nb, name, 1.5, True, "prefix_new160_c03", 160, 0.3, plan=True), meta(name, up, True))
    name = "ntl-f716-p160c1-fr-t"
    write(name, fork(nb, name, 1.5, True, "prefix_new160_c1", 160, 1.0, plan=True), meta(name, up, True))
    name = "ntl-f716-fr-t"
    write(name, fork(nb, name, None, True, None, plan=True), meta(name, up, True))
    name = "ntl-f716-p320cl-fr"
    write(name, fork(nb, name, 1.5, True, "prefix_new320_clean", 320, skip=True), meta(name, up, True))


if __name__ == "__main__":
    build()
