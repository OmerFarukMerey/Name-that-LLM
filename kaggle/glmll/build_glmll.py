"""Train likelihood features for the GLM stage of the public 0.689-0.694 line: every train passage scored under
GLM-5.3-Flash and GLM-5.3, so its likelihood head (estopadilla's ll_model.json, the same weights in all of those
notebooks) can be refit offline.

v1src/ = the files of the 0.689's V1 payload (estopadilla, public, Apache 2.0), unchanged: run_pipeline.py drives
ntl-segrun (his kernel output estopadilla/ntl-glm-likelihood-train) over jamesliebel's IQ3_XXS segment mirrors.
Same prefix, seq-batch and decode settings as the test-time stage; cut at 512 tokens instead of 160 so the per-token
scores (out/<tag>_scores.npz) rebuild the 160-token features and any longer cut offline.

    python kaggle/glmll/build_glmll.py          # writes kaggle/glmll/ntl-glmll-{flash,glm53}/
    python kaggle/glmll/build_glmll.py 160      # ntl-glmll160-{flash,glm53}/: cut as the test-time stage cuts
    python kaggle/glmll/build_glmll.py 160 1    # ntl-glmll160s1-glm53/: train rows shuffled (seed 1) first
    python kaggle/glmll/build_glmll.py pool     # ntl-glmllpool-{flash,glm53}/: exp053's open-pool rows, cut 160
    python kaggle/glmll/build_glmll.py prefix   # ntl-glmllp-{flash,glm53}/: the 0.716's user-turn prefix, cut 512
    python kaggle/glmll/build_glmll.py prefixc  # ntl-glmllpc-flash/: the same with estopadilla's prefix C, Flash only
    python kaggle/glmll/build_glmll.py prefixr [glm53]  # ntl-glmllpr-flash/: exp087's prefix R (Flash; glm53 too)
    python kaggle/glmll/build_glmll.py prefixt  # ntl-glmllpt-flash/: exp089's prefix T (the request's tone only)
    python kaggle/glmll/build_glmll.py prefixx  # ntl-glmllpx160-{flash,glm53}/: exp091's prefix X (topic-only request)
    python kaggle/glmll/build_glmll.py prefixo  # ntl-glmllpo-flash/: exp088's view O (stage prefix, 0.716 binary, cut 160)
    python kaggle/glmll/build_glmll.py prefixr glm53 160 1  # ntl-glmllpr160s1-glm53/: prefix R, cut 160, rows shuffled

The 512 cut makes each decode of 8 passages as long as its texts (up to 394 tokens); the stage cuts at 160, so most of
its decodes are 8 x 173 rows. GLM-5.3 and Flash are mixture-of-experts and their per-token scores move with the decode
shape (GLM-5.3: median 0.10 nats per token between our 512-cut run and a stage run on the same texts), so the head
gets trained on 160-cut scores to match the test.

exp051 then found the 160-cut run identical to the 512-cut one on most rows (feature gap median 0) and both still
0.10 nats per token from the stage: what moves GLM-5.3's scores is which 7 texts share a text's decode (run_pipeline
decodes the rows in input order). A seed shuffles the train rows before scoring, so every text gets new neighbours,
as on the test: a second noisy view of each row, as the test-time features are.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v1src"
# the 0.689's pinned image: the one its test-time GLM stage runs ntl-segrun in
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODELS = {  # tag: (segment datasets, file pattern, segment count)
    "flash": (["jamesliebel/glm53-flash-iq3xxs-segs-mirror"], "flash_iq3xxs-seg*-of-06-*.gguf", 6),
    "glm53": (["jamesliebel/glm53-iq3xxs-segs-a-mirror", "jamesliebel/glm53-iq3xxs-segs-b-mirror"],
              "glm53_iq3xxs-seg*-of-19-*.gguf", 19),
}
MAX_TEXT_TOKENS = 512   # default cut; build(tag, cut) takes another

RUN = '''import glob, json, os, shutil, subprocess, sys, time
TAG, PATTERN, N_SEG, MAX_TEXT_TOKENS = {tag!r}, {pattern!r}, {n_seg}, {max_tok}{seed_line}
PREFIX = '[gMASK]<sop><|system|>Reasoning Effort: Max<|user|><|assistant|><think></think>'   # the test-time stage's
subprocess.run('nvidia-smi -L; nproc; free -g; df -h /kaggle/working /kaggle/temp /tmp', shell=True)
TRAIN = next(p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'name-that-llm' in p)
segs = {{}}
for p in sorted(glob.glob('/kaggle/input/**/' + PATTERN, recursive=True)):
    segs.setdefault(os.path.basename(p), p)   # a file may be mounted under two roots
assert len(segs) == N_SEG, sorted(segs)
SEGDIR = f'/kaggle/temp/segs_{{TAG}}'
os.makedirs(SEGDIR, exist_ok=True)
for name, p in segs.items():
    os.symlink(p, os.path.join(SEGDIR, name))
art = sorted(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))[0]
for f in ('lib/libcublas.so.13', 'lib/libcublasLt.so.13', 'lib/libcudart.so.13'):
    assert os.path.isfile(os.path.join(art, f)), f
BIN = '/kaggle/temp/ntl-bin'
os.makedirs(BIN, exist_ok=True)
shutil.copyfile(os.path.join(art, 'ntl-segrun'), os.path.join(BIN, 'ntl-segrun'))
os.chmod(os.path.join(BIN, 'ntl-segrun'), 0o755)
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(art, 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
WORK = max(['/kaggle/temp', '/tmp'], key=lambda d: shutil.disk_usage(d).free) + '/glmll-work'
OUT = '/kaggle/working/out'
print(TRAIN, art, WORK, len(segs), 'segments', flush=True){shuffle}
cmd = [sys.executable, '-u', '/kaggle/temp/glmll/run_pipeline.py', '--bin', BIN, '--segs', SEGDIR + '/*.gguf',
       '--csv', TRAIN, '--out', OUT, '--tag', TAG, '--work', WORK, '--seq-batch', '8', '--state-dtype', 'auto',
       '--max-text-tokens', str(MAX_TEXT_TOKENS), '--prefix', PREFIX]
t = time.time()
r = subprocess.run(cmd, env=env)
print(f'{{TAG}}: exit {{r.returncode}} after {{time.time() - t:.0f}} s', flush=True)
subprocess.run(f'ls -la {{OUT}}; tail -5 {{OUT}}/{{TAG}}_run.log', shell=True)
assert r.returncode == 0
'''


SHUFFLE = '''
import pandas as pd
SHUFFLED = '/kaggle/temp/train_shuffled.csv'   # new decode neighbours for every text; the outputs list ids in this order
pd.read_csv(TRAIN, dtype={'id': str}).sample(frac=1.0, random_state=SEED).to_csv(SHUFFLED, index=False)
TRAIN = SHUFFLED'''

POOL = '''
import pandas as pd
POOL_IDS = {ids!r}
pool = pd.read_parquet(next(p for p in glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)),
                       columns=['id', 'text']).set_index('id')
missing = [i for i in POOL_IDS if i not in pool.index]
assert not missing, missing[:5]
TRAIN = '/kaggle/temp/pool_rows.csv'   # exp053's rows in pool_rows_v17.csv order (labels mixed)
pool.loc[POOL_IDS].reset_index()[['id', 'text']].to_csv(TRAIN, index=False)
print(len(POOL_IDS), 'pool rows', flush=True)'''
POOL_DATASET = "crtproduction/name-that-llm-open-pool"

# estopadilla's public 0.716: GLM reads each text after a user turn asking for a paragraph of its length (prvsiyan's
# idea). v1src716/ = that notebook's V1 payload, unchanged; its run_pipeline.py (S14) puts the per-text user turn
# together from two tokenize calls. ntl-segrun is the 0.716's own build (estopadilla/ntl-glm-prefix-ab), checked by sha.
SRC716 = HERE / "v1src716"
DOCKER716 = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
PREFIX716 = json.loads((SRC716 / "ll_model.json").read_text(encoding="utf-8"))
BIN716 = "a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0"
# his "0.717 | Robust GLM V1 on Two Bases" (3.4): prefix C = the 0.716's prefix with a one-sentence reasoning block in
# place of the empty <think></think> (+0.0056 at W 1 on 800 texts, both models; parked below his +0.008 rule). Flash
# only here: both models would take ~18,000 s of GPU, more than the quota left this week.
PREFIX_C = PREFIX716["prefix"].replace("<think></think>", "<think>The user wants a single paragraph with no title or "
                                     "headings, so I will write one focused paragraph.</think>")
assert PREFIX_C != PREFIX716["prefix"]
# exp087's prefix R: the 0.716's prefix with the user turn led by the request ntl-promptrec reconstructed from the
# passage alone ("Write a lyrical paragraph about ..."), then the 0.716's length instruction. The runner's user turns
# are formatted per text; the patch below fills {rec} from a text -> request map built in the run cell.
USER_R = "{rec} " + PREFIX716["user_template"]
REC_LINE = "    users = [a.user_template.format(n_words=len(t.split())) for t in texts]\n"
REC_PATCH = ("    _rec = json.load(open(os.environ['NTL_REC'], encoding='utf-8')) if os.environ.get('NTL_REC') else {}\n"
             "    users = [a.user_template.format(n_words=len(t.split()), rec=_rec[t]) if _rec else\n"
             "             a.user_template.format(n_words=len(t.split())) for t in texts]\n")
REC_RUN = '''
import pandas as pd
REC = json.load(open(next(p for p in glob.glob('/kaggle/input/**/promptrec.json', recursive=True)), encoding='utf-8'))
_df = pd.read_csv(TRAIN)
_m = {}
for i, t in zip(_df.id.astype(str), _df.text.astype(str)):
    assert _m.get(t, REC[i]) == REC[i], 'two texts with different requests'
    _m[t] = REC[i]
json.dump(_m, open('/kaggle/temp/rec_by_text.json', 'w', encoding='utf-8'), ensure_ascii=False)
os.environ['NTL_REC'] = env['NTL_REC'] = '/kaggle/temp/rec_by_text.json'   # env: the runner's environment
print(len(REC), 'requests, e.g.', list(REC.values())[:2], flush=True)'''
PROMPTREC_KERNEL = "omerfarukmerey/ntl-promptrec"
# exp089's prefix T: prefix R told GLM the topic, and the request (reverse-engineered from the passage) made every
# model's opening near certain. T keeps only the tone the request names ("... in a poetic and vivid tone", 88% of
# them), inside the 0.716's length instruction; a text whose request names no tone keeps the 0.716's user turn.
USER_T = PREFIX716["user_template"].replace(" words,", " words{rec},")
assert USER_T != PREFIX716["user_template"]
TONE_RUN = REC_RUN.replace("    _m[t] = REC[i]\n", "    _m[t] = REC[i]\n").replace(
    "_df = pd.read_csv(TRAIN)\n",
    "import re\n_tone = re.compile(r'(?:in|using|with) an? ([a-z ,\\-]+?) (?:tone|style|voice|manner)\\b', re.I)\n"
    "_art = lambda w: 'an' if w[0] in 'aeiou' else 'a'\n"
    "REC = {k: (lambda h: f' in {_art(h.group(1).lower())} {h.group(1).lower()} tone' if h else '')(_tone.search(v))\n"
    "       for k, v in REC.items()}\n"
    "print('tone for', sum(bool(v) for v in REC.values()), 'of', len(REC), flush=True)\n"
    "_df = pd.read_csv(TRAIN)\n")
assert TONE_RUN.count("_tone.search") == 1
# exp091's prefix X: prefix R with the request's tone / style clause cut ("Describe dark energy in a poetic and
# philosophical tone." -> "Describe dark energy."). The tone is the request model's reading of the passage's own style;
# without it the request is close to the topic every author of a prompt answered. Changes 92% of the requests.
TOPIC = ("import re\n"
         "_style = re.compile(r',?\\s+(?:in|using|with|through|adopting|maintaining|and)\\s+an?\\s+"
         "(?:(?!(?:in|with|using|through|a|an|the|of|to|for|about)\\b)[a-z\\-]+,?\\s+){0,6}?"
         "(?:tone|style|voice|manner|register)\\b(?:\\s+of\\s+[^,.]*)?', re.I)\n\n\n"
         "def topic_only(v):\n"
         "    return re.sub(r'\\s+', ' ', _style.sub('', v).strip().rstrip(',;: .')) + '.'\n")
TOPIC_RUN = REC_RUN.replace("_df = pd.read_csv(TRAIN)\n", TOPIC + "REC = {k: topic_only(v) for k, v in REC.items()}\n"
                            "_df = pd.read_csv(TRAIN)\n")
assert TOPIC_RUN.count("topic_only(v) for") == 1


# exp088's extra view O: the test-time stage's own prefix (no user turn, Reasoning Effort: Max), read with the 0.716's
# runner and binary as a second Flash pass would be at test time; cut at 160 so any shorter cut is rebuilt offline.
PREFIX_O = RUN.split("PREFIX = ")[1].split("   #")[0].strip("'")
assert "{user}" not in PREFIX_O and "Reasoning Effort: Max" in PREFIX_O


def prefix_run(src, prefix=PREFIX716["prefix"], user=PREFIX716["user_template"]):
    """RUN with the 0.716's prefix (or prefix C), user turn (or prefix R's) and binary."""
    pairs = [("PREFIX = '[gMASK]<sop><|system|>Reasoning Effort: Max<|user|><|assistant|><think></think>'   "
              "# the test-time stage's\n",
              f"PREFIX, USER = {prefix!r}, {user!r}   # the 0.716's"
              + (" (prefix C)" if prefix == PREFIX_C else "")
              + (" (user turn: exp087's prefix R)" if user == USER_R else " (user turn: exp089's prefix T)"
                 if user == USER_T else "") + (" (exp088's view O: no user turn)" if prefix == PREFIX_O else "")
              + "\n"),
             ("art = sorted(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))[0]\n",
              "import hashlib\n"
              "sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()\n"
              "art = sorted(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True)\n"
              f"             if sha(p) == {BIN716!r})[0]\n"),
             ("'--prefix', PREFIX]\n", "'--prefix', PREFIX, '--user-template', USER]\n")]
    for a, b in pairs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src


def build(tag, cut=MAX_TEXT_TOKENS, seed=None, pool=False, prefix=False, prefix_c=False, prefix_r=False,
          prefix_t=False, prefix_o=False, prefix_x=False):
    datasets, pattern, n_seg = MODELS[tag]
    name = (f"ntl-glmll-{tag}" if cut == MAX_TEXT_TOKENS else f"ntl-glmll{cut}-{tag}") if seed is None else \
        f"ntl-glmll{cut}s{seed}-{tag}"
    if prefix:   # a seed only with prefix R (exp088f's cross-run check: new decode neighbours, the stage's cut)
        assert not pool and (seed is None and (cut == MAX_TEXT_TOKENS or prefix_o or prefix_x) or seed is not None and prefix_r)
        name = f"ntl-glmllp{'c' if prefix_c else 'r' if prefix_r else 't' if prefix_t else 'o' if prefix_o else 'x' if prefix_x else ''}-{tag}"
        if prefix_x:
            name = f"ntl-glmllpx{cut}-{tag}"
        if seed is not None:
            name = f"ntl-glmllpr{cut}s{seed}-{tag}"
    if pool:
        import pandas as pd
        name, datasets = f"ntl-glmllpool-{tag}", datasets + [POOL_DATASET]
        ids = pd.read_csv(HERE / "pool_rows_v17.csv").id.astype(str).tolist()
    md = (f"# {name}\n\nPer-token log-likelihood of every train passage under "
          f"{'GLM-5.3-Flash' if tag == 'flash' else 'GLM-5.3'}, for refitting the likelihood head of the GLM stage "
          "offline. The three code files are estopadilla's, from the V1 payload of his public "
          "[0.689](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4) (Apache 2.0), "
          "unchanged; `ntl-segrun` is his build ([ntl-glm-likelihood-train]"
          "(https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train)); the GGUF segments are jamesliebel's "
          f"mirrors. Settings as the test-time stage, cut at {cut} tokens."
          + ("" if seed is None else f" Train rows shuffled (seed {seed}) before scoring, so each passage shares its "
             "decode with other passages than in the unshuffled run.")
          + ("" if not pool else " The passages are exp053's 2,000 open-pool rows (kaggle/glmll/pool_rows_v17.csv), "
             "not the train rows."))
    if prefix:
        md = (f"# {name}\n\nPer-token log-likelihood of every train passage under "
              f"{'GLM-5.3-Flash' if tag == 'flash' else 'GLM-5.3'}, read after the user-turn prefix of estopadilla's "
              "public [0.716](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) "
              f"(prvsiyan's idea): `{PREFIX_C if prefix_c else PREFIX716['prefix']}` with the user turn "
              f"`{PREFIX716['user_template']}`"
              + (" (his prefix C, from section 3.4 of [0.717 | Robust GLM V1 on Two Bases](https://www.kaggle.com/code/"
                 "estopadilla/0-717-robust-glm-v1-on-two-bases-what-failed))" if prefix_c else "")
              + (", the user turn led by the request ntl-promptrec reconstructed from each passage (exp087's prefix R: "
                 f"`{USER_R}`)" if prefix_r else "")
              + (", with the tone named by the request ntl-promptrec reconstructed from each passage (exp089's "
                 f"prefix T: `{USER_T}`, {{rec}} = ' in a <tone> tone' or empty)" if prefix_t else "")
              + (", the user turn led by the request ntl-promptrec reconstructed from each passage with its tone or "
                 f"style clause cut (exp091's prefix X: `{USER_R}`, {{rec}} = the topic-only request)" if prefix_x else "")
              + (f". Here instead (exp088's view O) the test-time stage's own prefix `{PREFIX_O}` with no user turn, "
                 "read with that notebook's runner and binary" if prefix_o else "")
              + ("" if seed is None else f"; train rows shuffled (seed {seed}) before scoring, so each passage shares "
                 "its decode with other passages than in the unshuffled run") + ". The three "
              "code files are that notebook's V1 payload, unchanged; `ntl-segrun` is its build "
              "([ntl-glm-prefix-ab](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)); the GGUF segments "
              f"are jamesliebel's mirrors. Cut at {cut} tokens, so every shorter cut can be rebuilt offline.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": md}]
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                  "source": "import os\nos.makedirs('/kaggle/temp/glmll', exist_ok=True)"})
    for f in ("segio.py", "features.py", "run_pipeline.py"):
        code = ((SRC716 if prefix else SRC) / f).read_text(encoding="utf-8")
        if (prefix_r or prefix_t or prefix_x) and f == "run_pipeline.py":
            assert code.count(REC_LINE) == 1
            code = code.replace(REC_LINE, REC_PATCH)
        cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                      "source": f"%%writefile /kaggle/temp/glmll/{f}\n" + code})
    run = RUN.format(tag=tag, pattern=pattern, n_seg=n_seg, max_tok=cut,
                     seed_line="" if seed is None else f"\nSEED = {seed}",
                     shuffle=POOL.format(ids=ids) if pool else REC_RUN + ("" if seed is None else SHUFFLE) if prefix_r
                     else TONE_RUN if prefix_t else TOPIC_RUN if prefix_x else "" if seed is None else SHUFFLE)
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                  "source": prefix_run(run, PREFIX_C if prefix_c else PREFIX_O if prefix_o else PREFIX716["prefix"],
                                       USER_R if prefix_r or prefix_x else USER_T if prefix_t else PREFIX716["user_template"])
                  if prefix else run})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": datasets, "competition_sources": ["name-that-llm"],
            "kernel_sources": (["estopadilla/ntl-glm-prefix-ab"] + ([PROMPTREC_KERNEL] if prefix_r or prefix_t or prefix_x else [])
                               if prefix
                               else ["estopadilla/ntl-glm-likelihood-train"]),
            "model_sources": [], "docker_image": DOCKER716 if prefix else DOCKER, "machine_shape": "NvidiaTeslaT4",
            "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells")


if __name__ == "__main__":
    import sys
    cut = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] not in ("pool", "prefix", "prefixc", "prefixr",
                                                                                   "prefixt", "prefixo", "prefixx") \
        else MAX_TEXT_TOKENS
    if sys.argv[1:2] == ["pool"]:
        for t in MODELS:
            build(t, 160, pool=True)
    elif sys.argv[1:2] == ["prefixr"] and len(sys.argv) == 5:   # prefixr glm53 <cut> <seed>: a shuffled GLM-5.3 R run
        build(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), prefix=True, prefix_r=True)
    elif sys.argv[1:2] == ["prefixr"]:
        for t in (["flash"] + (["glm53"] if "glm53" in sys.argv[2:] else [])):
            build(t, prefix=True, prefix_r=True)
    elif sys.argv[1:2] == ["prefixt"]:
        build("flash", prefix=True, prefix_t=True)
    elif sys.argv[1:2] == ["prefixx"]:   # both models, cut 160
        for t in MODELS:
            build(t, 160, prefix=True, prefix_x=True)
    elif sys.argv[1:2] == ["prefixo"]:
        build("flash", 160, prefix=True, prefix_o=True)
    elif sys.argv[1:2] == ["prefixc"]:
        build("flash", prefix=True, prefix_c=True)
    elif sys.argv[1:2] == ["prefix"]:
        for t in MODELS:
            build(t, prefix=True)
    elif len(sys.argv) > 2:   # a shuffled view: GLM-5.3 only (Flash moves 0.005 nats per token from the stage at 160)
        build("glm53", cut, int(sys.argv[2]))
    else:
        for t in MODELS:
            build(t, cut)
