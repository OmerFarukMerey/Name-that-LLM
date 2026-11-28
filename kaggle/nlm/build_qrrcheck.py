"""GPU check for build_qrr (exp090), on the upstream's Docker image with the stage's binary: the two new pieces the
commit run never executes.
  (a) the request pass: v1_promptrec.py (byte-identical to the fork's) on 48 train texts with Qwen3-8B; how many
      requests match ntl-promptrec's (same prompt and decoding, other batch neighbours), and its time per text.
  (b) the merged pass: the patched run_pipeline.py on 24 B rows + the same 24 texts as R rows (id + '#r', with
      ntl-promptrec's requests), GLM-5.3-Flash at the stage's cut; each row's tokens and scores against the train
      runs (B rows vs ntl-glmllp-flash, R rows vs ntl-glmllpr-flash: Flash is deterministic across runs, so only the
      decode shape should move them).

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_qrrcheck.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "kaggle" / "glmll")]
import build_glmll as G  # noqa: E402
import build_qrr as Q  # noqa: E402
import build_promptrec as PR  # noqa: E402
from build_qr730 import META  # noqa: E402

NAME = "ntl-qrrcheck"

RUN = r'''import glob, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd
subprocess.run('nvidia-smi -L; free -g', shell=True)
TRAIN = next(p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'name-that-llm' in p)
df = pd.read_csv(TRAIN, dtype={'id': str})
sample = df.sample(n=48, random_state=90)
REQ = json.load(open(next(p for p in glob.glob('/kaggle/input/**/promptrec.json', recursive=True)), encoding='utf-8'))
# (a) the request pass, as the stage runs it
q = sorted(p for p in glob.glob('/kaggle/input/**/qwen-3/**/8b/**/config.json', recursive=True)
           if json.load(open(p)).get('architectures') == ['Qwen3ForCausalLM'])
print('qwen3-8b:', q, flush=True)
sample[['id', 'text']].to_csv('/kaggle/temp/q.csv', index=False)
t = time.time()
r = subprocess.run([sys.executable, '/kaggle/temp/v1_promptrec.py', '--model', os.path.dirname(q[0]), '--csv', '/kaggle/temp/q.csv',
                    '--out', '/kaggle/temp/q.json'], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-3000:], f'exit {r.returncode} after {time.time() - t:.0f} s', flush=True)
rec = json.load(open('/kaggle/temp/q.json', encoding='utf-8'))
same = [rec[i] == REQ[i] for i in sample.id]
print(f'(a) requests identical to ntl-promptrec: {sum(same)} / {len(same)}', flush=True)
for i in [i for i, s in zip(sample.id, same) if not s][:6]:
    print('  train:', REQ[i], '\n  now:  ', rec[i], flush=True)
# (b) the merged pass: B rows, then the same texts as R rows with ntl-promptrec's requests
PREFIX, USER = __PREFIX__, __USER__
segs = {}
for p in sorted(glob.glob('/kaggle/input/**/flash_iq3xxs-seg*-of-06-*.gguf', recursive=True)):
    segs.setdefault(os.path.basename(p), p)
assert len(segs) == 6, sorted(segs)
SEGDIR = '/kaggle/temp/segs_flash'
os.makedirs(SEGDIR, exist_ok=True)
for n, p in segs.items():
    os.symlink(p, os.path.join(SEGDIR, n))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
art = sorted(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True)
             if sha(p) == __BIN__)[0]
BIN = '/kaggle/temp/ntl-bin'
os.makedirs(BIN, exist_ok=True)
shutil.copyfile(os.path.join(art, 'ntl-segrun'), os.path.join(BIN, 'ntl-segrun'))
os.chmod(os.path.join(BIN, 'ntl-segrun'), 0o755)
s24 = sample.head(24)
qr = s24[['id', 'text']].copy(); qr['id'] = qr['id'] + '#r'
pd.concat([s24[['id', 'text']], qr], ignore_index=True).to_csv('/kaggle/temp/m.csv', index=False)
json.dump([''] * 24 + [REQ[i] + ' ' for i in s24.id], open('/kaggle/temp/rec_rows.json', 'w', encoding='utf-8'))
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(art, 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
           NTL_REC_ROWS='/kaggle/temp/rec_rows.json')
OUT = '/kaggle/working/out'
os.makedirs(OUT, exist_ok=True)
t = time.time()
r = subprocess.run([sys.executable, '-u', '/kaggle/temp/glmll/run_pipeline.py', '--bin', BIN, '--segs', SEGDIR + '/*.gguf',
                    '--csv', '/kaggle/temp/m.csv', '--out', OUT, '--tag', 'flash', '--work', '/kaggle/temp/work',
                    '--seq-batch', '8', '--state-dtype', 'auto', '--max-text-tokens', '160', '--prefix', PREFIX,
                    '--user-template', USER], env=env)
print(f'(b) merged Flash pass: exit {r.returncode} after {time.time() - t:.0f} s', flush=True)


def scores(d):
    order = pd.read_csv(os.path.join(d, 'flash_features.csv'), dtype={'id': str}, usecols=['id', 'n_tok'])
    with np.load(os.path.join(d, 'flash_scores.npz'), allow_pickle=True) as z:
        off, sc = z['offsets'], z['scores']
    return {i: sc[off[k]:off[k + 1]] for k, i in enumerate(order.id)}


now = scores(OUT)
ref_b = scores(os.path.dirname(next(p for p in glob.glob('/kaggle/input/**/flash_features.csv', recursive=True) if 'glmllp-flash' in p)))
ref_r = scores(os.path.dirname(next(p for p in glob.glob('/kaggle/input/**/flash_features.csv', recursive=True) if 'glmllpr-flash' in p)))
for tag, ref, suf in (('B', ref_b, ''), ('R', ref_r, '#r')):
    d, first, ntok = [], [], []
    for i in s24.id:
        a, b = now[i + suf], ref[i]
        k = min(len(a), 160)
        ntok.append(len(a) == min(len(b), 160))
        d.append(np.abs(a[:k, 0] - b[:k, 0]))
        first.append(abs(a[0, 0] - b[0, 0]))
    d = np.concatenate(d)
    print(f'(b) {tag} rows vs the train run: token count equal {np.mean(ntok):.3f}; |lp diff| median {np.median(d):.4f} '
          f'p90 {np.quantile(d, 0.9):.4f} max {d.max():.3f}; first token median {np.median(first):.4f} max {max(first):.3f}', flush=True)
'''


def build():
    up = json.loads(META.read_text(encoding="utf-8"))
    src = Q.payload_file("run_pipeline.py").decode()
    assert src.count(Q.USERS_LINE) == 1
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {NAME}\n\n" + __doc__.split("\n\n")[0]},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": "import os\nos.makedirs('/kaggle/temp/glmll', exist_ok=True)"},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": "%%writefile /kaggle/temp/v1_promptrec.py\n" + PR.PROMPTREC.format(ask=PR.ASK) + Q.PROMPTREC_MAIN}]
    for f, code in (("segio.py", Q.payload_file("segio.py").decode()), ("features.py", Q.payload_file("features.py").decode()),
                    ("run_pipeline.py", src.replace(Q.USERS_LINE, Q.USERS_RR))):
        cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                      "source": f"%%writefile /kaggle/temp/glmll/{f}\n" + code})
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                  "source": RUN.replace("__PREFIX__", repr(G.PREFIX716["prefix"])).replace("__USER__", repr(G.PREFIX716["user_template"]))
                  .replace("__BIN__", repr(G.BIN716))})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    m = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python",
         "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
         "dataset_sources": ["jamesliebel/glm53-flash-iq3xxs-segs-mirror"], "competition_sources": ["name-that-llm"],
         "kernel_sources": ["estopadilla/ntl-glm-prefix-ab", "omerfarukmerey/ntl-promptrec",
                            "omerfarukmerey/ntl-glmllp-flash", "omerfarukmerey/ntl-glmllpr-flash"],
         "model_sources": ["qwen-lm/qwen-3/Transformers/8b/1"], "docker_image": up["docker_image"],
         "machine_shape": "NvidiaTeslaT4", "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME}: {len(cells)} cells")


if __name__ == "__main__":
    build()
