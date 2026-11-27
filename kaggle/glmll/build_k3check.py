"""ntl-k3check: the exp076 Kimi-K3 stage's GPU code path (kaggle/nlm/k3_src/k3_stage.py) on 64 train passages that
teddybrown414's run scored (30 kimi-k3, 2 of each of the other 17 classes), on the public 0.720's docker image and
our ntl-k3bin build: Kimi-K3 per-token scores (to compare with his train scores: build and decode parity, and the
per-text cost at 160 tokens), Qwen3-4B-Base (= ntl-refll) and Qwen3.8-27B NF4 (= ntl-q38ll) on the same passages, each
in its own process with its time logged. Private, internet off, T4 x2.

    python kaggle/glmll/build_k3check.py <kimi_k3_train_scores.npz>     # writes kaggle/glmll/ntl-k3check/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
SEGS = ["xerneas/kimik3-q1-ntl-segs-a", "xerneas/kimik3-q1-ntl-segs-b", "xerneas/kimik3-q1-ntl-segs-c"]
ASSETS = "lightningv08/ntl-olmo2-native24-final-inference-assets"
Q4B = "qwen-lm/qwen-3/Transformers/4b-base/1"
NAME = "ntl-k3check"

RUN = '''import glob, json, os, subprocess, sys, time
import pandas as pd
T0 = time.time()
os.makedirs('/kaggle/temp', exist_ok=True)
IDS = {ids}
DATA = next(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'name-that-llm' in p)
df = pd.read_csv(os.path.join(DATA, 'train.csv')).set_index('id').loc[IDS]
OUT = '/kaggle/working/check'
os.makedirs(OUT, exist_ok=True)
json.dump(df.text.fillna('').astype(str).tolist(), open('/kaggle/temp/texts.json', 'w'))
df.reset_index()[['id', 'model']].to_csv(f'{{OUT}}/rows.csv', index=False)
subprocess.run('nvidia-smi; df -h /kaggle/temp; free -g', shell=True)
times = {{}}


def step(name, cmd, env=None, timeout=None):
    t = time.time()
    try:
        r = subprocess.run(cmd, env=env, timeout=timeout)
        times[name] = dict(rc=r.returncode, s=round(time.time() - t))
    except subprocess.TimeoutExpired:
        times[name] = dict(rc='timeout', s=round(time.time() - t))
    print(name, times[name], flush=True)
    json.dump(times, open(f'{{OUT}}/times.json', 'w'), indent=1)


q4b = os.path.dirname(sorted(glob.glob('/kaggle/input/**/4b-base/**/config.json', recursive=True))[0])
step('q4b', [sys.executable, '/kaggle/working/k3_stage.py', 'q4b', '--model', q4b, '--texts', '/kaggle/temp/texts.json',
             '--out', f'{{OUT}}/q4b.npz'], timeout=600)
root = next(p for p in glob.glob('/kaggle/input/**/name-that-llm-artifacts', recursive=True) if os.path.isdir(p + '/qwen38-27b-nf4'))
t = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check', '-q',
                '--target', '/kaggle/temp/q38py', *sorted(glob.glob(root + '/qwen38-offline-linux/*.whl'))], check=True)
times['q38_wheels_s'] = round(time.time() - t)
step('q38', [sys.executable, '/kaggle/working/k3_stage.py', 'q38', '--model', root + '/qwen38-27b-nf4', '--texts',
             '/kaggle/temp/texts.json', '--out', f'{{OUT}}/q38.npz'], env=dict(os.environ, PYTHONPATH='/kaggle/temp/q38py'),
     timeout=900)
import shutil
k3bin = '/kaggle/temp/k3-bin'   # input mounts may drop the executable bit
shutil.copytree(os.path.dirname(sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))[0]), k3bin)
os.chmod(k3bin + '/ntl-segrun', 0o755)
step('k3', [sys.executable, '/kaggle/working/k3_stage.py', 'k3', '--bin', k3bin, '--texts', '/kaggle/temp/texts.json',
            '--out', f'{{OUT}}/k3.npz', '--work', '/kaggle/temp/k3-work', '--deadline', str(time.time() + 3000)],
     timeout=3100)
times['total_s'] = round(time.time() - T0)
json.dump(times, open(f'{{OUT}}/times.json', 'w'), indent=1)
print(times, flush=True)
'''


def pick(k3_npz):
    with np.load(k3_npz, allow_pickle=False) as z:
        scored = set(z["ids"].tolist())
    train = pd.read_csv(ROOT / "data/raw/train.csv") if (ROOT / "data/raw/train.csv").exists() else None
    if train is None:
        sys.path.insert(0, str(ROOT / "src"))
        from ntl.data import load_train
        train = load_train()
    train = train[train.id.astype(str).isin(scored)]
    rng = np.random.default_rng(76)
    ids = list(rng.choice(sorted(train[train.model == "kimi-k3"].id), 30, replace=False))
    for m in sorted(set(train.model) - {"kimi-k3"}):
        ids += list(rng.choice(sorted(train[train.model == m].id), 2, replace=False))
    return [str(i) for i in ids]


def build(k3_npz):
    ids = pick(k3_npz)
    assert len(ids) == 64 and len(set(ids)) == 64
    module = (ROOT / "kaggle/nlm/k3_src/k3_stage.py").read_text(encoding="utf-8")
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {NAME}\n\nexp076's Kimi-K3 stage code path on 64 train passages (Kimi-K3, Qwen3-4B-Base, Qwen3.8-27B "
              "NF4): parity with the train-time scores and the per-text cost. Private."},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": "%%writefile /kaggle/working/k3_stage.py\n" + module},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": RUN.format(ids=json.dumps(ids))}]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": SEGS + [ASSETS], "competition_sources": ["name-that-llm"],
            "kernel_sources": ["omerfarukmerey/ntl-k3bin"], "model_sources": [Q4B], "docker_image": DOCKER,
            "machine_shape": "NvidiaTeslaT4", "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME}: {len(cells)} cells, {len(ids)} passages")


if __name__ == "__main__":
    build(sys.argv[1])
