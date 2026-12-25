"""Dry run of tpu_run.py on 8 simulated CPU devices with a tiny model and synthetic data."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
import numpy as np, pandas as pd
repo = Path('/Users/ofm/Desktop/Kaggle/Name-that-LLM'); sys.path.insert(0, str(repo/'tests')); sys.path.insert(0, str(repo/'kaggle/bicluster'))
import test_bicl_reader as T, test_tpu_cluster as X
kind = sys.argv[1] if len(sys.argv) > 1 else 'mistral'
root = Path(tempfile.mkdtemp()); spec, *_ = X._make(root, kind); L = T.LABELS; rng = np.random.default_rng(0)
def text(c, n=None): return ' '.join([f'w{c + 5}'] * 3 + [f'w{i}' for i in rng.integers(0, 60, n or rng.integers(3, 8))]) + f' w{rng.integers(60)}'
rows = [dict(text=text(m) + ' ' + ' '.join(f'w{i}' for i in rng.integers(0, 60, 30)), model=L[m], prompt_canon=f'p{p}' if p < 90 else '', prompt_group=f'src:file:{p}' if p < 100 else ('src:whole' if p < 110 else None),
             source_dataset='kirderf/x' if p % 17 == 0 else 'a/b', evidence='label only' if p % 5 == 0 else 'route only') for p in range(120) for m in rng.permutation(18)[:rng.integers(2, 18)]]
d = pd.DataFrame(rows); d.to_parquet(root/'pool.parquet')
e = pd.DataFrame([dict(text=text(m) + ' ' + ' '.join(f'w{i}' for i in rng.integers(0, 60, 30)), model=L[m], prompt_id=f'z{p}') for p in range(30) for m in rng.permutation(18)[:6]]); e.to_parquet(root/'orig.parquet')
d = pd.concat([d, e.drop(columns='prompt_id').assign(prompt_canon='', prompt_group='src:whole', source_dataset='new/one', evidence='route only')]); d.to_parquet(root/'pool.parquet')
pd.DataFrame([dict(source_dataset=s, model=m, mean=0.2, usual=0.3, bad=False) for s in ('a/b', 'new/one') for m in L]).to_csv(root/'check.csv', index=False)
pd.DataFrame([dict(id=f't{p}_{m}', prompt_id=f'p{p:03d}', text=text(m), model=L[m]) for p in range(20) for m in range(18)]).to_csv(root/'train.csv', index=False)
pd.DataFrame([dict(id=f'v{p}_{m}', cluster=f'c{p}', text=text(m), model=L[m]) for p in range(8) for m in range(18)]).to_parquet(root/'vault.parquet')
fr = pd.DataFrame([dict(id=f'f{i:05d}', prompt_id=f'q{i // 3}', model=L[int(rng.integers(12))]) for i in range(60)]); fr['text'] = [text(L.index(m)) for m in fr.model]
fr[['id', 'text']].to_csv(root/'test.csv', index=False); fr[['id', 'prompt_id', 'model']].to_csv(root/'truth.csv', index=False)
x = pd.DataFrame([dict(text=text(m) + ' ' + ' '.join(f'w{i}' for i in rng.integers(0, 60, 30)), model=L[m], prompt_key=(f'C:p{p}' if p < 20 else f'H:{p}'), source_dataset='extra/one', fidelity=0.2 if m == 3 else 1.1) for p in range(40) for m in rng.permutation(18)[:3]]); x.to_parquet(root/'extra.parquet')
q = pd.DataFrame([dict(id=f'j{p}_{m}', cluster=f'k{p}', group=p * 6 + m // 3, text=text(m), model=L[m]) for p in range(6) for m in range(18)]); q['text_raw'] = q.text + ' w1 w2'; q.to_parquet(root/'stack.parquet')
k = pd.DataFrame([dict(text=text(m) + ' ' + ' '.join(f'w{i}' for i in rng.integers(0, 60, 30)), model=L[m], prompt_key=f'K:{p}', source_dataset='kirderf/more', fidelity=1.0) for p in range(20) for m in rng.permutation(18)[:4]]); k.to_parquet(root/'more.parquet')
import hashlib
every = pd.concat([d.text, x.text, k.text]).tolist()
hs = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), 'little') for t in every], np.uint64); sc = rng.normal(size=len(every)).astype(np.float32)
o = np.argsort(hs); np.savez(root/'style.npz', h=hs[o][:-20], s=sc[o][:-20])
P = [f'p{p:03d}' for p in range(20)]; json.dump({'a': [P[i::5] for i in range(5)], 'b': [P[i * 4:i * 4 + 4] for i in range(5)]}, open(root/'folds.json', 'w'))
np.savez(root/'terms.npz', ids=fr.id.values.astype('U'), groups=np.arange(60) // 3)
a = dict(t0=time.time(), deadline_s=float(sys.argv[2]) if len(sys.argv) > 2 else 900, out=str(root/'out'), base=spec['path'], ckpt=spec['ckpt'], pool=str(root/'pool.parquet'), vault=str(root/'vault.parquet'), train_csv=str(root/'train.csv'),
         fresh_test=str(root/'test.csv'), fresh_truth=str(root/'truth.csv'), fresh_terms=str(root/'terms.npz'), exclude_sources=['kirderf/', 'coltondowning/'], max_pass_len=12, class_power=1.0, fidelity_clip=[0.7, 1.3], new_sources=['new/'], old_keep=0.5, regroup={'new/one': str(root/'orig.parquet')}, label_check=str(root/'check.csv'),
         rows=2, length=96, slots=16, dropout=0.1, smoothing=0.05, wd=0.01, lr=3e-3, head_lr=2e-2, lr2=1e-3, head_lr2=3e-3, ema=0.95, official_copies=1, stage2_passes=2, max_passes=5.0, eval_at=[0.5], cpu_test=True, seed=0, extra_pool=str(root/'extra.parquet'), impostor=0.03, distinct=True, extra_min=0.6, stack_rows=str(root/'stack.parquet'), soup=0.5, more_rows=str(root/'more.parquet'), style_file=str(root/'style.npz'), style_power=1.0, style_clip=[0.25, 4.0], least_chance=0.05,
         close_passages=300, close_power=2.0, close_official=1, close_lr=1e-3, close_head_lr=3e-3, folds=str(root/'folds.json'), fold_gap=float(os.environ.get('GAP', -1)))
r = subprocess.run([sys.executable, str(repo/'kaggle/bicluster/tpu_run.py'), json.dumps(a)], capture_output=True, text=True)
print(r.stdout[-6500:]); print(r.stderr[-2500:] if r.returncode else ''); print('exit', r.returncode, sorted(os.listdir(root/'out')) if (root/'out').exists() else '')
if r.returncode == 0:
    import torch; from transformers import AutoModel, AutoTokenizer; import bicl_reader
    rep = json.load(open(root/'out/report.json')); assert rep['done'] and rep['evals']['final']['fresh']['plain'] > rep['evals']['init']['fresh']['plain'] + 0.1, rep['evals']
    z = np.load(root/'out/eval_final.npz'); ck = root/'out/final'; bicl_reader.load_model = lambda p, log=print: AutoModel.from_pretrained(p).eval()
    ref = bicl_reader.predict(dict(name='x', path=spec['path'], ckpt=str(ck), labels=L, workers=1), fr.text.tolist(), np.arange(60) // 3, lambda *a: None)
    d = np.abs(ref['plain'] - z['fresh__plain']).max(); print('exported checkpoint in bicl_reader vs the trainer: max diff', d); assert d < 2e-2; 
    assert {'soup', 'final', 'init', 'stage1', 'close', 'all'} <= set(rep['evals']) and 'stack' in rep['evals']['soup'] and (root/'out/soup/adapter/adapter_model.safetensors').is_file()
    from safetensors.torch import load_file
    a0, a1, a2 = (load_file(str(d) + '/adapter/adapter_model.safetensors') for d in (spec['ckpt'], root/'out/all', root/'out/soup'))
    e = max(float((a2[k].float() - (a0[k].float() + a1[k].float()) / 2).abs().max()) for k in a0); print('average of the published and the final adapter: max error', e); assert e < 1e-5
    print({k: {n: round(w['plain'], 3) for n, w in v.items()} for k, v in rep['evals'].items()}); print('SIM OK')
