"""Dry run of tpu_run.py on 8 simulated CPU devices with a tiny model and synthetic data."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
import numpy as np, pandas as pd
repo = Path('/Users/ofm/Desktop/Kaggle/Name-that-LLM'); sys.path.insert(0, str(repo/'tests')); sys.path.insert(0, str(repo/'kaggle/bicluster'))
import test_bicl_reader as T, test_tpu_cluster as X
import test_tpu_hybrid as X
from tokenizers import Tokenizer, models, pre_tokenizers
root = Path(tempfile.mkdtemp()); model, base, ck, sd, order, _, _ = X._make(root); L = X.LABELS; rng = np.random.default_rng(0)
class T: LABELS = L
from safetensors.torch import load_file as _lf, save_file as _sf
F = float(os.environ.get('SHRINK', 0.25))                     # a well-conditioned toy (hybrid_bf16b.py): smaller matrices, a small head
_p = str(base/'model.safetensors'); _s = _lf(_p)
for _k in _s:
    if _s[_k].ndim >= 2 and 'embed' not in _k and 'conv1d' not in _k: _s[_k] = (_s[_k] * F).contiguous()
_sf(_s, _p); _q = str(ck/'adapter_model.safetensors'); _a = _lf(_q)
for _k in _a: _a[_k] = _a[_k] * (0.05 if 'score' in _k else F)
_sf(_a, _q)
model.load_state_dict({k.replace('model.language_model.', ''): v for k, v in _s.items()})
tk = Tokenizer(models.WordLevel({**{f'<s{i}>': i for i in range(5)}, '<|im_start|>': 5, **{f'w{i}': i + 6 for i in range(91)}}, unk_token='<s0>')); tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit(); tk.save(str(base/'tokenizer.json'))
spec = dict(path=str(base), ckpt=str(ck))
def text(c, n=None): return ' '.join(f'w{c + 5} w{i}' for i in rng.integers(30, 70, n or rng.integers(4, 7)))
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
# exp135: near-twin prompts and the labelled answers to look up for the judged passages
kp = [f'C:p{p}' for p in range(90)]; np.savez(root/'near.npz', keys=np.array(kp), neighbours=np.array([[(p + j) % 90 for j in (1, 2, 3)] for p in range(90)]), sim=np.full((90, 3), .5))
base_rows = d[(d.source_dataset == 'a/b') & (d.prompt_canon != '')].reset_index(drop=True); hh = lambda t: int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), 'little')
er = {}
for nm, m_ in (('fresh', 60), ('official', 360), ('stack', 108)):
    qq, rr, h_ = [], [], []
    for i in range(m_):
        if i % 10 == 9: continue                                # a passage without twins
        for k_, pr in enumerate(rng.choice(base_rows.prompt_canon.unique(), 2, replace=False)):
            for t_ in base_rows.text[base_rows.prompt_canon == pr]: qq.append(i), rr.append(k_), h_.append(hh(t_))
    er.update({f'{nm}__q': np.array(qq), f'{nm}__rank': np.array(rr), f'{nm}__h': np.array(h_, np.uint64), f'{nm}__n': np.int64(m_), f'{nm}__close': np.zeros(len(qq))})
np.savez(root/'refs.npz', **er)
np.savez(root/'terms.npz', ids=fr.id.values.astype('U'), groups=np.arange(60) // 3)
a = dict(t0=time.time(), deadline_s=float(sys.argv[2]) if len(sys.argv) > 2 else 900, out=str(root/'out'), base=spec['path'], ckpt=spec['ckpt'], pool=str(root/'pool.parquet'), vault=str(root/'vault.parquet'), train_csv=str(root/'train.csv'),
         fresh_test=str(root/'test.csv'), fresh_truth=str(root/'truth.csv'), fresh_terms=str(root/'terms.npz'), exclude_sources=['kirderf/', 'coltondowning/'], max_pass_len=12, class_power=1.0, fidelity_clip=[0.7, 1.3], new_sources=['new/'], old_keep=0.5, regroup={'new/one': str(root/'orig.parquet')}, label_check=str(root/'check.csv'),
         rows=2, length=128, slots=16, dropout=0.05, smoothing=0.05, wd=0.01, lr=3e-3, head_lr=2e-2, lr2=1e-3, head_lr2=3e-3, ema=0.95, official_copies=1, stage2_passes=2, max_passes=14.0, eval_at=[0.5], cpu_test=True, seed=0, extra_pool=str(root/'extra.parquet'), impostor=0.03, distinct=True, extra_min=0.6, stack_rows=str(root/'stack.parquet'), soup=0.5, more_rows=str(root/'more.parquet'), style_file=str(root/'style.npz'), style_power=1.0, style_clip=[0.25, 4.0], least_chance=0.05,
         panel=float(os.environ.get('PANEL', 0.5)), close_passages=300, close_power=2.0, close_official=1, close_lr=1e-3, close_head_lr=3e-3, near_file=str(root/'near.npz'), near_min=.3, near_p=.3, eval_refs=str(root/'refs.npz'), show_p=.5, show_min=.2, show_most=5, marks=[f'w{i}' for i in range(71, 90)], families=[i // 3 for i in range(18)],
         shown_sets=dict(mid=['fresh'], stage1=['fresh', 'official'], final=['fresh', 'official'], all=['fresh', 'stack']), folds=str(root/'folds.json'), fold_gap=float(os.environ.get('GAP', -1)),
         sets=dict(init=['fresh', 'exam', 'official'], mid=['fresh', 'official'], stage1=['fresh', 'official'], close=['fresh', 'official'], final=['fresh', 'official'], all=['fresh', 'exam', 'stack'], soup=['fresh', 'exam', 'stack']))
r = subprocess.run([sys.executable, str(repo/'kaggle/bicluster/tpu_run.py'), json.dumps(a)], capture_output=True, text=True)
print(r.stdout[-6500:]); print(r.stderr[-2500:] if r.returncode else ''); print('exit', r.returncode, sorted(os.listdir(root/'out')) if (root/'out').exists() else '')
if r.returncode == 0:
    from safetensors.torch import load_file
    rep = json.load(open(root/'out/report.json')); assert rep['done'] and rep['evals']['final']['fresh']['plain'] > rep['evals']['init']['fresh']['plain'] + 0.3, rep['evals']
    z = np.load(root/'out/eval_final.npz'); new = load_file(str(root/'out/final/adapter_model.safetensors')); ids = [tk.encode(t).ids[:12] for t in fr.text]
    ref = X._reference(model, new, np.arange(18), [X._sequence([i], ids) for i in range(60)])
    d = np.abs(np.stack([ref[i] for i in range(60)]) - z['fresh__cent']).max(); print('exported adapter in transformers vs the trainer (single passages): max diff', d); assert d < 3e-2
    Q_ = tk.token_to_id('w89'); cfg_ = json.load(open(root/'out/final/adapter_config.json')); assert cfg_['unknown'] == Q_ and list(cfg_['names']) == sorted(cfg_['names']) and len(cfg_['names']) == 18
    def _seq(cl):
        q_, e_ = [], []
        for m_, i_ in enumerate(cl):
            q_ += ([Q_, X.SEP] if m_ else []) + ids[i_]; e_.append((i_, len(q_) - 1))
        return q_, e_
    fwd, rev = (X._reference(model, new, np.arange(18), [_seq(list(range(g * 3, g * 3 + 3))[::o]) for g in range(20)]) for o in (1, -1))
    m = np.stack([(fwd[i] + rev[i]) / 2 for i in range(60)]); m -= np.logaddexp.reduce(m, 1, keepdims=True); d = np.abs(m - z['fresh__plain']).max(); print('in company, both orders: max diff', d); assert d < 3e-2
    a1, a2 = load_file(str(root/('out/all' if (root/'out/all').exists() else 'out/final')/'adapter_model.safetensors')), load_file(str(root/'out/soup/adapter_model.safetensors')); a0 = load_file(str(ck/'adapter_model.safetensors'))
    e = max(float((a2[k].float() - (a0[k].float() + a1[k].float()) / 2).abs().max()) for k in a0 if 'score' not in k); print('average of the published and the final adapter: max error', e); assert e < 1e-5
    assert np.abs(z['fresh__fwd'] - (lambda m: m)(z['fresh__fwd'])).max() == 0 and set(z['fresh__ahead']) == {0, 1, 2}, z['fresh__ahead']
    sh = rep['evals']['final']['fresh']; print('with labelled twins:', {k_: round(v_, 3) for k_, v_ in sh.items() if 'has' in k_ or 'shown' in k_}); assert sh['has'] > 0.85 and z['fresh__shown'].shape == (60, 18) and not z['fresh__shown'][~z['fresh__has']].any()
    print({k: {n: (round(w['plain'], 3), round(w['twin'], 3)) for n, w in v.items()} for k, v in rep['evals'].items()}); print('SIM OK')
