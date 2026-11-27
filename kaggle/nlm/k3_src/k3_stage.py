"""Ours (Name-that-LLM experiments/exp076_kimi_k3_stage.py): a Kimi-K3 likelihood stage.

Kimi-K3 is one of the 18 classes and its weights are open. On the test rows the stack leans kimi-k3 on (P(kimi-k3) >
T_MIN) outside the GLM stage's queue (top 30% by GLM mass), the passage is scored under Kimi-K3 (unsloth UD-Q1_0 in
xerneas' 23 ntl-segrun segments, teddybrown414's prefix: an empty user turn and an empty thinking channel) and under
Qwen3-4B-Base (and Qwen3.8-27B NF4 when there is time); an 18-class head on the K3 per-text features and their
contrasts to the references (fitted here on teddybrown414's train scores of 1,934 passages) is added to the stack's
log-probs as zl + W / T' ll, as the GLM stage adds its own (T' = the temperature that gives zl the GLM member's
entropy_ref). Out of fold, after the whole public 0.720 post-processing, this adds +0.006 to +0.008 (kimi-k3 recall
0.44 -> 0.53-0.55).

CLI (each GPU step in its own process, so the GPUs are free again when it ends):
    python k3_stage.py k3 --bin B --texts T.json --out O.npz --work W [--deadline UNIX_TIME]
    python k3_stage.py q4b --model M --texts T.json --out O.npz
    python k3_stage.py q38 --model M --texts T.json --out O.npz      (needs the Qwen3.8 wheels on PYTHONPATH)
"""
import argparse
import glob
import json
import os
import re
import struct
import subprocess
import threading
import time

import numpy as np

CUT = 160
K3_PREFIX = ('<|open|>message role="user"<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"'
             '<|sep|><|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>')
Q38_PREFIX = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
SEG_GLOB = '/kaggle/input/**/kimik3-q1-seg*-of-23-*.gguf'
NAMES = ['n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min',
         'ent_mean', 'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20',
         'rank_ge100', 'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
DIFF = ['lp_mean', 'lp_q50', 'ent_mean', 'fdg', 'z_mean', 'logrank_mean', 'top1', 'bpc']
GBM = dict(max_depth=2, learning_rate=0.1, max_iter=150, l2_regularization=1.0, random_state=0)
GLM = ('glm-5.3', 'glm-5.3-flash')
# relative segment times of teddybrown414's first train chunk (900 texts): later segments carry a wider state
PROFILE = np.array([283, 358, 356, 367, 383, 402, 414, 435, 449, 458, 483, 483, 490, 515, 522, 569, 591, 611, 606, 618,
                    616, 625, 676], dtype=np.float64)


def log(*a):
    print('[k3]', *a, flush=True)


# ---- ntl-segrun's binary files (transcribed from estopadilla's segio.py) ----
def write_texts(path, texts):
    with open(path, 'wb') as f:
        f.write(b'NTLT')
        f.write(struct.pack('<I', len(texts)))
        for t in texts:
            b = t.encode('utf-8')
            f.write(struct.pack('<I', len(b)))
            f.write(b)


def write_tokens(path, seqs):
    with open(path, 'wb') as f:
        f.write(b'NTLK')
        f.write(struct.pack('<I', len(seqs)))
        for ids, n_prefix in seqs:
            ids = np.asarray(ids, dtype='<i4')
            f.write(struct.pack('<II', len(ids), n_prefix))
            f.write(ids.tobytes())


def read_tokens(path):
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLK'
        (n,) = struct.unpack('<I', f.read(4))
        for _ in range(n):
            nt, npre = struct.unpack('<II', f.read(8))
            out.append((np.frombuffer(f.read(4 * nt), dtype='<i4'), npre))
    return out


def read_scores(path):
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLP'
        n, nf = struct.unpack('<II', f.read(8))
        for _ in range(n):
            (ns,) = struct.unpack('<I', f.read(4))
            out.append(np.frombuffer(f.read(4 * ns * nf), dtype='<f4').reshape(ns, nf).copy())
    return out


# ---- GGUF headers and the last segment's GPU split (transcribed from teddybrown414's kimi_score_kernel.py) ----
def _gguf_header(f):
    assert f.read(4) == b'GGUF'
    _v, nt, nkv = struct.unpack('<IQQ', f.read(20))
    return nt, nkv


def _rstr(f):
    (n,) = struct.unpack('<Q', f.read(8))
    return f.read(n).decode('utf-8', 'replace')


_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip(f, t):
    if t == 8:
        _rstr(f)
    elif t == 9:
        it, n = struct.unpack('<IQ', f.read(12))
        if it in _SIZES:
            f.seek(_SIZES[it] * n, 1)
        else:
            for _ in range(n):
                _skip(f, it)
    else:
        f.seek(_SIZES[t], 1)


def gguf_u32(path, key):
    with open(path, 'rb') as f:
        _nt, nkv = _gguf_header(f)
        for _ in range(nkv):
            k = _rstr(f)
            (t,) = struct.unpack('<I', f.read(4))
            if k == key and t == 4:
                return struct.unpack('<I', f.read(4))[0]
            _skip(f, t)
    return None


def gguf_tensors(path):
    """[(name, n_bytes)] from a GGUF header (sizes from offset differences)."""
    with open(path, 'rb') as f:
        nt, nkv = _gguf_header(f)
        align = 32
        for _ in range(nkv):
            k = _rstr(f)
            (t,) = struct.unpack('<I', f.read(4))
            if k == 'general.alignment' and t == 4:
                (align,) = struct.unpack('<I', f.read(4))
            else:
                _skip(f, t)
        infos = []
        for _ in range(nt):
            name = _rstr(f)
            (nd,) = struct.unpack('<I', f.read(4))
            f.seek(8 * nd, 1)
            _ty, off = struct.unpack('<IQ', f.read(12))
            infos.append((name, off))
        data0 = -(-f.tell() // align) * align
    end = os.path.getsize(path) - data0
    infos.sort(key=lambda x: x[1])
    return [(n, (infos[i + 1][1] if i + 1 < len(infos) else end) - o) for i, (n, o) in enumerate(infos)]


def plan_ot1(path, target=12.6 * 2**30):
    """Tensors of a segment to put on GPU 1 so that neither T4 holds more than `target` bytes of weights, given
    split-mid's boundary m = s + (e - s + 1) // 2 (layers [s, m) on GPU 0, the rest and the head on GPU 1)."""
    s, e = map(int, re.search(r'-L(\d+)-(\d+)\.gguf', path).groups())
    m = s + (e - s + 1) // 2
    ts = gguf_tensors(path)
    lay = lambda n: int(re.match(r'blk\.(\d+)\.', n).group(1)) if n.startswith('blk.') else None
    g0 = [(n, b) for n, b in ts if lay(n) is not None and lay(n) < m]
    c0 = sum(b for _, b in g0)
    c1 = sum(b for _, b in ts) - c0
    moved = []
    for n, b in sorted(g0, key=lambda x: ('_exps' in x[0], -lay(x[0]), -x[1])):
        if c0 <= target:
            break
        if c1 + b <= target:
            moved.append(n)
            c0 -= b
            c1 += b
    return moved


def segments():
    segs = sorted(glob.glob(SEG_GLOB, recursive=True), key=lambda p: int(re.search(r'seg(\d+)-of', p).group(1)))
    assert len(segs) == 23 and [int(re.search(r'seg(\d+)-of', p).group(1)) for p in segs] == list(range(23)), segs
    return segs


_PREFETCHED = {}


def prefetch(path):
    """Read a segment once, sequentially, in a daemon thread (page cache warm-up for the next mmap). The input mounts
    are gcsfuse: one sequential reader gets 130-400 MB/s, scattered reads ~3 MB/s (ntl-ioprobe), and ntl-segrun loads
    a segment's tensors out of file order, so it must start only after this read is done (wait_prefetched)."""
    if not path or path in _PREFETCHED:
        return

    def read():
        with open(path, 'rb', buffering=0) as f:
            buf = bytearray(16 << 20)
            while f.readinto(buf):
                pass
    t = threading.Thread(target=read, daemon=True)
    t.start()
    _PREFETCHED[path] = t


def wait_prefetched(path, timeout):
    """Block until the segment's sequential read is done (starting it if needed); returns the seconds waited."""
    t0 = time.time()
    prefetch(path)
    _PREFETCHED[path].join(max(timeout, 1.0))
    if _PREFETCHED[path].is_alive():
        raise TimeoutError(f'prefetch of {os.path.basename(path)} passed the deadline')
    return time.time() - t0


class EarlyFailure(RuntimeError):
    """ntl-segrun failed before its context was ready (out of GPU memory at this seq-batch)."""


def segrun(cmd, env, timeout, on_ready=None):
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env)
    timer = threading.Timer(max(timeout, 1.0), p.kill)
    timer.start()
    lines = []
    try:
        for line in p.stdout:
            lines.append(line)
            if on_ready is not None and 'context ready' in line:
                on_ready()
                on_ready = None
        p.wait()
    finally:
        timer.cancel()
    out = ''.join(lines)
    if p.returncode != 0:
        print(''.join(lines[-30:]), flush=True)
        if time.time() - t0 >= timeout:
            raise TimeoutError('ntl-segrun passed the deadline')
        raise (EarlyFailure if 'context ready' not in out else RuntimeError)(f'ntl-segrun failed ({p.returncode})')
    return time.time() - t0


def score_k3(texts, bin_dir, work, deadline=None, seq_batch=8):
    """Per text an (n, 4) float32 array (log p, entropy, E_p[log p^2], rank) for the first CUT tokens under Kimi-K3,
    as teddybrown414's train run (seq-batch 8 halved on an early failure, f32 state, --pack, --split-mid, NTL_OT1).
    Raises TimeoutError when a segment would end after `deadline` (unix time)."""
    os.makedirs(work, exist_ok=True)
    segs = segments()
    exe = os.path.join(bin_dir, 'ntl-segrun')
    n_embd = gguf_u32(segs[0], 'kimi-k3.embedding_length') or 7168
    moved = [n for p in segs for n in plan_ot1(p)]
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(bin_dir, 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
               NTL_STATE_WIDTH=str(n_embd * 9))
    if moved:
        env['NTL_OT1'] = '^(' + '|'.join(re.escape(n) for n in moved) + ')$'
    log(f'{len(texts)} texts, {len(segs)} segments, n_embd {n_embd}, {len(moved)} tensors to GPU 1')
    tx, tk = os.path.join(work, 'texts.bin'), os.path.join(work, 'tok.bin')
    write_texts(tx, texts)
    left = lambda: float('inf') if deadline is None else deadline - time.time()
    segrun([exe, 'tokenize', '--model', segs[0], '--texts', tx, '--out', tk, '--prefix', K3_PREFIX,
            '--max-text-tokens', str(CUT)], env, min(600.0, left()))
    seqs = read_tokens(tk)
    order = np.argsort([-len(i) for i, _ in seqs], kind='stable')   # longest first, as run_pipeline --pack
    write_tokens(tk, [seqs[i] for i in order])
    log(f'tokenized: {sum(len(i) for i, _ in seqs)} rows, prefix {seqs[0][1]} tokens')
    multi = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ') > 1
    st, sc = os.path.join(work, 'state'), os.path.join(work, 'scores.bin')
    times = []
    for k, path in enumerate(segs):
        if times:
            need = 1.1 * times[-1] / PROFILE[k - 1] * sum(PROFILE[k:])
            if left() < need:
                raise TimeoutError(f'segment {k}: {left():.0f} s left, ~{need:.0f} s needed')
        waited = wait_prefetched(path, left())
        sb = seq_batch
        while True:
            cmd = [exe, 'run', '--model', path, '--tokens', tk, '--threads', '4', '--seq-batch', str(sb),
                   '--state-dtype', 'f32', '--pack'] + (['--split-mid'] if multi else [])
            if k:
                cmd += ['--state-in', f'{st}.{(k - 1) % 2}']
            cmd += ['--out', sc if k == len(segs) - 1 else f'{st}.{k % 2}']
            nxt = segs[k + 1] if k + 1 < len(segs) else None
            try:
                times.append(segrun(cmd, env, left(), on_ready=lambda f=nxt: prefetch(f)))
                break
            except EarlyFailure:
                if sb == 1:
                    raise
                sb //= 2
                log(f'segment {k}: retry at seq-batch {sb}')
        times[-1] += waited
        log(f'segment {k + 1}/{len(segs)}: {times[-1]:.0f} s (waited {waited:.0f} s for its sequential read)')
    out = [None] * len(seqs)
    for i, x in zip(order, read_scores(sc)):
        out[i] = x
    for f in (sc, f'{st}.0', f'{st}.1', tk, tx):
        if os.path.exists(f):
            os.remove(f)
    assert len(out) == len(texts)
    return out, times


def score_q4b(path, texts, batch=8):
    """ntl-refll's train run: fp16 Qwen3-4B-Base, an <|endoftext|> context token, the first CUT tokens."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map="auto").eval()
    bos = tok.convert_tokens_to_ids("<|endoftext|>")
    enc = [[bos] + tok(t, add_special_tokens=False).input_ids[:CUT] for t in texts]
    dev = model.get_input_embeddings().weight.device
    out = [None] * len(enc)
    order = np.argsort([len(e) for e in enc], kind="stable")
    with torch.no_grad():
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            L = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), L), bos, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, :len(enc[i])] = torch.tensor(enc[i])
                att[r, :len(enc[i])] = 1
            logits = model(input_ids=x.to(dev), attention_mask=att.to(dev)).logits[:, :-1].float()
            lpa = torch.log_softmax(logits, -1)
            del logits
            lp = lpa.gather(-1, x[:, 1:].to(lpa.device)[..., None])[..., 0]
            p = lpa.exp()
            h = -(p * lpa).sum(-1)
            m2 = (p * lpa * lpa).sum(-1)
            rank = (lpa > lp[..., None]).sum(-1).float()
            del p, lpa
            s = torch.stack([lp, h, m2, rank], -1).cpu().numpy().astype(np.float32)
            for r, i in enumerate(idx):
                out[i] = s[r, :len(enc[i]) - 1]
    return out


def score_q38(path, texts, batch=4):
    """exp052's ntl-q38ll run: Qwen3.8-27B NF4 (bitsandbytes, fp16 compute), no-think assistant turn, first CUT tokens."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(path)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["model.visual", "lm_head", "mtp"])
    model = AutoModelForImageTextToText.from_pretrained(path, quantization_config=qc, dtype=torch.float16,
                                                        device_map="auto").eval()
    for m in model.modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype = torch.float16
    pre = tok(Q38_PREFIX, add_special_tokens=False).input_ids
    enc = [pre + tok(t, add_special_tokens=False).input_ids[:CUT] for t in texts]
    P = len(pre)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 248044
    dev = model.get_input_embeddings().weight.device
    out = [None] * len(enc)
    order = np.argsort([len(e) for e in enc], kind="stable")
    with torch.no_grad():
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            L = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, :len(enc[i])] = torch.tensor(enc[i])
                att[r, :len(enc[i])] = 1
            logits = model(input_ids=x.to(dev), attention_mask=att.to(dev)).logits[:, P - 1:-1].float()
            lpa = torch.log_softmax(logits, -1)
            del logits
            tgt = x[:, P:].to(lpa.device)
            lp = lpa.gather(-1, tgt[..., None])[..., 0]
            p = lpa.exp()
            h = -(p * lpa).sum(-1)
            m2 = (p * lpa * lpa).sum(-1)
            rank = (lpa > lp[..., None]).sum(-1).float()
            del p, lpa
            s = torch.stack([lp, h, m2, rank], -1).cpu().numpy().astype(np.float32)
            for r, i in enumerate(idx):
                out[i] = s[r, :len(enc[i]) - P]
    return out


def save_scores(dest, scores, extra=None):
    off = np.concatenate([[0], np.cumsum([len(s) for s in scores])]).astype(np.int64)
    np.savez(dest, offsets=off, scores=np.concatenate(scores).astype(np.float32), **(extra or {}))


def load_scores(path):
    with np.load(path, allow_pickle=False) as z:
        off, sc = z['offsets'], z['scores']
    return [sc[off[i]:off[i + 1]] for i in range(len(off) - 1)]


# ---- per-text features (= the GLM stage's features.py one()) and the head ----
def one(s, n_chars):
    lp, h, m2, rank = (s[:, i].astype(np.float64) for i in range(4))
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    r = {"n_tok": n, "lp_mean": lp.mean(), "lp_std": lp.std(), "lp_min": lp.min(),
         "ent_mean": h.mean(), "ent_std": h.std(),
         "fdg": (lp + h).sum() / np.sqrt(var.sum()), "surprise_mean": (-lp - h).mean(),
         "z_mean": ((lp + h) / np.sqrt(var)).mean(), "logrank_mean": np.log1p(rank).mean(),
         "top1": (rank == 0).mean(), "top5": (rank < 5).mean(), "top20": (rank < 20).mean(),
         "rank_ge100": (rank >= 100).mean(), "lp_mean_first": lp[:half].mean(),
         "lp_mean_second": lp[half:].mean() if n > half else lp.mean(),
         "bpc": -lp.sum() / max(n_chars, 1) / np.log(2), "tok_per_char": n / max(n_chars, 1)}
    r.update({f"lp_q{p:02d}": v for p, v in zip((5, 10, 25, 50, 75, 90), q)})
    return r


def feature_frame(scores, texts):
    """(n, 24) in NAMES order, from the first CUT tokens (n_chars = the full text's length, as in training)."""
    return np.array([[one(s[:CUT], len(t))[c] for c in NAMES] for s, t in zip(scores, texts)], dtype=np.float64)


def design(k3, q4b, q38=None):
    di = [NAMES.index(c) for c in DIFF]
    parts = [k3, k3[:, di] - q4b[:, di]] + ([] if q38 is None else [k3[:, di] - q38[:, di]])
    return np.hstack(parts)


def load_head_matrix(train_npz, use_q38):
    """The head's train matrix: x (n, 40) = K3 features + d(q4b) + d(q38) (the q4b design is its first 32 columns),
    y, labels; the compact notebook file holds x as float32, the export also x_q4b / x_q38 in float64."""
    with np.load(train_npz, allow_pickle=False) as z:
        assert int(z['cut']) == CUT and z['names'].tolist() == NAMES and z['diff'].tolist() == DIFF
        X = (z['x'] if 'x' in z.files else z['x_q38']).astype(np.float64)
        y, labels = z['y'].astype(np.int64), z['labels'].tolist()
    n = len(NAMES) + len(DIFF)
    cols = NAMES + [f'd_q4b:{c}' for c in DIFF] + [f'd_q38:{c}' for c in DIFF]
    return (X, cols) if use_q38 else (X[:, :n], cols[:n]), y, labels


def fit_head(train_npz, use_q38):
    """LR (C 0.05) and HistGBM on standardised features, probabilities mixed 50/50 (exp050's mix): fitted on the
    exported train matrix; returns x -> (n, 18) log-probs in the exported label order."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    (X, _), y, labels = load_head_matrix(train_npz, use_q38)
    s1 = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.05, max_iter=5000).fit(s1.transform(X), y)
    s2 = StandardScaler().fit(X)
    gb = HistGradientBoostingClassifier(**GBM).fit(s2.transform(X), y)
    assert list(lr.classes_) == list(gb.classes_) == list(range(18))

    def predict(x):
        p = 0.5 * lr.predict_proba(s1.transform(x)) + 0.5 * np.clip(gb.predict_proba(s2.transform(x)), 1e-12, None)
        return np.log(p)
    return predict, labels


def plausible(x, train_npz, use_q38, q=(0.01, 0.99), min_share=0.8):
    """Guard against a broken scoring run: on every design column, at least min_share of the scored texts lie inside
    the train rows' [q01, q99] range (random train texts: worst column ~0.97; the 150 kimi texts alone: 0.89, since
    their contrast is the signal; lp_mean shifted by 1.5 nats: 0.37). Returns (ok, worst column, its share)."""
    (X, cols), _, _ = load_head_matrix(train_npz, use_q38)
    lo, hi = np.quantile(X, q[0], axis=0), np.quantile(X, q[1], axis=0)
    share = ((x >= lo) & (x <= hi)).mean(0)
    j = int(share.argmin())
    return bool(np.isfinite(x).all() and share[j] >= min_share), cols[j], float(share[j])


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if entropy(log_softmax(z * mid)) > h_ref else (lo, mid)
    return float(np.sqrt(lo * hi))


def candidates(zl, labels, t_min, glm_cover=0.30):
    """Rows outside the GLM stage's queue (top glm_cover by GLM mass) with P(kimi-k3) > t_min, most kimi first."""
    p = np.exp(zl)
    gi = [labels.index(g) for g in GLM]
    glm_rows = np.zeros(len(zl), bool)
    glm_rows[np.argsort(-p[:, gi].sum(1), kind="stable")[:int(glm_cover * len(zl))]] = True
    pk = p[:, labels.index('kimi-k3')]
    c = np.flatnonzero((pk > t_min) & ~glm_rows)
    return c[np.argsort(-pk[c], kind="stable")]


def apply(zl, llk, rows, W, h_ref):
    """zl + W / T' llk on `rows`, re-normalised; T' from the whole test."""
    out = zl.copy()
    out[rows] = log_softmax(zl[rows] + W / match_temperature(zl, h_ref) * llk)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['k3', 'q4b', 'q38'])
    ap.add_argument('--texts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bin', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--work', default='/kaggle/temp/k3-work')
    ap.add_argument('--deadline', type=float, default=0.0)
    a = ap.parse_args()
    texts = json.load(open(a.texts))
    t0 = time.time()
    if a.what == 'k3':
        sc, times = score_k3(texts, a.bin, a.work, a.deadline or None)
        save_scores(a.out, sc, {'segment_s': np.asarray(times)})
    else:
        sc = (score_q4b if a.what == 'q4b' else score_q38)(a.model, texts)
        save_scores(a.out, sc)
    log(f'{a.what}: {len(texts)} texts in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
