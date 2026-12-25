"""exp153: ModernBERT-large fine-tuned on the whole public pool, on two T4s; then a short second stage on the official passages.

    torchrun --nproc_per_node 2 enc_pool.py '<json>'
Keys: model (Hugging Face name or folder), pool (parquet: text, y, key, style), official (train.csv), sets {name: parquet with id, text},
out, seconds (for stage 1), tokens (per GPU and step), lr, head_lr, panel, style, ema, lr2, epochs2, folds, max_len, seed, tiny (rehearsal).

Stage 1: every passage of a pass once, in batches of similar length; class balance and official style (exp133c) weight the loss, a part of it
compares a passage only with the models that answered its prompt (exp147). The number of steps follows from the measured speed, the
learning rate falls linearly to zero, a moving average of the weights is what counts. The official passages, untouched by stage 1, judge it.
Stage 2: some epochs on the official passages, once per prompt fold (out-of-fold log-probabilities) and once on all of them.
Writes out/pred_pool.npz, out/pred_full.npz (log-probabilities; `official` of the second is out of fold), out/encoder (fp16, with the
tokenizer), out/head.npz, out/report.json. Reading them: class Reader.
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

T0 = time.time()
RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def log(*a):
    if RANK == 0:
        print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


class Net(torch.nn.Module):
    """Mean of the last layer over the passage's tokens, one linear layer."""

    def __init__(self, encoder, classes=18):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Linear(encoder.config.hidden_size, classes)

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask[:, :, None].float()
        return self.head((h * m).sum(1) / m.sum(1))


def packs(lengths, order, tokens, rows=128):
    """Batches of at most `tokens` padded tokens: passages of the order sorted by length inside windows, the batches shuffled by the caller."""
    out = []
    for s in range(0, len(order), 6000):
        w = order[s:s + 6000]
        w = w[np.argsort(-lengths[w], kind="stable")]
        i = 0
        while i < len(w):
            n = max(1, min(rows, tokens // int(lengths[w[i]])))
            out.append(w[i:i + n])
            i += n
    return out


def tensor_batch(toks, idx, pad, device):
    width = (max(len(toks[i]) for i in idx) + 7) // 8 * 8
    a = np.full((len(idx), width), pad, np.int64)
    m = np.zeros((len(idx), width), np.int64)
    for r, i in enumerate(idx):
        a[r, : len(toks[i])], m[r, : len(toks[i])] = toks[i], 1
    return torch.from_numpy(a).to(device, non_blocking=True), torch.from_numpy(m).to(device, non_blocking=True)


def predict(net, toks, pad, device, tokens):
    """Log-probabilities; every process reads its part."""
    net.eval()
    n = np.array([len(t) for t in toks])
    Z = torch.zeros((len(toks), net.head.out_features), device=device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for k, idx in enumerate(packs(n, np.arange(len(toks)), tokens * 2)):
            if k % WORLD == RANK:
                Z[torch.from_numpy(idx).to(device)] = net(*tensor_batch(toks, idx, pad, device)).float()
    if WORLD > 1:
        torch.distributed.all_reduce(Z)
    net.train()
    return F.log_softmax(Z, 1).cpu().numpy()


def groups_of(net, lr, head_lr, decay=0.01):
    slow = [p for p in net.encoder.parameters() if p.ndim >= 2]
    flat = [p for p in net.encoder.parameters() if p.ndim < 2]
    return [dict(params=slow, lr=lr, weight_decay=decay), dict(params=flat, lr=lr, weight_decay=0.0), dict(params=list(net.head.parameters()), lr=head_lr, weight_decay=0.0)]


def share_grads(net):
    """The mean gradient over the processes (one flat tensor per call of 50 million numbers)."""
    if WORLD == 1:
        return
    part, size = [], 0
    params = [p for p in net.parameters() if p.grad is not None]

    def send():
        flat = torch.cat([p.grad.reshape(-1) for p in part])
        torch.distributed.all_reduce(flat)
        flat /= WORLD
        i = 0
        for p in part:
            p.grad.copy_(flat[i:i + p.numel()].view_as(p))
            i += p.numel()

    for p in params:
        part.append(p)
        size += p.numel()
        if size > 5e7:
            send()
            part, size = [], 0
    if part:
        send()


def largest_batch(net, A, device, vocabulary):
    """The largest of A["tokens"], 3/4, 1/2 and 3/8 of it with which a full step fits into the memory of every process: optimizer state and
    moving average included, once with long passages and once with short ones."""
    for tokens in [int(A["tokens"] * f) for f in (1, 0.75, 0.5, 0.375)]:
        ok = torch.ones((), device=device)
        opt = torch.optim.AdamW(groups_of(net, 0.0, 0.0, 0.0), fused=device.type == "cuda")      # a learning rate of zero: the weights stay
        try:
            for width in (A["max_len"], 48, A["max_len"]):
                ids = torch.randint(10, vocabulary, (max(1, tokens // width), width), device=device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    z = net(ids, torch.ones_like(ids))
                z.float().logsumexp(1).mean().backward()
                for p in net.parameters():                                                          # finite and small, whatever fp16 made of it
                    if p.grad is not None:
                        p.grad.zero_()
                opt.step()
        except torch.OutOfMemoryError:
            ok.zero_()
        z = ids = None
        opt.zero_grad(set_to_none=True)
        del opt
        for p in net.parameters():
            p.grad = None
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if WORLD > 1:
            torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
        log(f"memory: a step of {tokens} tokens {'fits' if ok else 'does not fit'}, peak {peak:.1f} GiB")
        if ok:
            return tokens
    raise RuntimeError("no batch fits")


def train(net, toks, y, w, seen, A, lr, head_lr, steps, stream, device, pad, tag, ema=None, budget=None):
    """steps: number of updates, or None: from the speed of the first ones and the time budget. seen: [passages, 18] classes of the panel loss or None."""
    opt = torch.optim.AdamW(groups_of(net, lr, head_lr), eps=1e-6, betas=(0.9, 0.98), fused=device.type == "cuda")
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda", init_scale=2.0 ** 12, growth_interval=1000)
    yt, wt = torch.from_numpy(y).to(device), torch.from_numpy(w.astype(np.float32)).to(device)
    pt = torch.from_numpy(seen).to(device) if seen is not None else None
    net.train()
    started, total, step, sums, passages, skipped = time.time(), steps, 0, torch.zeros(3, device=device), 0, 0
    probe = 30
    for idx in stream:
        if total is not None and step >= total:
            break
        mine = idx[RANK::WORLD]
        guess = total or 100000
        warm = max(1, int(0.05 * guess)) if total else 400
        frac = min(1.0, (step + 1) / warm) if step < warm else max(0.0, (guess - step) / max(1, guess - warm))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * frac
        j = torch.from_numpy(mine).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = net(*tensor_batch(toks, mine, pad, device))
        z = z.float()
        plain = F.cross_entropy(z, yt[j], reduction="none", label_smoothing=A.get("smooth", 0.05))
        loss = plain
        if pt is not None and A["panel"] > 0:
            loss = (1 - A["panel"]) * plain + A["panel"] * F.cross_entropy(z.masked_fill(~pt[j], -1e4), yt[j], reduction="none")
        # weights are normalised over the whole pool, not per batch: a light batch counts less
        value = (loss * wt[j]).mean()
        scaler.scale(value).backward()
        share_grads(net)                                    # before the overflow check: every process must see the same gradients
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += scaler.get_scale() < before
        opt.zero_grad(set_to_none=True)
        step += 1
        passages += len(idx)
        if ema is not None:
            d = min(A["ema"], step / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - d)
        sums += torch.stack([plain.detach().mean(), (z.detach().argmax(1) == yt[j]).float().mean(), torch.ones((), device=device)])
        if step == probe:
            started, first = time.time(), passages
        if total is None and step == probe + A.get("measure", 120):
            sec = torch.tensor([(time.time() - started) / (step - probe)], device=device)
            if WORLD > 1:
                torch.distributed.all_reduce(sec)
                sec /= WORLD
            total = min(A.get("most_steps", 10 ** 9), int(step + (budget - (time.time() - T0)) / float(sec) / 1.01))
            log(f"{tag}: {float(sec):.3f} s a step, {(passages - first) / (time.time() - started):.0f} passages/s; {total} steps in the time given")
        if step % A.get("every", 200) == 0 or step == total:
            s = sums.clone()
            if WORLD > 1:
                torch.distributed.all_reduce(s)
            log(f"{tag} step {step}/{total} loss {float(s[0] / s[2]):.4f} accuracy {float(s[1] / s[2]):.4f} norm {float(norm):.2f} lr {opt.param_groups[0]['lr']:.2e} "
                f"scale {scaler.get_scale():.0f} skipped {skipped} | {passages} passages, {(passages) / max(1e-9, time.time() - started):.0f}/s")
            sums.zero_()
    return dict(steps=step, passages=passages, seconds=time.time() - started, skipped=skipped)


def ba(y, z):
    p = z.argmax(1)
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def main():
    A = dict(dict(max_len=400, tokens=4096, lr=4e-5, head_lr=8e-4, panel=0.3, style=0.35, ema=0.999, lr2=1.5e-5, head_lr2=3e-4, epochs2=3, folds=5, seed=0, tiny=False), **json.loads(sys.argv[1]))
    torch.manual_seed(A["seed"])
    cuda = torch.cuda.is_available()
    if WORLD > 1:
        torch.distributed.init_process_group("nccl" if cuda else "gloo")
    device = torch.device(f"cuda:{RANK}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(A["model"])
    pad = tok.pad_token_id
    if A["tiny"]:
        c = AutoConfig.from_pretrained(A["model"])
        c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads = 64, 128, 2, 4
        if getattr(c, "layer_types", None):
            c.layer_types = c.layer_types[:2]
        encoder = AutoModel.from_config(c)
    else:
        encoder = AutoModel.from_pretrained(A["model"], dtype=torch.float32)
    net = Net(encoder).to(device)
    pool, off = pd.read_parquet(A["pool"]), pd.read_csv(A["official"], dtype={"id": str})
    if A.get("limit"):
        pool = pool.sample(A["limit"], random_state=0).reset_index(drop=True)
    labels = sorted(off.model.unique())
    yo = off.model.map({l: i for i, l in enumerate(labels)}).to_numpy(np.int64)
    enc = lambda t: [np.asarray(v, np.int32) for v in tok(list(map(str, t)), truncation=True, max_length=A["max_len"])["input_ids"]]
    toks, offt = enc(pool.text), enc(off.text)
    sets = {n: pd.read_parquet(p) for n, p in A.get("sets", {}).items()}
    setst = {n: enc(d.text) for n, d in sets.items()}
    y, key = pool.y.to_numpy(np.int64), np.unique(pool.key.to_numpy(), return_inverse=True)[1]
    seen = np.zeros((key.max() + 1, 18), bool)
    seen[key, y] = True
    w = np.clip(np.exp(A["style"] * pool["style"].to_numpy(float)), 0.15, 5.0)
    w = w / np.bincount(y, w, 18)[y] * len(y) / 18
    n = np.array([len(t) for t in toks])
    log(len(pool), "passages,", len(seen), "prompts, tokens per passage", round(float(n.mean())), "| parameters", sum(p.numel() for p in net.parameters()), "| processes", WORLD)
    if WORLD > 1:                                            # the same start everywhere
        for p in net.parameters():
            torch.distributed.broadcast(p.data, 0)
    ema = copy.deepcopy(net)
    before = [p.detach().clone() for p in list(net.parameters())[:3]]
    A["tokens"] = largest_batch(net, A, device, net.encoder.config.vocab_size)
    assert all(torch.equal(a, b) for a, b in zip(before, list(net.parameters())[:3])), "the probe must not change the weights"

    def endless(lengths, seed, passes=10 ** 6):
        for k in range(passes):
            g = np.random.default_rng([seed, k])
            b = packs(lengths, g.permutation(len(lengths)), A["tokens"] * WORLD, 128 * WORLD)
            for i in g.permutation(len(b)):
                if len(b[i]) >= WORLD:
                    yield b[i]

    report = dict(args=A)
    report["stage1"] = train(net, toks, y, w, seen[key], A, A["lr"], A["head_lr"], A.get("steps"), endless(n, A["seed"]), device, pad, "stage 1", ema, A.get("seconds"))
    report["stage1"]["passes"] = report["stage1"]["passages"] / len(pool)
    os.makedirs(A["out"], exist_ok=True)

    def judge(model, name, official=None):
        z = {"official": predict(model, offt, pad, device, A["tokens"]) if official is None else official}
        z.update({k: predict(model, t, pad, device, A["tokens"]) for k, t in setst.items()})
        ids = {"official": off.id, **{k: d.id for k, d in sets.items()}}
        if RANK == 0:
            np.savez_compressed(f"{A['out']}/pred_{name}.npz", labels=np.array(labels), **{k: v.astype(np.float32) for k, v in z.items()}, **{k + "__id": ids[k].astype(str).to_numpy("U") for k in z})
        r = {"official": ba(yo, z["official"]), "official_nll": float(-z["official"][np.arange(len(yo)), yo].mean())}
        r.update({k: ba(d.model.map({l: i for i, l in enumerate(labels)}).to_numpy(), z[k]) for k, d in sets.items() if "model" in d})
        log(name, {k: round(v, 4) for k, v in r.items()})
        report[name] = r

    judge(ema, "pool")
    start = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    def save(model):
        if RANK:
            return
        half = copy.deepcopy(model.encoder).half()
        half.save_pretrained(f"{A['out']}/encoder", safe_serialization=True)
        tok.save_pretrained(f"{A['out']}/encoder")
        np.savez(f"{A['out']}/head.npz", weight=model.head.weight.detach().float().cpu().numpy(), bias=model.head.bias.detach().float().cpu().numpy(), labels=np.array(labels), max_len=A["max_len"])
        json.dump(report, open(f"{A['out']}/report.json", "w"), indent=1, default=float)

    save(ema)                                                # already here: a later failure keeps the pool model
    no = np.array([len(t) for t in offt])
    fold = off.prompt_id.map({p: i % A["folds"] for i, p in enumerate(np.random.default_rng(0).permutation(off.prompt_id.unique()))}).to_numpy()
    oof = np.zeros((len(off), 18), np.float32)
    for f in list(range(A["folds"])) + [None]:
        r = np.arange(len(off)) if f is None else np.flatnonzero(fold != f)
        net.load_state_dict(start)
        ema.load_state_dict(start)
        part = [offt[i] for i in r]
        A2 = dict(A, tokens=A["tokens"] // 2, ema=0.98, panel=0.0, every=10 ** 9)
        size = [len(b) for b in packs(no[r], np.arange(len(r)), A2["tokens"] * WORLD, 32 * WORLD)]

        def few(passes=100):
            for k in range(passes):
                g = np.random.default_rng([7, k, 0 if f is None else f + 1])
                b = packs(no[r], g.permutation(len(r)), A2["tokens"] * WORLD, 32 * WORLD)
                for i in g.permutation(len(b)):
                    if len(b[i]) >= WORLD:
                        yield b[i]

        s = train(net, part, yo[r], np.ones(len(r)), None, A2, A["lr2"], A["head_lr2"], max(2, int(len(size) * A["epochs2"])), few(), device, pad, f"stage 2 fold {f}", ema)
        if f is not None:
            t = np.flatnonzero(fold == f)
            oof[t] = predict(ema, [offt[i] for i in t], pad, device, A["tokens"])
            log(f"fold {f}: {s['steps']} steps, held-out {ba(yo[t], oof[t]):.4f} (before {ba(yo[t], np.load(A['out'] + '/pred_pool.npz')['official'][t]) if os.path.isfile(A['out'] + '/pred_pool.npz') else 0:.4f})")
    judge(ema, "full", oof)
    save(ema)
    log("done")
    if WORLD > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


class Reader:
    """Log-probabilities of passages with the saved model on one device."""

    def __init__(self, folder, device="cuda:0"):
        from transformers import AutoModel, AutoTokenizer

        self.tok, self.device = AutoTokenizer.from_pretrained(folder + "/encoder"), torch.device(device)
        with np.load(folder + "/head.npz", allow_pickle=False) as z:
            self.labels, self.max_len = z["labels"].astype(str).tolist(), int(z["max_len"])
            self.net = Net(AutoModel.from_pretrained(folder + "/encoder", dtype=torch.float32)).to(self.device).eval()
            self.net.head.weight.data.copy_(torch.from_numpy(z["weight"]))
            self.net.head.bias.data.copy_(torch.from_numpy(z["bias"]))

    def __call__(self, texts, tokens=8192):
        toks = [np.asarray(v, np.int32) for v in self.tok(list(map(str, texts)), truncation=True, max_length=self.max_len)["input_ids"]]
        return predict(self.net, toks, self.tok.pad_token_id, self.device, tokens // 2)


if __name__ == "__main__":
    main()
