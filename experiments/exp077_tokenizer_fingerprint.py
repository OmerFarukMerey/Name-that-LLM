"""exp077: tokenizer fingerprints. A passage re-tokenized by its generator's own tokenizer may compress differently than
under the other labs' tokenizers. Six public tokenizers (Kimi-K3, GLM-5.3, Qwen3, Qwen3.8, Gemma 4 = Gemini's family,
gpt-oss o200k = OpenAI's): per text, the token count under each, as centred log counts (content cancels in the
differences) plus log chars; grouped CV (ntl.cv) with an LR on these 7 columns: 18-class balanced accuracy, one-vs-rest
AUC per class, and AUCs for the stack's largest confusions (kimi-k3 vs gpt-5.5, gemini-3.7 vs 3.8-flash, the gpt-5.6
trio). Features are cached in outputs/exp077/.

    python -I experiments/exp077_tokenizer_fingerprint.py <tokenizer dir>   # holds dl_kimik3/, dl_glm53/, ...
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ntl.cv import iter_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

OUT = ROOT / "outputs" / "exp077"
KIMI_PAT = "|".join([   # Kimi-K3's pre-tokenizer pattern (tokenization_kimi.py, transcribed)
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
HF = ["glm53", "qwen3", "qwen38", "gemma4", "goss"]
PAIRS = [("kimi-k3", "gpt-5.5"), ("gemini-3.7-flash", "gemini-3.8-flash"), ("gpt-5.6-luna", "gpt-5.6-sol"),
         ("gpt-5.6-luna", "gpt-5.6-terra"), ("gpt-5.6-sol", "gpt-5.6-terra"), ("claude-opus-4-8", "claude-opus-5"),
         ("glm-5.3", "glm-5.3-flash"), ("qwen3.8-max", "kimi-k3")]


def tokenizers(d):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    from tokenizers import Tokenizer
    ranks = load_tiktoken_bpe(str(Path(d) / "dl_kimik3" / "tiktoken.model"))
    kimi = tiktoken.Encoding(name="kimi", pat_str=KIMI_PAT, mergeable_ranks=ranks, special_tokens={})
    toks = {"kimi": lambda texts: [len(x) for x in kimi.encode_ordinary_batch(texts)]}
    for name in HF:
        tk = Tokenizer.from_file(str(Path(d) / f"dl_{name}" / "tokenizer.json"))
        toks[name] = (lambda tk: lambda texts: [len(e.ids) for e in tk.encode_batch(texts, add_special_tokens=False)])(tk)
    return toks


def features(texts, d):
    cache = OUT / "counts.parquet"
    if cache.exists():
        c = pd.read_parquet(cache)
        if len(c) == len(texts):
            return c
    c = pd.DataFrame({name: f(texts) for name, f in tokenizers(d).items()})
    c["chars"] = [len(t) for t in texts]
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_parquet(cache)
    return c


def design(c):
    names = ["kimi"] + HF
    lc = np.log(np.maximum(c[names].to_numpy(np.float64), 1))
    X = np.column_stack([lc - lc.mean(1, keepdims=True), np.log(np.maximum(c["chars"].to_numpy(np.float64), 1))])
    return X, [f"c:{n}" for n in names] + ["log_chars"]


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def main(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    train = load_train()
    texts = train.text.fillna("").astype(str).tolist()
    c = features(texts, d)
    X, cols = design(c)
    labels = sorted(train.model.unique())
    y = train.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
    print("class means of the centred log counts (x100):")
    print((pd.DataFrame(X[:, :-1] * 100, columns=cols[:-1]).assign(model=train.model).groupby("model").mean()).round(2)
          .to_string())
    oof = np.zeros((len(y), len(labels)))
    for _, tr, va in iter_folds(train.prompt_id.to_numpy()):
        s = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=1.0, max_iter=5000).fit(s.transform(X[tr]), y[tr])
        oof[va] = m.predict_proba(s.transform(X[va]))
    print(f"\n18-class BA, LR on {len(cols)} columns: {balanced_accuracy(y, oof.argmax(1)):.4f} (chance {1 / 18:.4f})")
    print("one-vs-rest AUC:", {l: round(auc(oof[:, i], y == i), 3) for i, l in enumerate(labels)})
    print("pair AUCs (OOF log-odds of the pair, rows of the two classes only):")
    for a, b in PAIRS:
        ia, ib = labels.index(a), labels.index(b)
        m = np.isin(y, [ia, ib])
        print(f"  {a} vs {b}: {auc(np.log(oof[m, ia]) - np.log(oof[m, ib]), y[m] == ia):.3f}")
    print("single-column pair AUCs (raw centred log count, best direction):")
    for a, b in PAIRS[:3]:
        ia, ib = labels.index(a), labels.index(b)
        m = np.isin(y, [ia, ib])
        r = {cn: round(max(v := auc(X[m, j], y[m] == ia), 1 - v), 3) for j, cn in enumerate(cols)}
        print(f"  {a} vs {b}: {r}")


if __name__ == "__main__":
    main(sys.argv[1])
