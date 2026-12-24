"""A second look at the least certain GLM decisions, with Kimi-K3's likelihoods (exp110c, exp111).

The likelihood stage separates glm-5.3 and glm-5.3-flash from the 16 other models with a head on 115 features of the two
GLMs. A passage that a frontier model of another lab also finds easy is less likely to be a GLM's: with Kimi-K3's mean
log-probabilities the head separates GLM-5.3 from claude-fable-5 much better (AUC 0.87 -> 0.92 on the official passages).
Kimi is expensive, so it reads only the passages whose GLM decision is least certain after the stage; their update is then
computed again with a 3-way term from a head that sees Kimi. The 18-class term and all weights stay the stage's own.
"""
import numpy as np

GLM = ("glm-5.3", "glm-5.3-flash")
PAIRS = ("flash:lp_mean", "glm53:lp_mean", "flash:lp_mean_second", "glm53:lp_mean_second")


def uncertain(post, selected, labels, share):
    """The passages read by the likelihood stage, the least certain about 'a GLM or not' first: at most `share` of all."""
    p = np.exp(post - post.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    g = np.clip(p[:, [labels.index(c) for c in GLM]].sum(1), 1e-6, 1 - 1e-6)
    odds = np.where(selected, np.abs(np.log(g / (1 - g))), np.inf)
    order = np.argsort(odds, kind="stable")[: int(share * len(post))]
    return order[np.isfinite(odds[order])]


def kimi_means(logp, offsets):
    """Mean log-probability of every passage and of its second half (features.py: lp_mean, lp_mean_second)."""
    out = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        lp = np.asarray(logp[a:b], np.float64)
        half = max(len(lp) // 2, 1)
        out.append((lp.mean(), lp[half:].mean() if len(lp) > half else lp.mean()))
    return np.array(out)


def design(X, columns, kimi):
    """The 115 features, Kimi's two means against those of the two GLMs, and Kimi's own."""
    f = [X[:, list(columns).index(c)] for c in PAIRS]
    return np.hstack([X, np.column_stack([kimi[:, 0] - f[0], kimi[:, 0] - f[1], kimi[:, 1] - f[2], kimi[:, 1] - f[3], kimi])])


def head(X_tr, model, X_te, seeds=(42, 1042, 2042)):
    """log P(glm-5.3), log P(glm-5.3-flash), log P(another model); the others weigh as much as the 16 classes they are."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    t = np.select([np.asarray(model) == GLM[0], np.asarray(model) == GLM[1]], [0, 1], 2)
    assert (np.bincount(t, minlength=3) >= 50).all() and np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    w = np.where(t == 2, 8 * np.mean(t < 2) / np.mean(t == 2), 1.0)
    s = StandardScaler().fit(X_tr)
    A, B = s.transform(X_tr), s.transform(X_te)
    lr = LogisticRegression(C=0.05, max_iter=2000).fit(A, t, sample_weight=w).predict_proba(B)
    gb = np.mean([lgb.LGBMClassifier(objective="multiclass", num_class=3, n_estimators=200, learning_rate=0.03, num_leaves=11, min_child_samples=25, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=4)
                  .fit(A, t, sample_weight=w).predict_proba(B) for sd in seeds], 0)
    return np.log(np.clip(0.55 * lr + 0.45 * gb, 1e-8, 1.0))


def update(base, ll, lp3, labels, w18, w3, alpha, ramp):
    """v1_stage's update of the selected rows with the 3-way term taken from lp3 (rows of `head`)."""
    m3 = np.zeros_like(ll)
    for j, c in enumerate(GLM):
        m3[:, labels.index(c)] = lp3[:, j] - lp3[:, 2] + np.log(16.0)
    a = (alpha + 0.10 * np.asarray(ramp))[:, None]
    return base + (1 - a) * w18 * ll + a * w3 * m3
