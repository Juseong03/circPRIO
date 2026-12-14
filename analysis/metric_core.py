import pandas as pd, numpy as np
from functools import lru_cache

ks = [1, 3, 5, 10]
metrics = [
    "MRR",
    "MAP_known",
    "Hit1",
    "Hit3",
    "Hit5",
    "Hit10",
    "Recall1",
    "Recall3",
    "Recall5",
    "Recall10",
    "WG_AUROC",
]


@lru_cache(None)
def chance(n, p):
    r = np.arange(1, n - p + 2, dtype=float)
    a = np.cumprod(np.r_[1.0, 1 - p / (n - r[:-1] + 1)]) * p / (n - r + 1)
    hits = [a[:k].sum() for k in ks]
    # expected precision at a known item, conditional on its position
    return [
        (a / r).sum(),
        np.mean((1 + (np.arange(n) * (p - 1) / max(n - 1, 1))) / np.arange(1, n + 1)),
        *hits,
        *[min(k, n) / n for k in ks],
        0.5,
    ]


def calc(g, y, cid, z, auc=True):
    # g must be dense in 0..G-1. All genes have positives. Unknowns only affect ranks.
    n = np.bincount(g)
    pos = np.bincount(g[y == 1], minlength=len(n))
    assert pos.min() > 0 and len(y) == len(z) and np.isfinite(z).all()
    ix = np.lexsort((cid, -z, g))
    a = ix[y[ix] == 1]
    u = g[a]
    rank = np.flatnonzero(y[ix] == 1) + 1 - np.r_[0, n.cumsum()[:-1]][u]
    j = np.r_[0, pos.cumsum()[:-1]]
    first = rank[j]
    precision = (np.arange(len(u)) + 1 - j[u]) / rank
    avg = lambda v: np.bincount(u, weights=v) / pos
    roc = 1 - (avg(rank) - (pos + 1) / 2) / np.maximum(n - pos, 1)
    if not auc:
        roc[:] = np.nan
    elif (y < 0).any() or (n == pos).any():
        raise ValueError("invalid AUROC denominator")
    out = np.array(
        [
            1 / first,
            avg(precision),
            *[first <= k for k in ks],
            *[avg(rank <= k) for k in ks],
            roc,
        ]
    ).T
    return (
        out,
        np.median(rank),
        np.mean((z[ix][1:] == z[ix][:-1]) & (g[ix][1:] == g[ix][:-1])),
    )


def draws(cl, seed=20261212):
    codes, k = pd.factorize(np.asarray(cl))
    K = len(k)
    rng = np.random.default_rng(seed)
    w = np.empty((2000, K), np.float32)
    for j in range(2000):
        w[j] = np.bincount(rng.integers(K, size=K), minlength=K)
    return w[:, codes].astype(float), K


def ci(x, W):
    vals = (W @ x) / (W.sum(1)[:, None] if x.ndim > 1 else W.sum(1))
    return np.quantile(vals, [0.025, 0.975], axis=0)
