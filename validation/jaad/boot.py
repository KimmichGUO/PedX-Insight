"""Vectorised cluster bootstrap over clips.

Whole clips are resampled with replacement: replicate i draws the clips that the i-th call of
rng.integers(0, k, k) returns. Each statistic is computed from the clip multiplicities, so no
row is copied. Every function returns (point, ci_low, ci_high) with a percentile CI.
Non-finite replicates (for example a resample without positives) are dropped.
"""

from functools import cache

import numpy as np

N_BOOT = 2000
SEED = 20261010
NAN3 = (float("nan"),) * 3


@cache
def _weights(k, n_boot, seed):
    """(n_boot, k) multiplicity of each clip in each replicate."""
    pick = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    w = np.bincount((pick + np.arange(n_boot)[:, None] * k).ravel(), minlength=n_boot * k)
    w = w.reshape(n_boot, k).astype(float)
    w.setflags(write=False)
    return w


def _codes(clusters):
    unique, code = np.unique(np.asarray(clusters), return_inverse=True)
    return len(unique), code.ravel()


def _ci(point, replicates, alpha=0.05):
    replicates = replicates[np.isfinite(replicates)]
    if not len(replicates):
        return float(point), float("nan"), float("nan")
    lo, hi = np.percentile(replicates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def boot_sums(clusters, cols, combine, n_boot=N_BOOT, seed=SEED):
    """CI of combine(column sums). cols is (n, m); combine maps (..., m) sums to (...)."""
    if not len(clusters):
        return NAN3
    cols = np.asarray(cols, float).reshape(len(clusters), -1)
    k, code = _codes(clusters)
    sums = np.stack([np.bincount(code, col, minlength=k) for col in cols.T], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _ci(combine(sums.sum(0)), combine(_weights(k, n_boot, seed) @ sums))


def boot_ratio(clusters, num, den=None, **kw):
    """sum(num) / sum(den). Without den this is the mean of num."""
    num = np.asarray(num, float)
    den = np.ones(len(num)) if den is None else np.asarray(den, float)
    return boot_sums(clusters, np.stack([num, den], 1), lambda s: s[..., 0] / s[..., 1], **kw)


def _kappa(s, q):
    """Cohen's kappa from flattened q x q confusion counts."""
    m = s.reshape(s.shape[:-1] + (q, q))
    expected = m.sum(-1)[..., :, None] * m.sum(-2)[..., None, :] / m.sum((-1, -2))[..., None, None]
    off = 1 - np.eye(q)
    return 1 - (off * m).sum((-1, -2)) / (off * expected).sum((-1, -2))


# The sums are (tp, fp, fn, tn).
BINARY = {
    "precision": lambda s: s[..., 0] / (s[..., 0] + s[..., 1]),
    "recall": lambda s: s[..., 0] / (s[..., 0] + s[..., 2]),
    "f1": lambda s: 2 * s[..., 0] / (2 * s[..., 0] + s[..., 1] + s[..., 2]),
    "accuracy": lambda s: (s[..., 0] + s[..., 3]) / s.sum(-1),
    "kappa": lambda s: _kappa(s[..., [3, 1, 2, 0]], 2),
}


def _cells(yt, yp):
    yt, yp = np.asarray(yt, bool), np.asarray(yp, bool)
    return np.stack([yt & yp, ~yt & yp, yt & ~yp, ~yt & ~yp], 1)


def boot_binary(clusters, yt, yp, metric, **kw):
    return boot_sums(clusters, _cells(yt, yp), BINARY[metric], **kw)


def boot_binary_delta(clusters, yt, a, b, metric, **kw):
    """metric(yt, b) - metric(yt, a), paired."""
    f = BINARY[metric]
    return boot_sums(clusters, np.hstack([_cells(yt, a), _cells(yt, b)]),
                     lambda s: f(s[..., 4:]) - f(s[..., :4]), **kw)


def boot_kappa(clusters, yt, yp, labels, **kw):
    """Rows with a value outside labels do not count."""
    q = len(labels)
    index = {label: i for i, label in enumerate(labels)}
    code = np.array([index[a] * q + index[b] if a in index and b in index else -1
                     for a, b in zip(yt, yp)], dtype=int)
    return boot_sums(clusters, code[:, None] == np.arange(q * q), lambda s: _kappa(s, q), **kw)


def boot_auc(clusters, yt, score, n_boot=N_BOOT, seed=SEED):
    """ROC-AUC is bilinear in the multiplicities: w'Mw / (P N), where M[a, b] counts the wins
    of the positives of clip a over the negatives of clip b (a tie counts one half)."""
    yt, s = np.asarray(yt, bool), np.asarray(score, float)
    if not len(yt):
        return NAN3
    if not np.isfinite(s).all():
        raise ValueError("score contains NaN/inf")
    k, code = _codes(clusters)
    wins = np.zeros((k, k))
    for b in np.unique(code[~yt]):
        neg = np.sort(s[~yt & (code == b)])
        beaten = (np.searchsorted(neg, s[yt], "left") + np.searchsorted(neg, s[yt], "right")) / 2
        wins[:, b] = np.bincount(code[yt], beaten, minlength=k)
    pos, neg = np.bincount(code[yt], minlength=k), np.bincount(code[~yt], minlength=k)

    def auc(w):
        return ((w @ wins) * w).sum(-1) / ((w @ pos) * (w @ neg))

    with np.errstate(invalid="ignore", divide="ignore"):
        return _ci(auc(np.ones(k)), auc(_weights(k, n_boot, seed)))


def boot_ap(clusters, yt, score, n_boot=N_BOOT, seed=SEED, chunk=250):
    """Average precision (as sklearn defines it) with per-row weights."""
    yt, s = np.asarray(yt, bool), np.asarray(score, float)
    if not len(yt):
        return NAN3
    k, code = _codes(clusters)
    order = np.argsort(-s, kind="stable")
    y, code, s = yt[order], code[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last row of each tie group

    def ap(w):
        rows = w[:, code]
        tp, n = np.cumsum(rows * y, 1)[:, last], np.cumsum(rows, 1)[:, last]
        precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        return (np.diff(tp, axis=1, prepend=0) * precision).sum(1) / tp[:, -1]

    w = _weights(k, n_boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _ci(ap(np.ones((1, k)))[0],
                   np.concatenate([ap(w[i:i + chunk]) for i in range(0, n_boot, chunk)]))


def boot_median(clusters, x, n_boot=N_BOOT, seed=SEED):
    x = np.asarray(x, float)
    if not len(x):
        return NAN3
    k, code = _codes(clusters)
    order = np.argsort(x, kind="stable")
    x, code = x[order], code[order]

    def median(w):
        cum = np.cumsum(w[:, code], 1)
        n = cum[:, -1:]
        lo = (cum < np.floor((n - 1) / 2) + 1).sum(1)
        hi = (cum < np.floor(n / 2) + 1).sum(1)
        return (x[lo] + x[hi]) / 2

    return _ci(median(np.ones((1, k)))[0], median(_weights(k, n_boot, seed)))


def boot_spearman(clusters, x, y, n_boot=N_BOOT, seed=SEED):
    if len(x) < 3:
        return NAN3
    k, code = _codes(clusters)

    def ranks(v, w):
        """Average ranks when row j occurs w[:, j] times."""
        _, group = np.unique(np.asarray(v, float), return_inverse=True)
        t = w @ (group[:, None] == np.arange(group.max() + 1)).astype(float)
        return (np.cumsum(t, 1) - (t - 1) / 2)[:, group]

    def rho(clip_weights):
        w = clip_weights[:, code]
        n = w.sum(1, keepdims=True)
        a, b = ranks(x, w), ranks(y, w)
        a, b = a - (w * a).sum(1, keepdims=True) / n, b - (w * b).sum(1, keepdims=True) / n
        den = np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1))
        return np.where(den > 1e-9, (w * a * b).sum(1) / np.where(den > 1e-9, den, 1), np.nan)

    return _ci(rho(np.ones((1, k)))[0], rho(_weights(k, n_boot, seed)))
