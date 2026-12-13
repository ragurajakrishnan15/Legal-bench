"""Inter-rater agreement statistics.

* Cohen's kappa — unweighted, linear, or quadratic weights
* ICC — Shrout & Fleiss ICC(2,1) (two-way random, absolute agreement) and
  ICC(3,1) (two-way mixed, consistency)
* Krippendorff's alpha — nominal / ordinal / interval, tolerant of missing ratings

Implemented directly on numpy so the formulas are auditable and testable against published
reference values.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np


def _confusion(a: Sequence[Hashable], b: Sequence[Hashable],
               labels: Sequence[Hashable] | None = None) -> tuple[np.ndarray, list]:
    if len(a) != len(b):
        raise ValueError("rater sequences must have equal length")
    labels = list(labels) if labels is not None else sorted(set(a) | set(b), key=str)
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=float)
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    return m, labels


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable],
                labels: Sequence[Hashable] | None = None, weights: str | None = None) -> float:
    """Cohen's kappa. ``labels`` gives the category order (needed for weighted kappa)."""
    m, labels = _confusion(a, b, labels)
    n = m.sum()
    if n == 0:
        return float("nan")
    k = len(labels)
    if weights is None:
        w = 1 - np.eye(k)
    else:
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        d = np.abs(i - j) / max(1, k - 1)
        w = d if weights == "linear" else d**2 if weights == "quadratic" else None
        if w is None:
            raise ValueError("weights must be None, 'linear', or 'quadratic'")
    expected = np.outer(m.sum(axis=1), m.sum(axis=0)) / n
    denom = (w * expected).sum()
    if denom == 0:
        return 1.0  # both raters used one identical category throughout
    return float(1 - (w * m).sum() / denom)


def icc(ratings: np.ndarray | Sequence[Sequence[float]], kind: str = "ICC(2,1)") -> float:
    """Intraclass correlation for an ``n_targets x k_raters`` matrix (no missing values)."""
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or x.shape[0] < 2:
        raise ValueError("ratings must be an n x k matrix with n>=2, k>=2")
    if np.isnan(x).any():
        raise ValueError("ICC requires complete ratings; drop rows with missing values")
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    if kind == "ICC(2,1)":
        denom = msr + (k - 1) * mse + k * (msc - mse) / n
    elif kind == "ICC(3,1)":
        denom = msr + (k - 1) * mse
    else:
        raise ValueError("kind must be 'ICC(2,1)' or 'ICC(3,1)'")
    if denom == 0:
        return 1.0 if msr == 0 and mse == 0 else float("nan")
    return float((msr - mse) / denom)


def krippendorff_alpha(data: np.ndarray | Sequence[Sequence[float]],
                       level: str = "nominal") -> float:
    """Krippendorff's alpha for a ``raters x units`` matrix; ``np.nan`` marks missing."""
    x = np.asarray(data, dtype=float)
    # Keep only units rated by at least two raters (pairable values).
    counts = (~np.isnan(x)).sum(axis=0)
    x = x[:, counts >= 2]
    if x.size == 0:
        return float("nan")
    values = np.unique(x[~np.isnan(x)])
    vidx = {v: i for i, v in enumerate(values)}
    v = len(values)
    # Coincidence matrix.
    o = np.zeros((v, v))
    for u in range(x.shape[1]):
        col = x[:, u][~np.isnan(x[:, u])]
        m_u = len(col)
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    o[vidx[col[i]], vidx[col[j]]] += 1.0 / (m_u - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if level == "nominal":
        delta = 1 - np.eye(v)
    elif level == "interval":
        delta = (values[:, None] - values[None, :]) ** 2
    elif level == "ordinal":
        delta = np.zeros((v, v))
        for c in range(v):
            for k in range(v):
                lo, hi = min(c, k), max(c, k)
                delta[c, k] = (n_c[lo : hi + 1].sum() - (n_c[c] + n_c[k]) / 2) ** 2
    else:
        raise ValueError("level must be 'nominal', 'ordinal', or 'interval'")
    d_o = (o * delta).sum() / n
    d_e = (np.outer(n_c, n_c) * delta).sum() / (n * (n - 1))
    if d_e == 0:
        return 1.0
    return float(1 - d_o / d_e)


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) bands."""
    if np.isnan(k):
        return "undefined"
    if k < 0:
        return "poor"
    for cut, name in [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                      (0.8, "substantial")]:
        if k <= cut:
            return name
    return "almost perfect"


def interpret_icc(v: float) -> str:
    """Koo & Li (2016) bands."""
    if np.isnan(v):
        return "undefined"
    if v < 0.5:
        return "poor"
    if v < 0.75:
        return "moderate"
    if v < 0.9:
        return "good"
    return "excellent"
