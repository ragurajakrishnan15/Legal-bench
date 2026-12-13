"""Score aggregation, confidence intervals, and model comparison."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.models import DimensionScore, EvalResult, EvalSample, GradeLabel, Rubric

CORRECT_THRESHOLD = 0.75
PARTIAL_THRESHOLD = 0.4


def label_for(score: float) -> GradeLabel:
    if score >= CORRECT_THRESHOLD:
        return GradeLabel.CORRECT
    if score >= PARTIAL_THRESHOLD:
        return GradeLabel.PARTIAL
    return GradeLabel.INCORRECT


LABEL_TO_SCORE = {GradeLabel.CORRECT: 1.0, GradeLabel.PARTIAL: 0.5, GradeLabel.INCORRECT: 0.0}
LABEL_ORDER = [GradeLabel.INCORRECT, GradeLabel.PARTIAL, GradeLabel.CORRECT]


def weighted_overall(dims: Sequence[DimensionScore], rubric: Rubric) -> float:
    weights = {d.name: d.weight for d in rubric.dimensions}
    total = sum(weights.get(d.dimension, 1.0) for d in dims)
    if not total:
        return 0.0
    return round(sum(d.score * weights.get(d.dimension, 1.0) for d in dims) / total, 4)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (float("nan"),) * 3
    if arr.size == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(arr.mean()), float(lo), float(hi)


def results_frame(results: Iterable[EvalResult],
                  samples: dict[str, EvalSample] | None = None) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "sample_id": r.sample_id, "model_id": r.model_id, "task_name": r.task_name,
            "domain": r.domain.value, "overall_score": r.overall_score,
            "overall_label": r.overall_label.value,
        }
        for d in r.dimension_scores:
            row[d.dimension] = d.score
        if samples and r.sample_id in samples:
            row["difficulty"] = samples[r.sample_id].difficulty.value
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(results: Sequence[EvalResult], by: str = "task_name",
              samples: dict[str, EvalSample] | None = None) -> pd.DataFrame:
    """Mean score (+95% bootstrap CI) and label distribution grouped by ``by``."""
    df = results_frame(results, samples)
    if df.empty:
        return df
    out = []
    for key, g in df.groupby(by):
        mean, lo, hi = bootstrap_ci(g["overall_score"].tolist())
        row = {by: key, "n": len(g), "mean": round(mean, 4), "ci_low": round(lo, 4),
               "ci_high": round(hi, 4)}
        for lab in GradeLabel:
            row[f"pct_{lab.value}"] = round((g["overall_label"] == lab.value).mean(), 4)
        for dim in [c for c in df.columns if c in
                    ("correctness", "reasoning_quality", "citation_accuracy", "completeness")]:
            row[dim] = round(g[dim].mean(), 4)
        out.append(row)
    return pd.DataFrame(out).sort_values(by).reset_index(drop=True)


@dataclass
class Comparison:
    model_a: str
    model_b: str
    n_paired: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    wins_b: int
    wins_a: int
    ties: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def summary(self) -> str:
        sign = "+" if self.delta >= 0 else ""
        sig = "significant" if self.significant else "not significant"
        return (f"{self.model_b} vs {self.model_a}: {sign}{self.delta * 100:.1f} pts "
                f"(95% CI {self.ci_low * 100:+.1f} to {self.ci_high * 100:+.1f}, "
                f"p={self.p_value:.3g}, {sig}; n={self.n_paired})")


def compare_models(results_a: Sequence[EvalResult], results_b: Sequence[EvalResult],
                   seed: int = 0) -> Comparison:
    """Paired comparison on shared samples: bootstrap CI on the delta + Wilcoxon p-value."""
    a = {r.sample_id: r.overall_score for r in results_a}
    b = {r.sample_id: r.overall_score for r in results_b}
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("No overlapping sample_ids between the two result sets")
    xa = np.array([a[s] for s in shared])
    xb = np.array([b[s] for s in shared])
    diff = xb - xa
    _, lo, hi = bootstrap_ci(diff.tolist(), seed=seed)
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(xb, xa, zero_method="zsplit").pvalue)
    return Comparison(
        model_a=results_a[0].model_id, model_b=results_b[0].model_id, n_paired=len(shared),
        mean_a=float(xa.mean()), mean_b=float(xb.mean()), delta=float(diff.mean()),
        ci_low=lo, ci_high=hi, p_value=p,
        wins_b=int((diff > 1e-9).sum()), wins_a=int((diff < -1e-9).sum()),
        ties=int((np.abs(diff) <= 1e-9).sum()),
    )
