"""Grader calibration reports and reliability tracking over time."""

from __future__ import annotations

import random
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from src.calibration.agreement import (
    cohen_kappa,
    icc,
    interpret_icc,
    interpret_kappa,
    krippendorff_alpha,
)
from src.calibration.confusion import confusion_matrix
from src.config import CalibrationConfig
from src.evaluator.scorer import LABEL_ORDER, label_for
from src.io import iter_jsonl, write_jsonl
from src.models import DimensionScore, EvalResult, ExpertAnnotation

LABELS = [lab.value for lab in LABEL_ORDER]  # incorrect < partial < correct


class DimensionAgreement(BaseModel):
    dimension: str
    n: int
    kappa: float
    weighted_kappa: float
    icc: float
    interpretation: str
    status: str  # good | moderate | poor


class CalibrationReport(BaseModel):
    report_id: str
    domain: str = "all"
    grader_model: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    n_matched: int
    n_unmatched: int = 0
    kappa: float
    weighted_kappa: float
    icc_2_1: float
    icc_3_1: float
    krippendorff_alpha: float
    mean_score_bias: float = Field(description="mean(grader − expert) overall score")
    dimensions: list[DimensionAgreement] = Field(default_factory=list)
    confusion: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    simulated_annotations: bool = False

    @property
    def trustworthy(self) -> bool:
        return not self.warnings

    def render(self) -> str:
        lines = [f"Grader Calibration Report — {self.domain}",
                 "━" * 46]
        if self.simulated_annotations:
            lines.append("NOTE: computed against SIMULATED expert annotations (demo only)")
        lines += [
            f"Matched annotations: {self.n_matched}  (grader: {self.grader_model or 'n/a'})",
            f"Overall Cohen's κ:  {self.kappa:.2f} ({interpret_kappa(self.kappa)} agreement)",
            f"Weighted κ (quad.): {self.weighted_kappa:.2f}",
            f"ICC(2,1) absolute:  {self.icc_2_1:.2f} ({interpret_icc(self.icc_2_1)})",
            f"ICC(3,1) consistency: {self.icc_3_1:.2f}",
            f"Krippendorff α (ordinal): {self.krippendorff_alpha:.2f}",
            f"Mean score bias (grader − expert): {self.mean_score_bias:+.3f}",
            "",
            "Per-dimension:",
        ]
        for d in self.dimensions:
            filled = int(round(max(0.0, d.kappa) * 20))
            bar = "█" * filled + "░" * (20 - filled)
            lines.append(f"  {d.dimension:<18} κ={d.kappa:.2f}  {bar}  {d.status}")
        if self.confusion:
            from src.calibration.confusion import ConfusionMatrix
            cm = ConfusionMatrix(self.confusion["labels"], np.array(self.confusion["matrix"]))
            lines += ["", "Confusion Matrix (Expert × Grader):", cm.format()]
        for w in self.warnings:
            lines.append(f"⚠ {w}")
        return "\n".join(lines)


def _status(k: float, cfg: CalibrationConfig) -> str:
    if k >= cfg.kappa_good_threshold:
        return "good"
    if k >= cfg.kappa_warning_threshold:
        return "moderate"
    return "poor"


def _safe(fn, *args, **kw) -> float:
    try:
        v = fn(*args, **kw)
        return float(v) if v is not None else float("nan")
    except (ValueError, ZeroDivisionError):
        return float("nan")


def calibrate(results: Sequence[EvalResult], annotations: Sequence[ExpertAnnotation],
              config: CalibrationConfig | None = None, domain: str | None = None,
              report_id: str | None = None) -> CalibrationReport:
    """Compare automated grades with expert annotations on matched samples."""
    cfg = config or CalibrationConfig()
    if domain and domain != "all":
        results = [r for r in results if r.domain.value == domain]

    by_key: dict[tuple[str, str], EvalResult] = {}
    by_sample: dict[str, EvalResult] = {}
    for r in results:
        by_key[(r.sample_id, r.model_id)] = r
        by_sample.setdefault(r.sample_id, r)

    pairs: list[tuple[EvalResult, ExpertAnnotation]] = []
    unmatched = 0
    for a in annotations:
        model_id = a.metadata.get("model_id") if hasattr(a, "metadata") else None
        r = by_key.get((a.sample_id, model_id)) if model_id else by_sample.get(a.sample_id)
        if r is None:
            unmatched += 1
        else:
            pairs.append((r, a))
    if not pairs:
        raise ValueError("No annotations matched any evaluation result (check sample_ids)")

    g_lab = [r.overall_label.value for r, _ in pairs]
    e_lab = [a.overall_label.value for _, a in pairs]
    g_s = np.array([r.overall_score for r, _ in pairs])
    e_s = np.array([a.overall_score for _, a in pairs])
    ordinal = {lab: i for i, lab in enumerate(LABELS)}

    warnings: list[str] = []
    if len(pairs) < cfg.min_annotations:
        warnings.append(f"only {len(pairs)} matched annotations (< {cfg.min_annotations}); "
                        "estimates are unstable")

    dims: list[DimensionAgreement] = []
    dim_names = sorted({d.dimension for r, _ in pairs for d in r.dimension_scores})
    for dim in dim_names:
        gd, ed = [], []
        for r, a in pairs:
            g = next((d for d in r.dimension_scores if d.dimension == dim), None)
            e = next((d for d in a.dimension_scores if d.dimension == dim), None)
            if g and e:
                gd.append(g)
                ed.append(e)
        if len(gd) < 2:
            continue
        k = _safe(cohen_kappa, [x.label.value for x in ed], [x.label.value for x in gd], LABELS)
        wk = _safe(cohen_kappa, [x.label.value for x in ed], [x.label.value for x in gd],
                   LABELS, "quadratic")
        ic = _safe(icc, np.column_stack([[x.score for x in ed], [x.score for x in gd]]))
        status = _status(k, cfg)
        dims.append(DimensionAgreement(dimension=dim, n=len(gd), kappa=round(k, 4),
                                       weighted_kappa=round(wk, 4), icc=round(ic, 4),
                                       interpretation=interpret_kappa(k), status=status))
        if k < cfg.kappa_good_threshold:
            warnings.append(f"{dim} below {cfg.kappa_good_threshold} threshold (κ={k:.2f}) — "
                            "review grading prompts")

    kappa = _safe(cohen_kappa, e_lab, g_lab, LABELS)
    if kappa < cfg.kappa_warning_threshold:
        warnings.insert(0, f"overall κ={kappa:.2f} below warning threshold "
                           f"{cfg.kappa_warning_threshold}; do not trust automated grades alone")
    cm = confusion_matrix(e_lab, g_lab)
    graders = sorted({r.grader_model for r, _ in pairs})
    return CalibrationReport(
        report_id=report_id or f"cal_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}",
        domain=domain or "all",
        grader_model=",".join(graders),
        n_matched=len(pairs),
        n_unmatched=unmatched,
        kappa=round(kappa, 4),
        weighted_kappa=round(_safe(cohen_kappa, e_lab, g_lab, LABELS, "quadratic"), 4),
        icc_2_1=round(_safe(icc, np.column_stack([e_s, g_s]), "ICC(2,1)"), 4),
        icc_3_1=round(_safe(icc, np.column_stack([e_s, g_s]), "ICC(3,1)"), 4),
        krippendorff_alpha=round(_safe(krippendorff_alpha, np.vstack(
            [[ordinal[x] for x in e_lab], [ordinal[x] for x in g_lab]]), "ordinal"), 4),
        mean_score_bias=round(float((g_s - e_s).mean()), 4),
        dimensions=dims,
        confusion=cm.to_dict(),
        warnings=warnings,
        simulated_annotations=any(a.annotator_id.startswith("simulated") for _, a in pairs),
    )


# ---------------------------------------------------------------------------
# Simulated expert annotations (demo / testing only)
# ---------------------------------------------------------------------------

DEFAULT_DIMENSION_BIAS = {
    # Simulated experts are stricter on citations than the heuristic grader, mirroring the
    # most common real-world disagreement.
    "citation_accuracy": -0.12,
    "reasoning_quality": -0.05,
}


def simulate_annotations(results: Sequence[EvalResult], noise: float = 0.08,
                         dimension_bias: dict[str, float] | None = None, seed: int = 0,
                         fraction: float = 1.0) -> list[ExpertAnnotation]:
    """Create *simulated* expert annotations by perturbing grader scores.

    Annotations are marked with ``annotator_id='simulated-expert-N'``. They exist so the
    calibration workflow can be demonstrated end-to-end without real annotators; never treat
    calibration against them as evidence of grader quality.
    """
    bias = DEFAULT_DIMENSION_BIAS if dimension_bias is None else dimension_bias
    rng = random.Random(seed)
    out: list[ExpertAnnotation] = []
    for r in results:
        if rng.random() > fraction:
            continue
        dims = []
        for d in r.dimension_scores:
            s = min(1.0, max(0.0, d.score + bias.get(d.dimension, 0.0) + rng.gauss(0, noise)))
            dims.append(DimensionScore(dimension=d.dimension, label=label_for(s),
                                       score=round(s, 4), reasoning="simulated"))
        overall = min(1.0, max(0.0, r.overall_score + rng.gauss(0, noise)
                               + float(np.mean([bias.get(d.dimension, 0.0)
                                                for d in r.dimension_scores] or [0]))))
        out.append(ExpertAnnotation(
            sample_id=r.sample_id, annotator_id=f"simulated-expert-{rng.randint(1, 3)}",
            dimension_scores=dims, overall_label=label_for(overall),
            overall_score=round(overall, 4), notes="SIMULATED annotation",
            metadata={"model_id": r.model_id}))
    return out


# ---------------------------------------------------------------------------
# Reliability history
# ---------------------------------------------------------------------------


class ReliabilityTracker:
    """Append-only log of calibration summaries for drift detection."""

    def __init__(self, path: str | Path = "data/provenance/grader_reliability.jsonl"):
        self.path = Path(path)

    def record(self, report: CalibrationReport) -> None:
        write_jsonl(self.path, [{
            "report_id": report.report_id, "created_at": report.created_at.isoformat(),
            "domain": report.domain, "grader_model": report.grader_model,
            "n": report.n_matched, "kappa": report.kappa, "icc_2_1": report.icc_2_1,
            "dimensions": {d.dimension: d.kappa for d in report.dimensions},
            "simulated": report.simulated_annotations,
        }], append=True)

    def history(self, domain: str | None = None, grader_model: str | None = None
                ) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = list(iter_jsonl(self.path))
        if domain:
            rows = [r for r in rows if r["domain"] == domain]
        if grader_model:
            rows = [r for r in rows if r["grader_model"] == grader_model]
        return rows

    def drift(self, domain: str | None = None, grader_model: str | None = None,
              tolerance: float = 0.1) -> list[str]:
        """Warnings for kappa drops larger than ``tolerance`` between the last two reports."""
        h = self.history(domain, grader_model)
        if len(h) < 2:
            return []
        prev, cur = h[-2], h[-1]
        out = []
        if prev["kappa"] - cur["kappa"] > tolerance:
            out.append(f"overall κ dropped {prev['kappa']:.2f} → {cur['kappa']:.2f}")
        for dim, k in cur["dimensions"].items():
            p = prev["dimensions"].get(dim)
            if p is not None and p - k > tolerance:
                out.append(f"{dim} κ dropped {p:.2f} → {k:.2f}")
        return out
