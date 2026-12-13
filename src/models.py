"""Core data models used across the pipeline."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class LegalDomain(str, Enum):
    CONTRACT_ANALYSIS = "contract_analysis"
    CASE_HOLDING = "case_holding"
    STATUTORY_INTERPRETATION = "statutory_interpretation"
    CITATION_VERIFICATION = "citation_verification"
    DUE_DILIGENCE = "due_diligence"
    REGULATORY_COMPLIANCE = "regulatory_compliance"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class GradeLabel(str, Enum):
    CORRECT = "correct"
    PARTIAL = "partial"
    INCORRECT = "incorrect"


# ---------------------------------------------------------------------------
# Synthetic data models
# ---------------------------------------------------------------------------

class EvalSample(BaseModel):
    """A single evaluation sample with full provenance."""

    sample_id: str = Field(description="Unique identifier")
    task_name: str = Field(description="Name of the eval task")
    domain: LegalDomain
    difficulty: Difficulty
    prompt: str = Field(description="The question / instruction given to the model")
    reference_answer: str = Field(description="Ground-truth or expert-quality answer")
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Provenance
    generation_config: dict[str, Any] = Field(
        default_factory=dict,
        description="LLM generation parameters used to create this sample",
    )
    source_template: str = Field(default="", description="Template ID used for generation")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    quality_score: float | None = Field(default=None, description="0-1 quality filter score")
    accepted: bool = Field(default=True, description="Whether this passed quality filtering")

    @computed_field
    @property
    def content_hash(self) -> str:
        """Deterministic hash for contamination detection."""
        payload = json.dumps(
            {"prompt": self.prompt, "reference": self.reference_answer},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class RubricDimension(BaseModel):
    """One axis of a multi-dimensional grading rubric."""

    name: str
    description: str
    weight: float = 1.0
    scoring_guide: dict[str, str] = Field(
        default_factory=dict,
        description="Maps score labels to descriptions, e.g. {'correct': '...', 'partial': '...'}",
    )


class Rubric(BaseModel):
    """A complete grading rubric for a task."""

    rubric_id: str
    task_name: str
    domain: LegalDomain
    dimensions: list[RubricDimension]
    version: str = "1.0"

    @property
    def dimension_names(self) -> list[str]:
        return [d.name for d in self.dimensions]


# ---------------------------------------------------------------------------
# Evaluation result models
# ---------------------------------------------------------------------------

class DimensionScore(BaseModel):
    """Score on a single rubric dimension."""

    dimension: str
    label: GradeLabel
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(default="", description="Grader's reasoning for this score")


class EvalResult(BaseModel):
    """Result of evaluating one model response against one sample."""

    sample_id: str
    model_id: str
    task_name: str
    domain: LegalDomain
    model_response: str
    dimension_scores: list[DimensionScore]
    overall_label: GradeLabel
    overall_score: float = Field(ge=0.0, le=1.0)
    grader_model: str = Field(default="", description="Which model did the grading")
    graded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExpertAnnotation(BaseModel):
    """An expert's annotation for calibrating automated graders."""

    sample_id: str
    annotator_id: str
    dimension_scores: list[DimensionScore]
    overall_label: GradeLabel
    overall_score: float = Field(ge=0.0, le=1.0)
    notes: str = ""
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional context, e.g. {'model_id': ...} when annotating a specific response",
    )


# ---------------------------------------------------------------------------
# Benchmark models
# ---------------------------------------------------------------------------

class TaskConfig(BaseModel):
    """Configuration for a single benchmark task."""

    task_name: str
    domain: LegalDomain
    difficulty: Difficulty
    description: str = ""
    sample_count: int = 0
    rubric_id: str = ""


class BenchmarkRun(BaseModel):
    """Metadata for a complete benchmark run."""

    run_id: str
    model_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    tasks: list[TaskConfig] = Field(default_factory=list)
    total_samples: int = 0
    overall_score: float = 0.0
    task_scores: dict[str, float] = Field(default_factory=dict)
    domain_scores: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Contamination models
# ---------------------------------------------------------------------------

class ContaminationReport(BaseModel):
    """Results of a contamination scan."""

    scan_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    training_set_size: int
    eval_set_size: int
    ngram_overlap_pct: float = Field(description="Percentage of eval samples with n-gram overlap")
    high_similarity_pairs: int = Field(description="Pairs exceeding embedding similarity threshold")
    exact_matches: int
    flagged_sample_ids: list[str] = Field(default_factory=list)
    threshold_config: dict[str, float] = Field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        return (
            self.ngram_overlap_pct < self.threshold_config.get("ngram_pct", 0.1)
            and self.exact_matches == 0
        )
