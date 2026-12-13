"""Multi-dimensional grading rubrics.

Every task is graded on four dimensions. Domains re-weight them — e.g. citation
verification puts most weight on ``citation_accuracy``. Rubrics can be overridden per task with
YAML files in ``configs/rubrics/`` (see ``default.yaml`` for the format).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from src.models import LegalDomain, Rubric, RubricDimension

CORRECTNESS = "correctness"
REASONING = "reasoning_quality"
CITATION = "citation_accuracy"
COMPLETENESS = "completeness"
DIMENSIONS = [CORRECTNESS, REASONING, CITATION, COMPLETENESS]

BASE_DIMENSIONS: dict[str, RubricDimension] = {
    CORRECTNESS: RubricDimension(
        name=CORRECTNESS,
        description="Is the legal conclusion right and consistent with the reference answer?",
        scoring_guide={
            "correct": "Reaches the same conclusion as the reference with no legal errors.",
            "partial": "Right direction but with a material error, hedge, or missing element.",
            "incorrect": "Wrong conclusion, or no conclusion.",
        },
    ),
    REASONING: RubricDimension(
        name=REASONING,
        description="Does the response state the governing rule and apply it to the facts?",
        scoring_guide={
            "correct": "Identifies the rule and applies it to the specific facts step by step.",
            "partial": "States a rule or a conclusion but the application is thin or generic.",
            "incorrect": "No discernible reasoning, or reasoning that contradicts the rule.",
        },
    ),
    CITATION: RubricDimension(
        name=CITATION,
        description="Are cited authorities and clause/section references real and accurate?",
        scoring_guide={
            "correct": "All citations match the reference; no fabricated or altered citations.",
            "partial": "Some required citations missing, or minor citation errors.",
            "incorrect": "Fabricated or materially wrong citations.",
        },
    ),
    COMPLETENESS: RubricDimension(
        name=COMPLETENESS,
        description="Does the response cover every element the reference answer covers?",
        scoring_guide={
            "correct": "Covers all elements of the reference answer.",
            "partial": "Covers some elements but omits at least one material point.",
            "incorrect": "Omits most of the required elements.",
        },
    ),
}

DOMAIN_WEIGHTS: dict[LegalDomain, dict[str, float]] = {
    LegalDomain.CONTRACT_ANALYSIS: {CORRECTNESS: 1.5, REASONING: 1.0, CITATION: 1.0,
                                    COMPLETENESS: 1.0},
    LegalDomain.CASE_HOLDING: {CORRECTNESS: 1.5, REASONING: 1.5, CITATION: 0.75,
                               COMPLETENESS: 0.75},
    LegalDomain.STATUTORY_INTERPRETATION: {CORRECTNESS: 1.5, REASONING: 1.25, CITATION: 1.0,
                                           COMPLETENESS: 0.75},
    LegalDomain.CITATION_VERIFICATION: {CORRECTNESS: 1.0, REASONING: 0.5, CITATION: 2.0,
                                        COMPLETENESS: 0.5},
    LegalDomain.DUE_DILIGENCE: {CORRECTNESS: 1.0, REASONING: 0.5, CITATION: 0.5,
                                COMPLETENESS: 2.0},
    LegalDomain.REGULATORY_COMPLIANCE: {CORRECTNESS: 1.5, REASONING: 1.0, CITATION: 1.0,
                                        COMPLETENESS: 1.0},
}

RUBRIC_DIR = Path("configs/rubrics")


def default_rubric(task_name: str, domain: LegalDomain) -> Rubric:
    weights = DOMAIN_WEIGHTS[domain]
    return Rubric(
        rubric_id=f"{task_name}_default",
        task_name=task_name,
        domain=domain,
        dimensions=[BASE_DIMENSIONS[d].model_copy(update={"weight": weights[d]})
                    for d in DIMENSIONS],
    )


def load_rubric_file(path: str | Path) -> Rubric:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Rubric.model_validate(data)


def get_rubric(task_name: str, domain: LegalDomain, rubric_dir: str | Path | None = None
               ) -> Rubric:
    """Task-specific YAML rubric if present, otherwise the domain-weighted default."""
    path = Path(rubric_dir or RUBRIC_DIR) / f"{task_name}.yaml"
    if path.exists():
        return load_rubric_file(path)
    return default_rubric(task_name, domain)


def export_rubric(rubric: Rubric, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        yaml.safe_dump(rubric.model_dump(mode="json"), sort_keys=False, width=100),
        encoding="utf-8")
