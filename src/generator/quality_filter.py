"""Quality scoring for generated samples.

The score combines cheap heuristic checks (always on) with an optional LLM judge score
(used when a real provider is configured). Heuristics catch structural failures —
template residue, trivial answers, answers that just restate the prompt, near duplicates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.llm import LLMClient, LLMError
from src.models import EvalSample
from src.text import ngrams, tokenize

_RESIDUE = re.compile(r"\{[a-z_]+\}|\[(?:INSERT|TODO|PLACEHOLDER)[^\]]*\]|lorem ipsum", re.I)

JUDGE_PROMPT = """You are reviewing a synthetic legal evaluation item for quality.

TASK: {task} ({domain}, {difficulty})
PROMPT:
{prompt}

REFERENCE ANSWER:
{reference}

Rate 0.0-1.0 how good this item is as a benchmark question: is the prompt clear and
self-contained, is the reference answer legally correct and complete, and is the difficulty
appropriate? Return JSON only: {{"score": <float>, "issues": ["..."]}}"""


@dataclass
class QualityResult:
    score: float
    checks: dict[str, float] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class QualityFilter:
    def __init__(self, threshold: float = 0.6, judge: LLMClient | None = None,
                 judge_weight: float = 0.5, dedup_threshold: float = 0.9):
        self.threshold = threshold
        self.judge = judge if judge is not None and judge.spec.provider != "mock" else None
        self.judge_weight = judge_weight
        self.dedup_threshold = dedup_threshold
        self._seen: list[set] = []

    def heuristic(self, sample: EvalSample) -> QualityResult:
        issues: list[str] = []
        checks: dict[str, float] = {}
        p_tok, r_tok = tokenize(sample.prompt), tokenize(sample.reference_answer)

        checks["prompt_length"] = min(1.0, len(p_tok) / 25)
        if len(p_tok) < 12:
            issues.append("prompt too short")

        checks["reference_length"] = min(1.0, len(r_tok) / 8)
        if len(r_tok) < 4:
            issues.append("reference answer trivial")

        residue = bool(_RESIDUE.search(sample.prompt + sample.reference_answer))
        checks["no_template_residue"] = 0.0 if residue else 1.0
        if residue:
            issues.append("template residue / placeholder text")

        # A reference that adds nothing beyond the prompt is usually a bad item.
        novel = 1 - (len(set(r_tok) & set(p_tok)) / max(1, len(set(r_tok))))
        checks["reference_adds_content"] = min(1.0, 0.4 + novel)

        grams = ngrams(p_tok, 5)
        dup = max((jaccard(grams, g) for g in self._seen), default=0.0)
        checks["not_near_duplicate"] = 0.0 if dup >= self.dedup_threshold else 1.0
        if dup >= self.dedup_threshold:
            issues.append(f"near-duplicate of an accepted sample (jaccard={dup:.2f})")

        weights = {"prompt_length": 1, "reference_length": 1, "no_template_residue": 2,
                   "reference_adds_content": 1, "not_near_duplicate": 2}
        score = sum(checks[k] * w for k, w in weights.items()) / sum(weights.values())
        # Hard failures cap the score below any sensible threshold.
        if residue or dup >= self.dedup_threshold:
            score = min(score, 0.3)
        return QualityResult(score=round(score, 4), checks=checks, issues=issues)

    def llm_score(self, sample: EvalSample) -> tuple[float | None, list[str]]:
        if self.judge is None:
            return None, []
        try:
            out = self.judge.complete_json(JUDGE_PROMPT.format(
                task=sample.task_name, domain=sample.domain.value,
                difficulty=sample.difficulty.value, prompt=sample.prompt,
                reference=sample.reference_answer))
            return float(max(0.0, min(1.0, out.get("score", 0.0)))), list(out.get("issues", []))
        except (LLMError, TypeError, ValueError) as e:
            return None, [f"judge error: {e}"]

    def score(self, sample: EvalSample) -> QualityResult:
        res = self.heuristic(sample)
        llm, llm_issues = self.llm_score(sample)
        if llm is not None:
            res.checks["llm_judge"] = llm
            res.score = round((1 - self.judge_weight) * res.score + self.judge_weight * llm, 4)
            res.issues.extend(llm_issues)
        return res

    def apply(self, sample: EvalSample) -> EvalSample:
        """Score the sample, set ``quality_score``/``accepted``, and remember accepted items."""
        res = self.score(sample)
        sample.quality_score = res.score
        sample.accepted = res.score >= self.threshold
        sample.metadata["quality_checks"] = res.checks
        if res.issues:
            sample.metadata["quality_issues"] = res.issues
        if sample.accepted:
            self._seen.append(ngrams(tokenize(sample.prompt), 5))
        return sample
