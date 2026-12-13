"""Convert graded evaluation results into chosen/rejected preference pairs (DPO / RLHF)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from typing import Any

from pydantic import BaseModel, Field

from src.models import EvalResult, EvalSample, ExpertAnnotation


class PreferencePair(BaseModel):
    sample_id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_score: float
    rejected_score: float
    chosen_model: str = ""
    rejected_model: str = ""
    reward_signal: str = Field(default="", description="Rubric-grounded reason for preference")
    domain: str
    task_name: str = ""
    score_source: str = "grader"  # grader | expert

    @property
    def margin(self) -> float:
        return self.chosen_score - self.rejected_score

    def to_format(self, fmt: str = "dpo") -> dict[str, Any]:
        if fmt == "dpo":
            return {"prompt": self.prompt, "chosen": self.chosen, "rejected": self.rejected,
                    "metadata": self.model_dump(exclude={"prompt", "chosen", "rejected"})}
        if fmt == "rlhf":
            return {"prompt": self.prompt,
                    "responses": [self.chosen, self.rejected],
                    "scores": [self.chosen_score, self.rejected_score],
                    "ranking": [0, 1], "reward_signal": self.reward_signal,
                    "sample_id": self.sample_id, "domain": self.domain}
        if fmt == "full":
            return self.model_dump()
        raise ValueError("fmt must be 'dpo', 'rlhf', or 'full'")


def _reward_signal(chosen: EvalResult, rejected: EvalResult,
                   expert: dict[str, ExpertAnnotation]) -> str:
    """Explain the preference using the dimensions with the largest score gap."""
    def dims(r: EvalResult) -> dict[str, tuple[float, str]]:
        ann = expert.get(r.model_id)
        src = ann.dimension_scores if ann else r.dimension_scores
        return {d.dimension: (d.score, d.reasoning) for d in src}

    c, r = dims(chosen), dims(rejected)
    gaps = sorted(((c[k][0] - r[k][0], k) for k in c if k in r), reverse=True)
    parts = []
    for gap, k in gaps[:2]:
        if gap <= 0.05:
            continue
        parts.append(f"{k}: chosen {c[k][0]:.2f} vs rejected {r[k][0]:.2f}"
                     + (f" — rejected: {r[k][1]}" if r[k][1] else ""))
    return "; ".join(parts) or "chosen scored higher overall"


def build_preference_pairs(results: Sequence[EvalResult],
                           samples: Sequence[EvalSample] | dict[str, EvalSample],
                           annotations: Sequence[ExpertAnnotation] | None = None,
                           min_score_gap: float = 0.3,
                           reference_as_chosen: bool = False) -> list[PreferencePair]:
    """Pair responses to the same prompt whose scores differ by at least ``min_score_gap``.

    * With several models' results, every pair of responses per sample is considered.
    * ``annotations`` (keyed by sample_id + metadata.model_id) override grader scores — the
      expert judgment becomes the reward signal.
    * ``reference_as_chosen`` also pairs the expert reference answer against each response
      that falls short of it by ``min_score_gap`` (useful with a single model's results).
    """
    smap = samples if isinstance(samples, dict) else {s.sample_id: s for s in samples}
    expert: dict[str, dict[str, ExpertAnnotation]] = defaultdict(dict)
    for a in annotations or []:
        expert[a.sample_id][a.metadata.get("model_id", "")] = a

    def score(r: EvalResult) -> tuple[float, str]:
        e = expert.get(r.sample_id, {})
        ann = e.get(r.model_id) or e.get("")
        return (ann.overall_score, "expert") if ann else (r.overall_score, "grader")

    grouped: dict[str, list[EvalResult]] = defaultdict(list)
    for r in results:
        if r.sample_id in smap and not r.model_response.startswith("[ERROR"):
            grouped[r.sample_id].append(r)

    pairs: list[PreferencePair] = []
    for sid, rs in grouped.items():
        sample = smap[sid]
        seen: set[str] = set()
        uniq = []
        for r in rs:  # identical responses carry no preference signal
            if r.model_response.strip() not in seen:
                seen.add(r.model_response.strip())
                uniq.append(r)
        for a, b in combinations(uniq, 2):
            (sa, src_a), (sb, src_b) = score(a), score(b)
            if abs(sa - sb) < min_score_gap:
                continue
            (hi, s_hi), (lo, s_lo) = ((a, sa), (b, sb)) if sa > sb else ((b, sb), (a, sa))
            pairs.append(PreferencePair(
                sample_id=sid, prompt=sample.prompt, chosen=hi.model_response,
                rejected=lo.model_response, chosen_score=round(s_hi, 4),
                rejected_score=round(s_lo, 4), chosen_model=hi.model_id,
                rejected_model=lo.model_id,
                reward_signal=_reward_signal(hi, lo, expert.get(sid, {})),
                domain=sample.domain.value, task_name=sample.task_name,
                score_source="expert" if "expert" in (src_a, src_b) else "grader"))
        if reference_as_chosen:
            for r in uniq:
                s, src = score(r)
                if 1.0 - s >= min_score_gap:
                    pairs.append(PreferencePair(
                        sample_id=sid, prompt=sample.prompt, chosen=sample.reference_answer,
                        rejected=r.model_response, chosen_score=1.0, rejected_score=round(s, 4),
                        chosen_model="reference", rejected_model=r.model_id,
                        reward_signal="expert reference answer; rejected response scored "
                                      + ", ".join(f"{d.dimension}={d.score:.2f}"
                                                  for d in r.dimension_scores),
                        domain=sample.domain.value, task_name=sample.task_name,
                        score_source=src))
    return pairs
