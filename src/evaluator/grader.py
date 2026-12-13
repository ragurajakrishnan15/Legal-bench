"""Graders: LLM-as-judge and an offline heuristic grader.

Both return an :class:`EvalResult` with one :class:`DimensionScore` per rubric dimension.
The heuristic grader is what runs with the ``mock`` provider; it is also used as a fallback
when an LLM judge returns unparseable output.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from src.evaluator.rubrics import CITATION, COMPLETENESS, CORRECTNESS, REASONING, get_rubric
from src.evaluator.scorer import label_for, weighted_overall
from src.llm import LLMClient, LLMError, get_client
from src.models import DimensionScore, EvalResult, EvalSample, GradeLabel, Rubric
from src.text import extract_citations, split_sentences, tokenize

STOPWORDS = set("""a an and are as at be been by for from has have in into is it its of on or
that the their this to was were which with will shall may must not no any all each other
under such than then there these those under upon would could should does do""".split())

REASONING_MARKERS = re.compile(
    r"\b(because|since|therefore|thus|under|pursuant|applies|apply|requires|so that|hence|"
    r"as a result|the rule|the test|meets|fails|exception)\b", re.I)

_POLARITY = re.compile(r"^\W*(yes|no|partly|partially)\b", re.I)
_CHOICE = re.compile(r"^\W*\(([A-E])\)")


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


class Grader(ABC):
    name: str = "grader"

    @abstractmethod
    def grade_dimensions(self, sample: EvalSample, response: str, rubric: Rubric
                         ) -> list[DimensionScore]:
        ...

    def grade(self, sample: EvalSample, response: str, model_id: str,
              rubric: Rubric | None = None) -> EvalResult:
        rubric = rubric or get_rubric(sample.task_name, sample.domain)
        dims = self.grade_dimensions(sample, response, rubric)
        overall = weighted_overall(dims, rubric)
        return EvalResult(
            sample_id=sample.sample_id,
            model_id=model_id,
            task_name=sample.task_name,
            domain=sample.domain,
            model_response=response,
            dimension_scores=dims,
            overall_label=label_for(overall),
            overall_score=overall,
            grader_model=self.name,
        )


class HeuristicGrader(Grader):
    """Reference-based grader. Deterministic, fast, and offline — but shallow.

    Calibrating it against expert annotations (see ``src.calibration``) tells you exactly how
    far to trust it.
    """

    name = "heuristic-v1"

    def correctness(self, ref: str, resp: str) -> tuple[float, str]:
        ref_tok, resp_tok = set(content_tokens(ref)), set(content_tokens(resp))
        recall = len(ref_tok & resp_tok) / max(1, len(ref_tok))
        precision = len(ref_tok & resp_tok) / max(1, len(resp_tok))
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        score, why = f1, f"content F1={f1:.2f}"
        rp, sp = _POLARITY.match(ref), _POLARITY.match(resp)
        if rp:
            if not sp or rp.group(1).lower()[:4] != sp.group(1).lower()[:4]:
                return min(score, 0.15), f"{why}; conclusion does not match '{rp.group(1)}'"
            score = max(score, 0.6)
        rc, sc = _CHOICE.match(ref), _CHOICE.match(resp)
        if rc:
            if not sc or rc.group(1) != sc.group(1):
                return min(score, 0.15), f"{why}; chose wrong option"
            score = max(score, 0.7)
        return min(1.0, score * 1.15), why

    def citation(self, ref: str, resp: str) -> tuple[float, str]:
        ref_c, resp_c = extract_citations(ref), extract_citations(resp)
        if not ref_c and not resp_c:
            return 1.0, "no citations required or given"
        if not ref_c:
            return 0.7, f"{len(resp_c)} unverifiable citation(s) not in reference"
        found = ref_c & resp_c
        wrong = resp_c - ref_c
        recall = len(found) / len(ref_c)
        penalty = 0.35 * len(wrong)
        score = max(0.0, recall - penalty)
        why = f"{len(found)}/{len(ref_c)} reference citations present"
        if wrong:
            why += f"; {len(wrong)} citation(s) not in reference: {sorted(wrong)[:3]}"
        return score, why

    def reasoning(self, ref: str, resp: str) -> tuple[float, str]:
        markers = len(REASONING_MARKERS.findall(resp))
        n_sent = len(split_sentences(resp))
        structure = min(1.0, 0.35 * markers + 0.15 * n_sent)
        ref_tok, resp_tok = set(content_tokens(ref)), set(content_tokens(resp))
        grounding = len(ref_tok & resp_tok) / max(1, len(ref_tok))
        score = 0.5 * structure + 0.5 * grounding
        return score, f"{markers} reasoning markers, {n_sent} sentences, grounding={grounding:.2f}"

    def completeness(self, ref: str, resp: str) -> tuple[float, str]:
        resp_tok = set(content_tokens(resp))
        sents = split_sentences(ref)
        covered = 0
        for s in sents:
            toks = set(content_tokens(s))
            if toks and len(toks & resp_tok) / len(toks) >= 0.6:
                covered += 1
        score = covered / max(1, len(sents))
        return score, f"{covered}/{len(sents)} reference elements covered"

    def grade_dimensions(self, sample, response, rubric):
        ref = sample.reference_answer
        fns = {CORRECTNESS: self.correctness, CITATION: self.citation,
               REASONING: self.reasoning, COMPLETENESS: self.completeness}
        out = []
        for dim in rubric.dimension_names:
            fn = fns.get(dim, self.correctness)
            score, why = fn(ref, response)
            score = round(max(0.0, min(1.0, score)), 4)
            out.append(DimensionScore(dimension=dim, label=label_for(score), score=score,
                                      reasoning=why))
        return out


JUDGE_SYSTEM = ("You are an exacting legal grader. You compare a model's answer to a reference "
                "answer written by a legal expert and score it on a rubric. Be strict about "
                "fabricated or altered citations.")

JUDGE_PROMPT = """Grade the MODEL ANSWER against the REFERENCE ANSWER.

TASK: {task} ({domain})
QUESTION:
{prompt}

REFERENCE ANSWER:
{reference}

MODEL ANSWER:
{response}

RUBRIC DIMENSIONS:
{rubric}

For each dimension give a label (correct | partial | incorrect), a score from 0.0 to 1.0, and a
one-sentence reasoning. Return JSON only, in this exact shape:
{{"dimension_scores": [{{"dimension": "<name>", "label": "<label>", "score": <float>,
"reasoning": "<text>"}}]}}"""


class LLMGrader(Grader):
    """LLM-as-judge using the rubric's scoring guides. Falls back to heuristics on failure."""

    def __init__(self, client: LLMClient, fallback: Grader | None = None):
        self.client = client
        self.fallback = fallback or HeuristicGrader()
        self.name = client.model_id
        self.fallback_count = 0

    @staticmethod
    def format_rubric(rubric: Rubric) -> str:
        lines = []
        for d in rubric.dimensions:
            guide = "; ".join(f"{k}: {v}" for k, v in d.scoring_guide.items())
            lines.append(f"- {d.name}: {d.description} [{guide}]")
        return "\n".join(lines)

    def grade_dimensions(self, sample, response, rubric):
        prompt = JUDGE_PROMPT.format(
            task=sample.task_name, domain=sample.domain.value, prompt=sample.prompt,
            reference=sample.reference_answer, response=response,
            rubric=self.format_rubric(rubric))
        try:
            data = self.client.complete_json(prompt, system=JUDGE_SYSTEM, temperature=0.0)
            by_name = {d["dimension"]: d for d in data["dimension_scores"]}
            out = []
            for dim in rubric.dimension_names:
                d = by_name[dim]
                score = float(max(0.0, min(1.0, d["score"])))
                try:
                    label = GradeLabel(str(d.get("label", "")).lower())
                except ValueError:
                    label = label_for(score)
                out.append(DimensionScore(dimension=dim, label=label, score=score,
                                          reasoning=str(d.get("reasoning", ""))))
            return out
        except (LLMError, KeyError, TypeError, ValueError):
            self.fallback_count += 1
            return self.fallback.grade_dimensions(sample, response, rubric)


def get_grader(model_id: str | None = None) -> Grader:
    """``mock:*`` (or ``heuristic``) → heuristic grader; anything else → LLM judge."""
    if model_id in (None, "heuristic") or str(model_id).startswith("mock"):
        return HeuristicGrader()
    return LLMGrader(get_client(model_id))
