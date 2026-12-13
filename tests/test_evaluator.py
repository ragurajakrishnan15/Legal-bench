import pytest

from src.evaluator import aggregate, compare_models, get_grader, label_for
from src.evaluator.grader import HeuristicGrader, LLMGrader
from src.evaluator.rubrics import DIMENSIONS, default_rubric, get_rubric
from src.llm import get_client
from src.models import Difficulty, EvalSample, GradeLabel, LegalDomain


def _sample(ref, prompt="Question about the law that is long enough to be a prompt.",
            domain=LegalDomain.STATUTORY_INTERPRETATION):
    return EvalSample(sample_id="s1", task_name="t", domain=domain, difficulty=Difficulty.MEDIUM,
                      prompt=prompt, reference_answer=ref)


def test_label_thresholds():
    assert label_for(0.9) == GradeLabel.CORRECT
    assert label_for(0.5) == GradeLabel.PARTIAL
    assert label_for(0.1) == GradeLabel.INCORRECT


def test_domain_weights_differ():
    cit = default_rubric("x", LegalDomain.CITATION_VERIFICATION)
    w = {d.name: d.weight for d in cit.dimensions}
    assert w["citation_accuracy"] > w["reasoning_quality"]
    assert cit.dimension_names == DIMENSIONS


def test_rubric_yaml_override(tmp_path):
    from src.evaluator.rubrics import export_rubric
    r = default_rubric("my_task", LegalDomain.DUE_DILIGENCE)
    r.version = "9.9"
    export_rubric(r, tmp_path / "my_task.yaml")
    assert get_rubric("my_task", LegalDomain.DUE_DILIGENCE, tmp_path).version == "9.9"


def test_heuristic_rewards_reference_and_penalizes_wrong_conclusion():
    ref = ("Yes. Under 42 U.S.C. § 2000e(b), an employer is covered if it has 15 or more "
           "employees. The company had 17 employees, which meets the requirement.")
    s = _sample(ref)
    g = HeuristicGrader()
    good = g.grade(s, ref, "m")
    wrong = g.grade(s, ref.replace("Yes.", "No."), "m")
    assert good.overall_label == GradeLabel.CORRECT
    corr = {d.dimension: d.score for d in wrong.dimension_scores}["correctness"]
    assert corr <= 0.15
    assert wrong.overall_score < good.overall_score


def test_heuristic_penalizes_fabricated_citation():
    ref = "The correct citation is Miranda v. Arizona, 384 U.S. 436 (1966)."
    s = _sample(ref, domain=LegalDomain.CITATION_VERIFICATION)
    g = HeuristicGrader()
    ok = {d.dimension: d.score for d in g.grade(s, ref, "m").dimension_scores}
    bad = {d.dimension: d.score
           for d in g.grade(s, ref.replace("384", "391"), "m").dimension_scores}
    assert ok["citation_accuracy"] == 1.0
    assert bad["citation_accuracy"] < 0.2


def test_mock_skill_ordering(samples):
    grader = get_grader("mock:any")
    means = {}
    for m in ["mock:weak", "mock:strong"]:
        c = get_client(m)
        rs = [grader.grade(s, c.complete(s.prompt + "\n\nREFERENCE ANSWER: " +
                                         s.reference_answer), m) for s in samples]
        means[m] = sum(r.overall_score for r in rs) / len(rs)
        if m == "mock:weak":
            weak = rs
        else:
            strong = rs
    assert means["mock:strong"] > means["mock:weak"] + 0.1
    cmp = compare_models(weak, strong)
    assert cmp.delta > 0 and cmp.significant
    agg = aggregate(strong)
    assert set(agg.columns) >= {"task_name", "n", "mean", "ci_low", "ci_high"}
    assert (agg["ci_low"] <= agg["mean"]).all() and (agg["mean"] <= agg["ci_high"]).all()


class _BadJudge:
    """LLM client stand-in that returns garbage."""
    spec = get_client("mock:strong").spec
    model_id = "fake:judge"

    def complete_json(self, *a, **k):
        from src.llm import LLMError
        raise LLMError("bad json")


def test_llm_grader_falls_back_to_heuristic():
    g = LLMGrader(_BadJudge())
    r = g.grade(_sample("Yes. The rule applies because the facts meet it."), "Yes. It applies.",
                "m")
    assert g.fallback_count == 1
    assert len(r.dimension_scores) == 4


def test_llm_grader_parses_judge_json():
    class Judge(_BadJudge):
        def complete_json(self, *a, **k):
            return {"dimension_scores": [
                {"dimension": d, "label": "partial", "score": 0.5, "reasoning": "ok"}
                for d in DIMENSIONS]}
    r = LLMGrader(Judge()).grade(_sample("Answer here."), "resp", "m")
    assert r.overall_score == pytest.approx(0.5)
    assert all(d.label == GradeLabel.PARTIAL for d in r.dimension_scores)
