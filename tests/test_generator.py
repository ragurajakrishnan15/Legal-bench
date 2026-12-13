import random

import pytest

from src.generator import TASK_TEMPLATES, SyntheticDataGenerator
from src.generator.quality_filter import QualityFilter
from src.generator.templates import tasks_for
from src.models import Difficulty, EvalSample, LegalDomain


def test_every_domain_has_two_tasks():
    for domain in LegalDomain:
        assert len([t for t in TASK_TEMPLATES.values() if t.domain == domain]) == 2


@pytest.mark.parametrize("name", sorted(TASK_TEMPLATES))
def test_templates_render_cleanly_at_every_difficulty(name):
    t = TASK_TEMPLATES[name]
    for d in Difficulty:
        for seed in range(15):
            prompt, ref, meta = t.render(random.Random(seed), d)
            assert len(prompt) > 40 and len(ref) > 15
            assert "{" not in prompt + ref and "}" not in prompt + ref
            assert isinstance(meta, dict)


def test_render_is_deterministic():
    t = TASK_TEMPLATES["risk_flagging"]
    a = t.render(random.Random(7), Difficulty.HARD)
    b = t.render(random.Random(7), Difficulty.HARD)
    assert a == b


def test_statute_application_reference_matches_threshold():
    t = TASK_TEMPLATES["statute_application"]
    for seed in range(40):
        _, ref, meta = t.render(random.Random(seed), Difficulty.MEDIUM)
        assert ref.startswith("Yes") == meta["covered"]


def test_tasks_for_filters():
    assert {t.domain for t in tasks_for(["due_diligence"])} == {LegalDomain.DUE_DILIGENCE}
    assert [t.task_name for t in tasks_for(tasks=["clause_extraction"])] == ["clause_extraction"]
    with pytest.raises(ValueError):
        tasks_for(tasks=["nope"])


def test_generator_produces_provenance(samples):
    assert len(samples) == 4 * len(TASK_TEMPLATES)
    s = samples[0]
    assert s.accepted and s.quality_score >= 0.6
    assert s.generation_config["seed_template"] == s.source_template
    assert s.generation_config["strategy"] == "template"
    assert len({x.sample_id for x in samples}) == len(samples)


def test_generator_difficulty_and_domain(mock_gen_config):
    out = SyntheticDataGenerator(mock_gen_config).generate(
        domains=["contract_analysis"], difficulty="hard", samples_per_task=3)
    assert len(out) == 6
    assert {s.difficulty for s in out} == {Difficulty.HARD}


def _sample(prompt: str, ref: str) -> EvalSample:
    return EvalSample(sample_id="x", task_name="t", domain=LegalDomain.CONTRACT_ANALYSIS,
                      difficulty=Difficulty.EASY, prompt=prompt, reference_answer=ref)


def test_quality_filter_rejects_residue_and_duplicates():
    qf = QualityFilter(threshold=0.6)
    good = _sample("Identify the governing law clause in the following agreement between "
                   "Alpha Corp and Beta LLC and explain its effect on disputes.",
                   "Clause 4.1 selects Delaware law without regard to conflicts principles.")
    assert qf.apply(good).accepted
    assert not qf.apply(_sample(good.prompt, good.reference_answer)).accepted  # duplicate
    bad = _sample("Identify the {clause} clause in this agreement between the parties here "
                  "and explain what it means for them.", "It is Clause 1.")
    assert not qf.apply(bad).accepted


def test_no_double_periods_after_abbreviated_names():
    for t in TASK_TEMPLATES.values():
        for seed in range(25):
            p, r, _ = t.render(random.Random(seed), t.difficulties[-1])
            assert ".." not in p and ".." not in r
