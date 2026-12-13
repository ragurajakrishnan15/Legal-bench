from src.models import Difficulty, EvalSample, LegalDomain


def test_content_hash_is_deterministic():
    kwargs = dict(
        sample_id="s1",
        task_name="clause_extraction",
        domain=LegalDomain.CONTRACT_ANALYSIS,
        difficulty=Difficulty.EASY,
        prompt="p",
        reference_answer="r",
    )
    a, b = EvalSample(**kwargs), EvalSample(**{**kwargs, "sample_id": "s2"})
    assert a.content_hash == b.content_hash
    assert len(a.content_hash) == 16
