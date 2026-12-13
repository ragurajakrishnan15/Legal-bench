import pytest

from src.config import ContaminationConfig
from src.contamination import ContaminationDetector, Embedder, NgramIndex, ngram_overlap
from src.contamination.detector import load_training_texts, record_text, sample_text
from src.io import write_jsonl

TRAIN = "the quick brown fox jumps over the lazy dog near the river bank today"


def test_ngram_overlap_basic():
    idx = NgramIndex(n=4).add_all([TRAIN])
    assert idx.overlap(TRAIN) == 1.0
    assert idx.overlap("completely unrelated words that share nothing at all here") == 0.0
    assert idx.overlap("too short") == 0.0
    assert ngram_overlap([TRAIN], ["the quick brown fox ran elsewhere"], n=4)[0] > 0


def test_record_text_handles_formats():
    assert record_text({"prompt": "a", "completion": "b"}) == "a\nb"
    assert record_text({"messages": [{"role": "user", "content": "hi"}]}) == "hi"


def test_tfidf_embedder_similarity():
    e = Embedder(backend="tfidf")
    a, b = e.encode_pair([TRAIN], [TRAIN, "tax returns and corporate bylaws"])
    sims = (b @ a.T).ravel()
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] < 0.2


def test_detector_flags_leaked_samples(samples, tmp_path):
    leaked = samples[:3]
    paraphrased = sample_text(samples[3]).replace("Identify", "Find")
    train = [sample_text(s) for s in leaked] + [paraphrased] + [
        "Unrelated training text about cooking pasta and baking bread at home."] * 5
    path = tmp_path / "train.jsonl"
    write_jsonl(path, [{"text": t} for t in train])
    texts = load_training_texts(path)
    det = ContaminationDetector(ContaminationConfig(ngram_size=8, embedding_backend="tfidf"))
    report, findings = det.scan(texts, samples)
    assert report.exact_matches == 3
    flagged = set(report.flagged_sample_ids)
    assert {s.sample_id for s in samples[:4]} <= flagged
    assert not report.is_clean
    assert any("Remove" in r for r in det.recommendations(report))
    clean_report, _ = det.scan(train[4:], samples)
    assert clean_report.exact_matches == 0 and clean_report.is_clean


def test_detector_without_embeddings(samples):
    det = ContaminationDetector(use_embeddings=False)
    other_task = next(s for s in samples if s.task_name != samples[0].task_name)
    report, findings = det.scan([sample_text(samples[0])], [samples[0], other_task])
    assert report.exact_matches == 1 and report.high_similarity_pairs == 0
    assert findings[0].flagged and not findings[1].flagged


def test_same_template_boilerplate_is_detected(samples):
    """Training on data from the same templates leaks structure; the scan should notice."""
    same = [s for s in samples if s.task_name == samples[0].task_name]
    det = ContaminationDetector(use_embeddings=False)
    _, findings = det.scan([sample_text(same[0])], same[1:])
    assert max(f.ngram_overlap for f in findings) > 0
