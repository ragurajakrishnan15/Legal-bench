import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from src.calibration import (
    ReliabilityTracker,
    calibrate,
    cohen_kappa,
    confusion_matrix,
    icc,
    krippendorff_alpha,
    simulate_annotations,
)
from src.calibration.agreement import interpret_kappa
from src.config import CalibrationConfig
from src.evaluator import get_grader
from src.llm import get_client

# Shrout & Fleiss (1979), Table 2: 6 targets x 4 judges.
SHROUT_FLEISS = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9],
                 [6, 2, 4, 7]]
n = np.nan
# Krippendorff (2011) canonical reliability data: 4 coders x 12 units.
KRIPP = [[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n],
         [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
         [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n],
         [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]]


def test_icc_matches_shrout_fleiss():
    assert icc(SHROUT_FLEISS, "ICC(2,1)") == pytest.approx(0.29, abs=0.005)
    assert icc(SHROUT_FLEISS, "ICC(3,1)") == pytest.approx(0.71, abs=0.005)


@pytest.mark.parametrize("level,expected", [("nominal", 0.743), ("ordinal", 0.815),
                                            ("interval", 0.849)])
def test_krippendorff_matches_reference(level, expected):
    assert krippendorff_alpha(KRIPP, level) == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_kappa_matches_sklearn(weights):
    rng = np.random.default_rng(3)
    a = rng.choice(["c", "p", "i"], 300).tolist()
    b = [x if rng.random() < 0.7 else rng.choice(["c", "p", "i"]) for x in a]
    labels = ["i", "p", "c"]
    assert cohen_kappa(a, b, labels, weights) == pytest.approx(
        cohen_kappa_score(a, b, labels=labels, weights=weights))


def test_kappa_perfect_and_interpretation():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert interpret_kappa(0.82) == "almost perfect"
    assert interpret_kappa(0.5) == "moderate"


def test_confusion_matrix_and_leniency():
    cm = confusion_matrix(["incorrect", "incorrect", "correct"], ["correct", "incorrect",
                                                                 "correct"])
    assert cm.n == 3
    assert cm.accuracy == pytest.approx(2 / 3)
    assert cm.leniency() > 0  # grader called an incorrect answer correct


@pytest.fixture
def graded(samples):
    grader, client = get_grader("mock:x"), get_client("mock:medium")
    return [grader.grade(s, client.complete(s.prompt + "\n\nREFERENCE ANSWER: " +
                                            s.reference_answer), "mock:medium")
            for s in samples]


def test_calibrate_end_to_end(graded, tmp_path):
    ann = simulate_annotations(graded, noise=0.05, seed=1)
    report = calibrate(graded, ann, CalibrationConfig(min_annotations=10))
    assert report.n_matched == len(graded)
    assert report.simulated_annotations
    assert 0.3 < report.kappa <= 1.0
    assert {d.dimension for d in report.dimensions} == {
        "correctness", "reasoning_quality", "citation_accuracy", "completeness"}
    # Simulated experts are biased against citations -> grader looks lenient there.
    assert report.mean_score_bias > 0
    text = report.render()
    assert "Cohen's κ" in text and "SIMULATED" in text

    tracker = ReliabilityTracker(tmp_path / "rel.jsonl")
    tracker.record(report)
    worse = calibrate(graded, simulate_annotations(graded, noise=0.4, seed=2),
                      CalibrationConfig(min_annotations=10))
    tracker.record(worse)
    assert len(tracker.history()) == 2
    assert tracker.drift(tolerance=0.05)


def test_calibrate_requires_matches(graded):
    with pytest.raises(ValueError):
        calibrate(graded[:2], [a.model_copy(update={"sample_id": "nope", "metadata": {}})
                               for a in simulate_annotations(graded[:2])])
