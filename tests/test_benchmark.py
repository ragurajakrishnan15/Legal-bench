import pytest

from src.benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    coverage_gaps,
    coverage_table,
    diff_manifests,
    fingerprint,
    load_run,
    manifest,
)
from src.calibration import simulate_annotations
from src.config import LLMConfig, PipelineConfig
from src.generator import build_preference_pairs


@pytest.fixture
def pipeline_config(tmp_path) -> PipelineConfig:
    cfg = PipelineConfig(data_dir=tmp_path / "data", output_dir=tmp_path / "data/results",
                         provenance_dir=tmp_path / "data/provenance")
    cfg.generator.llm = LLMConfig(provider="mock", model="strong")
    cfg.evaluator.grader_llm = LLMConfig(provider="mock", model="strong")
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def bench() -> BenchmarkConfig:
    b = BenchmarkConfig.load("lbf-v1")
    return b.model_copy(update={"samples_per_task": 4})


def test_benchmark_config_loads(bench):
    assert bench.benchmark_id == "lbf-v1"
    assert len(bench.tasks) == 12
    with pytest.raises(ValueError):
        bench.task_names(["not_a_task"])
    with pytest.raises(FileNotFoundError):
        BenchmarkConfig.load("does-not-exist")


def test_full_run_with_provenance(bench, pipeline_config):
    runner = BenchmarkRunner(bench, pipeline_config)
    out = runner.run("mock:strong")
    assert out.run.total_samples == 48
    assert 0.7 < out.run.overall_score <= 1.0
    assert set(out.run.domain_scores) == {
        "contract_analysis", "case_holding", "statutory_interpretation",
        "citation_verification", "due_diligence", "regulatory_compliance"}
    assert out.path and out.path.exists()
    run, results = load_run(out.path)
    assert run.run_id == out.run.run_id and len(results) == 48
    events = runner.provenance.events(run_id=out.run.run_id)
    assert [e["event"] for e in events] == ["run_started", "run_completed"]
    assert runner.provenance.events(event="samples_generated")

    # Frozen eval set: a second run reuses identical samples.
    again = runner.run("mock:weak", tasks=["clause_extraction"])
    assert again.run.total_samples == 4
    assert again.run.metadata["eval_fingerprint"] == fingerprint(
        [s for s in out.samples if s.task_name == "clause_extraction"])


def test_manifest_diff(samples):
    old = manifest(samples)
    changed = samples[0].model_copy(update={"prompt": samples[0].prompt + " (edited)"})
    new = manifest([changed, *samples[2:]])
    d = diff_manifests(old, new)
    assert d["changed"] == [samples[0].sample_id]
    assert d["removed"] == [samples[1].sample_id]
    assert fingerprint(samples) == fingerprint(list(reversed(samples)))


def test_coverage(samples):
    table = coverage_table(samples)
    assert table["total"].sum() == len(samples)
    assert coverage_gaps(samples, ["clause_extraction"], 100)


def test_preference_pairs(bench, pipeline_config):
    runner = BenchmarkRunner(bench, pipeline_config)
    strong = runner.run("mock:strong", save=False)
    weak = runner.run("mock:weak", save=False)
    pairs = build_preference_pairs(strong.results + weak.results, strong.samples,
                                   min_score_gap=0.2)
    assert pairs
    for p in pairs:
        assert p.chosen_score - p.rejected_score >= 0.2
        assert p.reward_signal
    dpo = pairs[0].to_format("dpo")
    assert set(dpo) == {"prompt", "chosen", "rejected", "metadata"}
    assert pairs[0].to_format("rlhf")["ranking"] == [0, 1]

    ann = simulate_annotations(weak.results + strong.results, seed=3)
    expert_pairs = build_preference_pairs(strong.results + weak.results, strong.samples,
                                          annotations=ann, min_score_gap=0.2)
    assert all(p.score_source == "expert" for p in expert_pairs)

    ref_pairs = build_preference_pairs(weak.results, weak.samples, min_score_gap=0.3,
                                       reference_as_chosen=True)
    assert ref_pairs and all(p.chosen_model == "reference" for p in ref_pairs)
