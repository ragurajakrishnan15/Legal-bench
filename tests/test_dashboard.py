from src.benchmark import BenchmarkConfig, BenchmarkRunner
from src.config import LLMConfig, PipelineConfig
from src.dashboard.app import color_map, dimension_scores, domain_scores, load_runs


def test_dashboard_data_loading(tmp_path):
    cfg = PipelineConfig(data_dir=tmp_path, output_dir=tmp_path / "results",
                         provenance_dir=tmp_path / "prov")
    cfg.generator.llm = LLMConfig(provider="mock", model="strong")
    cfg.evaluator.grader_llm = LLMConfig(provider="mock", model="strong")
    bench = BenchmarkConfig.load("lbf-v1").model_copy(update={"samples_per_task": 2})
    runner = BenchmarkRunner(bench, cfg)
    for m in ["mock:weak", "mock:strong"]:
        runner.run(m)
    runs, results = load_runs(tmp_path / "results")
    assert len(runs) == 2 and len(results) == 48
    assert set(domain_scores(results)["model_id"]) == {"mock:weak", "mock:strong"}
    assert "citation_accuracy" in set(dimension_scores(results)["dimension"])
    cm = color_map(["a", "b"])
    assert cm["a"] != cm["b"]
    assert color_map([str(i) for i in range(10)])["9"] == "#9c9c9c"
