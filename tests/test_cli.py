import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.cli import STATE, app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    STATE.clear()
    yield tmp_path
    STATE.clear()


def invoke(*args):
    result = runner.invoke(app, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_tasks_and_version():
    assert "clause_extraction" in invoke("tasks")
    assert "legalbench-forge" in invoke("version")


def test_generate_writes_samples(workdir):
    invoke("generate", "--domain", "due_diligence", "--samples", "3", "--name", "dd")
    lines = (workdir / "data/samples/dd.jsonl").read_text().splitlines()
    assert len(lines) == 6
    assert (workdir / "data/provenance/events.jsonl").exists()


def test_end_to_end_pipeline(workdir):
    invoke("evaluate", "--models", "mock:weak,mock:strong", "--samples", "3", "--compare",
           "--tasks", "clause_extraction,citation_accuracy")
    runs = sorted((workdir / "data/results").glob("run_*.json"))
    assert len(runs) == 2
    invoke("simulate-annotations", "--results", str(runs[0]))
    out = invoke("calibrate", "--annotations", "data/expert_annotations_simulated.jsonl",
                 "--results", str(runs[0]))
    assert "Cohen" in out
    invoke("preferences", "--results", f"{runs[0]},{runs[1]}", "--min-score-gap", "0.1")
    pairs = (workdir / "data/preferences_dpo.jsonl").read_text().splitlines()
    assert pairs and "chosen" in json.loads(pairs[0])

    sample = json.loads((workdir / "data/samples/lbf-v1.jsonl").read_text().splitlines()[0])
    (workdir / "train.jsonl").write_text(json.dumps({"text": sample["prompt"]}) + "\n")
    out = invoke("contaminate", "--train-data", "train.jsonl", "--no-embeddings")
    assert "CONTAMINATED" in out

    out = invoke("run", "--model", "mock:medium", "--tasks", "clause_extraction",
                 "--calibration-report", "--contamination-check", "--train-data",
                 "train.jsonl", "--export", "csv")
    assert "overall" in out
    assert list((workdir / "data/results").glob("*.csv"))


def test_evaluate_requires_model():
    result = runner.invoke(app, ["evaluate"])
    assert result.exit_code == 2
