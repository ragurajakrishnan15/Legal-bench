"""Benchmark orchestration: samples → model responses → grades → aggregated run."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.benchmark.coverage import coverage_gaps
from src.benchmark.provenance import ProvenanceLogger, config_hash, fingerprint, manifest
from src.config import PipelineConfig
from src.evaluator.grader import Grader, get_grader
from src.evaluator.rubrics import get_rubric
from src.evaluator.scorer import aggregate
from src.generator.pipeline import SyntheticDataGenerator
from src.io import read_json, read_jsonl, read_yaml, write_json, write_jsonl
from src.llm import LLMClient, LLMError, get_client
from src.models import BenchmarkRun, Difficulty, EvalResult, EvalSample, LegalDomain, TaskConfig

LEGAL_SYSTEM = ("You are a careful legal analyst. Answer precisely, state the governing rule, "
                "apply it to the facts, and cite authorities accurately. Never invent citations.")


class BenchmarkConfig(BaseModel):
    benchmark_id: str
    version: str = "1.0"
    description: str = ""
    samples_per_task: int = 20
    seed: int = 2024
    quality_threshold: float = 0.6
    tasks: list[TaskConfig] = Field(default_factory=list)

    @classmethod
    def load(cls, benchmark: str, config_dir: str | Path = "configs") -> BenchmarkConfig:
        """Load by id (``lbf-v1`` → ``configs/benchmark_lbf_v1.yaml``) or by path."""
        p = Path(benchmark)
        if not p.exists():
            p = Path(config_dir) / f"benchmark_{benchmark.replace('-', '_')}.yaml"
        if not p.exists():
            raise FileNotFoundError(f"Benchmark config not found: {benchmark} ({p})")
        return cls.model_validate(read_yaml(p))

    def task_names(self, only: Sequence[str] | None = None) -> list[str]:
        names = [t.task_name for t in self.tasks]
        if only and "all" not in only:
            unknown = set(only) - set(names)
            if unknown:
                raise ValueError(f"Tasks not in benchmark {self.benchmark_id}: {sorted(unknown)}")
            names = [n for n in names if n in only]
        return names


@dataclass
class RunOutput:
    run: BenchmarkRun
    results: list[EvalResult]
    samples: list[EvalSample]
    path: Path | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def model_prompt(sample: EvalSample, client: LLMClient) -> str:
    """The prompt sent to the model under test.

    Mock models have no knowledge, so the runner hands them the reference answer, which they
    degrade according to their configured skill level. Real models never see it.
    """
    if client.spec.provider == "mock":
        return f"{sample.prompt}\n\nREFERENCE ANSWER: {sample.reference_answer}"
    return sample.prompt


class BenchmarkRunner:
    def __init__(self, benchmark: BenchmarkConfig, config: PipelineConfig | None = None,
                 grader: Grader | None = None, grader_model: str | None = None,
                 rubric_dims: Sequence[str] | None = None):
        self.benchmark = benchmark
        self.rubric_dims = list(rubric_dims) if rubric_dims else None
        self.config = config or PipelineConfig.load()
        if grader is None:
            g = self.config.evaluator.grader_llm
            grader = get_grader(grader_model or f"{g.provider}:{g.model}")
        self.grader = grader
        self.provenance = ProvenanceLogger(self.config.provenance_dir)

    # -- samples -----------------------------------------------------------
    @property
    def samples_path(self) -> Path:
        return self.config.samples_dir / f"{self.benchmark.benchmark_id}.jsonl"

    def prepare_samples(self, regenerate: bool = False) -> list[EvalSample]:
        """Load the frozen eval set, generating it deterministically on first use."""
        if self.samples_path.exists() and not regenerate:
            return read_jsonl(self.samples_path, EvalSample)
        gen_cfg = self.config.generator.model_copy(
            update={"quality_threshold": self.benchmark.quality_threshold})
        gen = SyntheticDataGenerator(gen_cfg, seed=self.benchmark.seed)
        samples: list[EvalSample] = []
        for t in self.benchmark.tasks:
            samples += gen.generate(tasks=[t.task_name], difficulty=t.difficulty.value,
                                    samples_per_task=self.benchmark.samples_per_task)
        write_jsonl(self.samples_path, samples)
        self.provenance.log("samples_generated", benchmark=self.benchmark.benchmark_id,
                            n=len(samples), fingerprint=fingerprint(samples),
                            path=str(self.samples_path), generator=gen.client.model_id,
                            strategy=gen.strategy, accepted=gen.stats.accepted,
                            rejected=gen.stats.rejected)
        return samples

    # -- evaluation -------------------------------------------------------
    def evaluate(self, model_id: str, samples: Sequence[EvalSample],
                 progress: Callable[[int, int], None] | None = None) -> list[EvalResult]:
        client = get_client(model_id)
        workers = 1 if client.spec.provider == "mock" else self.config.evaluator.max_concurrent

        def one(s: EvalSample) -> EvalResult:
            try:
                response = client.complete(model_prompt(s, client), system=LEGAL_SYSTEM)
            except LLMError as e:
                response = f"[ERROR: {e}]"
            return self.grader.grade(s, response, client.model_id, self._rubric(s))

        results: list[EvalResult] = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for i, r in enumerate(pool.map(one, samples), 1):
                results.append(r)
                if progress:
                    progress(i, len(samples))
        return results

    def _rubric(self, s: EvalSample):
        rubric = get_rubric(s.task_name, s.domain)
        if self.rubric_dims:
            dims = [d for d in rubric.dimensions if d.name in self.rubric_dims]
            if not dims:
                raise ValueError(f"None of {self.rubric_dims} are in rubric {rubric.rubric_id}")
            rubric = rubric.model_copy(update={"dimensions": dims})
        return rubric

    def run(self, model_id: str, tasks: Sequence[str] | None = None,
            progress: Callable[[int, int], None] | None = None,
            save: bool = True, metadata: dict[str, Any] | None = None) -> RunOutput:
        all_samples = self.prepare_samples()
        wanted = set(self.benchmark.task_names(tasks))
        samples = [s for s in all_samples if s.task_name in wanted and s.accepted]
        if not samples:
            raise ValueError("No samples selected for this run")
        spec = get_client(model_id).spec
        run_id = (f"run_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_"
                  f"{spec.model.replace('/', '-')}_{uuid.uuid4().hex[:4]}")
        self.provenance.log("run_started", run_id=run_id, model=spec.model_id,
                            benchmark=self.benchmark.benchmark_id,
                            grader=self.grader.name, n_samples=len(samples))
        results = self.evaluate(spec.model_id, samples, progress)
        by_id = {s.sample_id: s for s in samples}
        task_df = aggregate(results, "task_name")
        dom_df = aggregate(results, "domain")
        diff_df = aggregate(results, "difficulty", samples=by_id)
        task_cfgs = [t.model_copy(update={"sample_count": sum(
            s.task_name == t.task_name for s in samples)})
            for t in self.benchmark.tasks if t.task_name in wanted]
        run = BenchmarkRun(
            run_id=run_id,
            model_id=spec.model_id,
            tasks=task_cfgs,
            total_samples=len(results),
            overall_score=round(sum(r.overall_score for r in results) / len(results), 4),
            task_scores=dict(zip(task_df["task_name"], task_df["mean"])),
            domain_scores=dict(zip(dom_df["domain"], dom_df["mean"])),
            metadata={
                "benchmark_id": self.benchmark.benchmark_id,
                "benchmark_version": self.benchmark.version,
                "eval_fingerprint": fingerprint(samples),
                "grader": self.grader.name,
                "difficulty_scores": dict(zip(diff_df["difficulty"], diff_df["mean"])),
                "config_hash": config_hash(self.config.model_dump(mode="json")),
                "coverage_gaps": coverage_gaps(samples, sorted(wanted),
                                               self.benchmark.samples_per_task),
                **(metadata or {}),
            },
        )
        out = RunOutput(run=run, results=results, samples=samples)
        if save:
            out.path = self.save(out)
        self.provenance.log("run_completed", run_id=run_id, overall_score=run.overall_score,
                            results_path=str(out.path) if out.path else None,
                            manifest_size=len(manifest(samples)))
        return out

    def save(self, out: RunOutput) -> Path:
        path = Path(self.config.output_dir) / f"{out.run.run_id}.json"
        write_json(path, {"run": out.run, "results": out.results, **out.extras})
        return path


def load_run(path: str | Path) -> tuple[BenchmarkRun, list[EvalResult]]:
    data = read_json(path)
    return (BenchmarkRun.model_validate(data["run"]),
            [EvalResult.model_validate(r) for r in data["results"]])


def list_runs(results_dir: str | Path = "data/results") -> list[Path]:
    return sorted(Path(results_dir).glob("run_*.json"), key=lambda p: p.stat().st_mtime)


__all__ = ["BenchmarkConfig", "BenchmarkRunner", "Difficulty", "LegalDomain", "RunOutput",
           "list_runs", "load_run", "model_prompt"]
