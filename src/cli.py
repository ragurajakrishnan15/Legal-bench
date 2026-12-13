"""``lbforge`` command-line interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.table import Table

from src import __version__
from src.config import PipelineConfig, load_dotenv

if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (ValueError, OSError):
        pass

app = typer.Typer(help="LegalBench Forge — legal LLM evaluation & synthetic data pipeline.",
                  no_args_is_help=True, add_completion=False)
console = Console()

STATE: dict[str, PipelineConfig] = {}


def cfg() -> PipelineConfig:
    if "config" not in STATE:
        STATE["config"] = PipelineConfig.load()
    return STATE["config"]


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _latest_run() -> Path:
    from src.benchmark import list_runs

    runs = list_runs(cfg().output_dir)
    if not runs:
        console.print("[red]No benchmark runs found. Run `lbforge evaluate` first.[/red]")
        raise typer.Exit(1)
    return runs[-1]


def _load_results(paths: list[str] | None):
    """Load EvalResults from run files (``.json``) or result JSONL files."""
    from src.io import read_records
    from src.models import EvalResult

    paths = paths or [str(_latest_run())]
    out = []
    for p in paths:
        out.extend(read_records(p, EvalResult))
    return out


def _score_table(title: str, rows: dict[str, float]) -> Table:
    t = Table(title=title)
    t.add_column("name")
    t.add_column("score", justify="right")
    for k, v in sorted(rows.items()):
        t.add_row(k, f"{v:.3f}")
    return t


@app.callback()
def main(
    config: Path = typer.Option(None, "--config", "-c", help="Pipeline YAML config."),
    env_file: Path = typer.Option(Path(".env"), help="Optional .env file with API keys."),
) -> None:
    load_dotenv(env_file)
    STATE["config"] = PipelineConfig.load(config)
    STATE["config"].ensure_dirs()


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"legalbench-forge {__version__}")


@app.command()
def tasks() -> None:
    """List available legal task templates."""
    from src.generator import TASK_TEMPLATES

    t = Table(title="Task templates")
    for col in ("task", "domain", "difficulties", "description"):
        t.add_column(col)
    for tpl in TASK_TEMPLATES.values():
        t.add_row(tpl.task_name, tpl.domain.value,
                  ",".join(d.value for d in tpl.difficulties), tpl.description)
    console.print(t)


@app.command()
def generate(
    domains: str = typer.Option("all", help="Comma-separated domains or 'all'."),
    domain: str = typer.Option(None, help="Single domain (alias for --domains)."),
    task: str = typer.Option(None, "--tasks", help="Comma-separated task names."),
    difficulty: str = typer.Option(None, help="easy | medium | hard (default: template range)."),
    samples: int = typer.Option(None, "--samples", "--samples-per-task",
                                help="Accepted samples per task."),
    quality_threshold: float = typer.Option(None, help="Reject samples scoring below this."),
    strategy: str = typer.Option("auto", help="auto | template | llm"),
    model: str = typer.Option(None, help="Generator model, e.g. anthropic:claude-opus-5-5"),
    seed: int = typer.Option(13),
    output: Path = typer.Option(None, help="Output directory (default data/samples/)."),
    name: str = typer.Option(None, help="Output file stem."),
) -> None:
    """Generate synthetic evaluation samples with quality filtering and provenance."""
    from src.benchmark import ProvenanceLogger, coverage_table, fingerprint
    from src.generator import SyntheticDataGenerator
    from src.llm import parse_model_id

    c = cfg()
    gen_cfg = c.generator.model_copy(deep=True)
    if quality_threshold is not None:
        gen_cfg.quality_threshold = quality_threshold
    if model:
        spec = parse_model_id(model)
        gen_cfg.llm.provider, gen_cfg.llm.model = spec.provider, spec.model
    gen = SyntheticDataGenerator(gen_cfg, strategy=strategy, seed=seed)
    with console.status(f"Generating with {gen.client.model_id} ({gen.strategy})..."):
        out = gen.generate(domains=[domain] if domain else _csv(domains), tasks=_csv(task),
                           difficulty=difficulty, samples_per_task=samples)
    path = gen.save(out, output or c.samples_dir, name)
    ProvenanceLogger(c.provenance_dir).log(
        "samples_generated", n=len(out), path=str(path), fingerprint=fingerprint(out),
        generator=gen.client.model_id, strategy=gen.strategy, accepted=gen.stats.accepted,
        rejected=gen.stats.rejected, errors=gen.stats.errors, seed=seed)
    console.print(f"[green]✓[/green] {len(out)} samples → {path}")
    console.print(f"  generated={gen.stats.generated} accepted={gen.stats.accepted} "
                  f"rejected={gen.stats.rejected} errors={gen.stats.errors} "
                  f"(acceptance {gen.stats.acceptance_rate:.0%})")
    console.print(coverage_table(out).to_string())


@app.command()
def evaluate(
    model: str = typer.Option(None, help="Model under test, e.g. mock:strong"),
    models: str = typer.Option(None, help="Comma-separated models (use with --compare)."),
    benchmark: str = typer.Option("lbf-v1", help="Benchmark id or YAML path."),
    task: str = typer.Option(None, "--tasks", help="Restrict to these tasks."),
    rubric_dims: str = typer.Option(None, help="Restrict grading to these dimensions."),
    grader: str = typer.Option(None, help="Grader model (default from config; mock = heuristic)."),
    samples: int = typer.Option(None, help="Override samples per task (first generation only)."),
    compare: bool = typer.Option(False, help="Paired comparison of the first two models."),
) -> None:
    """Evaluate one or more models against a benchmark."""
    from src.benchmark import BenchmarkConfig, BenchmarkRunner
    from src.evaluator import compare_models

    model_list = _csv(models) or ([model] if model else None)
    if not model_list:
        console.print("[red]Pass --model or --models[/red]")
        raise typer.Exit(2)
    bench = BenchmarkConfig.load(benchmark)
    if samples:
        bench = bench.model_copy(update={"samples_per_task": samples})
    runner = BenchmarkRunner(bench, cfg(), grader_model=grader, rubric_dims=_csv(rubric_dims))
    outputs = []
    for m in model_list:
        with Progress(TextColumn(f"[bold]{m}"), BarColumn(), MofNCompleteColumn(),
                      console=console, transient=True) as prog:
            tid = prog.add_task(m, total=None)
            out = runner.run(m, tasks=_csv(task),
                             progress=lambda i, n, tid=tid: prog.update(tid, completed=i,
                                                                         total=n))
        outputs.append(out)
        console.print(f"[green]✓[/green] {out.run.model_id}: overall "
                      f"[bold]{out.run.overall_score:.3f}[/bold] on {out.run.total_samples} "
                      f"samples → {out.path}")
        console.print(_score_table("Domain scores", out.run.domain_scores))
    if compare:
        if len(outputs) < 2:
            console.print("[yellow]--compare needs at least two models[/yellow]")
        else:
            console.print(compare_models(outputs[0].results, outputs[1].results).summary())


@app.command("simulate-annotations")
def simulate_annotations_cmd(
    results: str = typer.Option(None, help="Run file(s); default latest run."),
    output: Path = typer.Option(Path("data/expert_annotations_simulated.jsonl")),
    noise: float = typer.Option(0.08),
    fraction: float = typer.Option(1.0, help="Fraction of results to annotate."),
    seed: int = typer.Option(0),
) -> None:
    """Create SIMULATED expert annotations for demos (never a substitute for real experts)."""
    from src.calibration import simulate_annotations
    from src.io import write_jsonl

    ann = simulate_annotations(_load_results(_csv(results)), noise=noise, fraction=fraction,
                               seed=seed)
    write_jsonl(output, ann)
    console.print(f"[yellow]Simulated[/yellow] {len(ann)} annotations → {output}")


@app.command()
def calibrate(
    annotations: Path = typer.Option(..., help="Expert annotations JSONL."),
    results: str = typer.Option(None, help="Run file(s); default latest run."),
    domain: str = typer.Option("all"),
    output: Path = typer.Option(None, help="Write the report as JSON."),
) -> None:
    """Calibrate the automated grader against expert annotations."""
    from src.calibration import ReliabilityTracker
    from src.calibration import calibrate as do_calibrate
    from src.io import read_jsonl, write_json
    from src.models import ExpertAnnotation

    c = cfg()
    report = do_calibrate(_load_results(_csv(results)), read_jsonl(annotations, ExpertAnnotation),
                          c.calibration, domain=domain)
    console.print(report.render())
    tracker = ReliabilityTracker(Path(c.provenance_dir) / "grader_reliability.jsonl")
    tracker.record(report)
    for w in tracker.drift(report.domain, report.grader_model):
        console.print(f"[red]drift:[/red] {w}")
    out = output or Path(c.output_dir) / f"{report.report_id}.json"
    write_json(out, report)
    console.print(f"report → {out}")


@app.command()
def preferences(
    results: str = typer.Option(None, help="Run file(s), comma-separated; default latest."),
    annotations: Path = typer.Option(None, help="Expert annotations used as reward signal."),
    min_score_gap: float = typer.Option(0.3),
    fmt: str = typer.Option("dpo", "--format", help="dpo | rlhf | full"),
    reference_as_chosen: bool = typer.Option(False, help="Pair reference answers vs responses."),
    benchmark: str = typer.Option("lbf-v1"),
    output: Path = typer.Option(None),
) -> None:
    """Convert graded results into chosen/rejected preference pairs."""
    from src.benchmark import BenchmarkConfig, BenchmarkRunner
    from src.generator import build_preference_pairs
    from src.io import read_jsonl, write_jsonl
    from src.models import ExpertAnnotation

    res = _load_results(_csv(results))
    samples = BenchmarkRunner(BenchmarkConfig.load(benchmark), cfg()).prepare_samples()
    ann = read_jsonl(annotations, ExpertAnnotation) if annotations else None
    models = {r.model_id for r in res}
    ref = reference_as_chosen or len(models) == 1
    if ref and not reference_as_chosen:
        console.print("[dim]Single model in results: pairing against reference answers.[/dim]")
    pairs = build_preference_pairs(res, samples, ann, min_score_gap, reference_as_chosen=ref)
    out = output or Path(cfg().data_dir) / f"preferences_{fmt}.jsonl"
    write_jsonl(out, [p.to_format(fmt) for p in pairs])
    console.print(f"[green]✓[/green] {len(pairs)} preference pairs ({fmt}) → {out}")


@app.command()
def contaminate(
    train_data: Path = typer.Option(..., help="Training data JSONL/JSON/dir."),
    eval_data: Path = typer.Option(None, help="Eval samples file/dir (default data/samples)."),
    ngram_size: int = typer.Option(None),
    no_embeddings: bool = typer.Option(False, help="Skip embedding similarity."),
    output: Path = typer.Option(None),
) -> None:
    """Scan for overlap between training data and evaluation samples."""
    from src.contamination import ContaminationDetector, load_training_texts
    from src.io import read_records, write_json
    from src.models import EvalSample

    c = cfg()
    ccfg = c.contamination.model_copy()
    if ngram_size:
        ccfg.ngram_size = ngram_size
    samples = read_records(eval_data or c.samples_dir, EvalSample)
    det = ContaminationDetector(ccfg, use_embeddings=not no_embeddings)
    with console.status("Scanning..."):
        report, findings = det.scan(load_training_texts(train_data), samples)
    status = "[green]clean[/green]" if report.is_clean else "[red]CONTAMINATED[/red]"
    console.print(f"Contamination scan {report.scan_id}: {status}")
    console.print(f"  train={report.training_set_size} eval={report.eval_set_size}  "
                  f"exact={report.exact_matches}  {ccfg.ngram_size}-gram flagged="
                  f"{report.ngram_overlap_pct:.2f}%  "
                  f"high-similarity={report.high_similarity_pairs}")
    flagged = [f for f in findings if f.flagged][:15]
    if flagged:
        t = Table(title="Flagged samples (first 15)")
        for col in ("sample_id", "ngram", "similarity", "reasons"):
            t.add_column(col)
        for f in flagged:
            t.add_row(f.sample_id, f"{f.ngram_overlap:.2f}", f"{f.max_similarity:.3f}",
                      ", ".join(f.reasons))
        console.print(t)
    for r in det.recommendations(report):
        console.print(f"• {r}")
    out = output or Path(c.output_dir) / f"{report.scan_id}.json"
    write_json(out, {"report": report, "findings": [f.__dict__ for f in findings]})
    console.print(f"report → {out}")


@app.command()
def run(
    model: str = typer.Option(..., help="Model under test."),
    benchmark: str = typer.Option("lbf-v1"),
    task: str = typer.Option(None, "--tasks"),
    grader: str = typer.Option(None),
    contamination_check: bool = typer.Option(False, help="Scan eval set vs --train-data."),
    train_data: Path = typer.Option(None, help="Training data for the contamination check."),
    calibration_report: bool = typer.Option(False, help="Calibrate grader on this run."),
    annotations: Path = typer.Option(None, help="Expert annotations (else simulated)."),
    export: str = typer.Option("json", help="json | csv"),
) -> None:
    """Full benchmark run with optional contamination and calibration checks."""
    from src.benchmark import BenchmarkConfig, BenchmarkRunner
    from src.calibration import calibrate as do_calibrate
    from src.calibration import simulate_annotations
    from src.contamination import ContaminationDetector, load_training_texts
    from src.evaluator.scorer import aggregate, results_frame
    from src.io import read_jsonl
    from src.models import ExpertAnnotation

    c = cfg()
    runner = BenchmarkRunner(BenchmarkConfig.load(benchmark), c, grader_model=grader)
    out = runner.run(model, tasks=_csv(task), save=False)
    extras: dict = {}

    if contamination_check:
        if not train_data:
            console.print("[yellow]--contamination-check needs --train-data; skipped[/yellow]")
        else:
            det = ContaminationDetector(c.contamination)
            report, _ = det.scan(load_training_texts(train_data), out.samples)
            extras["contamination"] = report
            flag = "clean" if report.is_clean else f"{len(report.flagged_sample_ids)} flagged"
            console.print(f"Contamination: {flag} (exact={report.exact_matches}, "
                          f"ngram={report.ngram_overlap_pct:.2f}%)")
            if report.flagged_sample_ids:
                flagged = set(report.flagged_sample_ids)
                clean = [r for r in out.results if r.sample_id not in flagged]
                if clean:
                    score = sum(r.overall_score for r in clean) / len(clean)
                    out.run.metadata["overall_score_clean_subset"] = round(score, 4)
                    console.print(f"  overall on clean subset: {score:.3f}")

    if calibration_report:
        ann = (read_jsonl(annotations, ExpertAnnotation) if annotations
               else simulate_annotations(out.results))
        cal = do_calibrate(out.results, ann, c.calibration)
        extras["calibration"] = cal
        console.print(cal.render())

    out.extras = extras
    out.path = runner.save(out)
    console.print(f"[green]✓[/green] {out.run.model_id} overall "
                  f"[bold]{out.run.overall_score:.3f}[/bold] → {out.path}")
    console.print(aggregate(out.results, "task_name")[["task_name", "n", "mean", "ci_low",
                                                        "ci_high"]].to_string(index=False))
    if export == "csv":
        csv_path = out.path.with_suffix(".csv")
        results_frame(out.results, {s.sample_id: s for s in out.samples}).to_csv(csv_path,
                                                                                 index=False)
        console.print(f"csv → {csv_path}")


@app.command()
def dashboard(port: int = typer.Option(8501)) -> None:
    """Launch the Streamlit dashboard (reads data/results/)."""
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path),
                                      "--server.port", str(port)]))


if __name__ == "__main__":
    app()
