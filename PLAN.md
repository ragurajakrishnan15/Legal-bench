# LegalBench Forge — Build Plan

Status of the starting scaffold (v0.4.2 skeleton):

| Item | State |
|------|-------|
| `README.md` | Full spec of the system |
| `src/models.py`, `src/config.py` | Implemented (Pydantic models + config) |
| `src/generator/__init__.py` | Imports modules that do not exist → package import fails |
| All other modules (`cli`, generator, evaluator, calibration, contamination, benchmark, dashboard) | Missing |
| `configs/`, `tests/` | Empty |
| `pyproject.toml` | Invalid build backend (`setuptools.backends._legacy:_Backend`); heavy deps mandatory |

## Guiding decisions

1. **Offline-first.** Every command must run end-to-end with no API key, using a deterministic
   `mock` LLM provider and heuristic grader. Real providers (OpenAI, Anthropic) are optional
   extras, imported lazily. This keeps tests hermetic and the demo reproducible.
2. **Model identifiers** use `provider:model` (e.g. `openai:gpt-4o-mini`,
   `anthropic:claude-sonnet-5-5`, `mock:strong`, `mock:weak`). Bare names fall back to
   `LLM_PROVIDER`.
3. **Heavy deps optional.** `sentence-transformers` (torch) is an extra; embedding
   contamination falls back to TF-IDF cosine similarity from scikit-learn.
4. **Statistics implemented directly** (numpy/scipy): Cohen's κ (unweighted + quadratic
   weighted), ICC(2,1)/ICC(3,1), Krippendorff's α (nominal/ordinal/interval). Tested against
   known textbook values.
5. **Data layer** is JSONL with an append-only provenance log; every sample, grade, and run
   carries a content hash and config snapshot.
6. Keep the existing `src` package name so README commands (`lbforge`, `src.cli:app`) stay valid.

## Phases (one commit / push per phase)

| # | Phase | Deliverables | Status |
|---|-------|--------------|--------|
| 0 | Baseline | git init, fix `pyproject.toml`, this plan, CI workflow (ruff + pytest) | ✅ |
| 1 | Core infra | `src/llm.py` (OpenAI / Anthropic / Mock clients, JSON extraction), `src/io.py` (JSONL read/write), `configs/pipeline.yaml` | ✅ |
| 2 | Generator | `templates.py` (12 tasks × 6 domains, seed examples, slot fillers), `quality_filter.py` (heuristic + LLM scoring), `pipeline.py` (generation, dedup, provenance) | ✅ |
| 3 | Evaluator | `rubrics.py` (4-dimension rubrics, domain weights, YAML loading), `grader.py` (LLM judge + heuristic grader), `scorer.py` (aggregation, bootstrap CIs, model comparison) | ✅ |
| 4 | Calibration | `agreement.py` (κ, weighted κ, ICC, α), `confusion.py`, `reliability.py` (report + history tracking) | ✅ |
| 5 | Contamination | `ngram.py`, `embedding.py` (ST or TF-IDF fallback), `detector.py` (exact + n-gram + embedding → `ContaminationReport`) | ✅ |
| 6 | Benchmark + preferences | `runner.py`, `provenance.py`, `coverage.py`, `configs/benchmark_lbf_v1.yaml`, `generator/preferences.py` (DPO / RLHF pairs) | ✅ |
| 7 | CLI | `src/cli.py` Typer app: `generate`, `evaluate`, `calibrate`, `preferences`, `contaminate`, `run`, `simulate-annotations`, `dashboard` | ✅ |
| 8 | Dashboard | `src/dashboard/app.py` Streamlit + Plotly (scores, domains, calibration, contamination) | ✅ |
| 9 | Tests + docs | `tests/test_*.py` for every subsystem, README updates, Docker check, tag `v0.5.0` | ✅ |

## Build log

All phases complete in v0.5.0 (one commit per phase on `main`). Notable findings while building:

- The original scaffold could not be installed (invalid build backend) or imported
  (`src/generator/__init__.py` referenced missing modules); both fixed in phases 0 and 2.
- Same-template samples share boilerplate (~20% 8-gram overlap), so training on data from the
  same templates is correctly flagged by the contamination scan — regenerate with new templates
  rather than new seeds when building training data.
- With heavily imbalanced labels (most items "correct"), Cohen's κ stays low even at high raw
  agreement (the kappa paradox). Read κ together with the confusion matrix and ICC.
- The heuristic grader is shallow by design; it exists for offline runs and as a judge
  fallback. Calibrate any grader against real expert annotations before trusting it.

## Definition of done

- ✅ `pip install -e ".[dev]"` works; `lbforge --help` lists all commands.
- ✅ `lbforge run --model mock:strong --benchmark lbf-v1 --contamination-check --calibration-report`
  completes offline and writes results + provenance.
- ✅ `pytest` passes and `ruff check` is clean; CI green on GitHub.
- ✅ Dashboard renders from `data/results/`.

## Out of scope / needs user input

- Real expert annotations (a `simulate-annotations` command produces clearly-labelled
  simulated annotations for demos only).
- Paid API runs — require the user's own keys in `.env`.
