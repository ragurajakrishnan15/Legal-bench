# LegalBench Forge

[![CI](https://github.com/ragurajakrishnan15/Legal-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ragurajakrishnan15/Legal-bench/actions/workflows/ci.yml)

End-to-end pipeline for evaluating and improving legal LLMs through synthetic data generation, multi-rubric evaluation, automated grader calibration, and contamination-aware benchmarking.

Built to close the loop between model failures, domain-expert feedback, and measurable training improvements — the core infrastructure behind iterative legal AI post-training.

## Why This Exists

Legal reasoning tasks have a measurement problem: correctness often can't be verified automatically, and naive metrics can mask real failures. A model that scores 85% on a benchmark might still hallucinate case citations 40% of the time in production.

LegalBench Forge addresses this by treating evaluation quality as a first-class engineering problem:

- **Synthetic data with provenance** — every sample traces back to its generation config, seed template, and quality filter score
- **Multi-rubric grading** — model outputs scored on correctness, reasoning quality, citation accuracy, and completeness separately (not one number)
- **Grader calibration** — automated LLM-as-judge scores are statistically calibrated against expert annotations (Cohen's kappa, ICC, confusion matrices) so you know when to trust them
- **Contamination detection** — n-gram overlap, embedding similarity, and exact-match scans between training and eval sets
- **Preference data generation** — expert judgments converted into chosen/rejected response pairs for RLHF and DPO training pipelines
- **Feedback loop** — customer-reported failures become new eval tasks, synthetic training data, and tracked improvements

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI / Dashboard                          │
├──────────┬──────────┬─────────────┬──────────────┬──────────────┤
│ Generator│ Evaluator│ Calibration │Contamination │  Benchmark   │
│          │          │             │  Detection   │   Runner     │
│ template │ rubric   │ kappa/ICC   │ ngram overlap│ task configs │
│ synth    │ llm-judge│ confusion   │ embedding    │ provenance   │
│ filter   │ scoring  │ reliability │ exact match  │ coverage     │
├──────────┴──────────┴─────────────┴──────────────┴──────────────┤
│                     Core Models (Pydantic)                       │
│  EvalSample · Rubric · EvalResult · ExpertAnnotation · RunMeta  │
├─────────────────────────────────────────────────────────────────┤
│                   Data Layer (JSONL + Provenance)                │
│        data/samples/  ·  data/results/  ·  data/provenance/     │
└─────────────────────────────────────────────────────────────────┘
```

## Legal Domains Covered

| Domain | Task Examples | Difficulty Range |
|--------|--------------|-----------------|
| Contract Analysis | Clause extraction, obligation detection, risk flagging | Easy → Hard |
| Case Holding | Holding identification, precedent matching, distinguishing | Medium → Hard |
| Statutory Interpretation | Statute application, rule synthesis, exception handling | Medium → Hard |
| Citation Verification | Citation accuracy, hallucination detection, Bluebook format | Hard |
| Due Diligence | Checklist completion, risk flag extraction, gap analysis | Easy → Medium |
| Regulatory Compliance | Compliance mapping, regulatory gap analysis, filing requirements | Medium → Hard |

## Setup

```bash
git clone https://github.com/ragurajakrishnan15/Legal-bench.git
cd Legal-bench
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # core + test tooling (runs fully offline)
pip install -e ".[llm]"            # + OpenAI / Anthropic SDKs for real models
pip install -e ".[embeddings]"     # + sentence-transformers for semantic contamination scans

cp .env.example .env               # add OPENAI_API_KEY / ANTHROPIC_API_KEY if using real models
```

### Offline quickstart (no API key needed)

Every command works out of the box with the deterministic `mock` provider and the heuristic
grader, so you can exercise the whole pipeline before spending tokens:

```bash
lbforge evaluate --models mock:weak,mock:strong --compare   # generates lbf-v1 on first use
lbforge simulate-annotations                                # SIMULATED experts (demo only)
lbforge calibrate --annotations data/expert_annotations_simulated.jsonl
lbforge preferences --format dpo
lbforge dashboard
```

### Model identifiers

Models are addressed as `provider:model`:

| Identifier | Meaning |
|------------|---------|
| `openai:gpt-4o-mini` | OpenAI Chat Completions |
| `anthropic:claude-opus-5-5` | Anthropic Messages API (server-side refusal fallback on; set `LBF_ANTHROPIC_FALLBACKS=0` to disable) |
| `mock:strong` / `mock:medium` / `mock:weak` / `mock:oracle` | Deterministic offline stand-ins of decreasing fidelity |

Bare names (`gpt-4o-mini`) resolve against `LLM_PROVIDER`. Generation and grading defaults live in
`configs/pipeline.yaml` (shipped set to `mock`; switch `provider`/`model` to use a real LLM —
`generate --model ...` and `evaluate --grader ...` override per command).

**Docker:**
```bash
docker build -t legalbench-forge .
docker run --rm -v "$PWD/data:/app/data" legalbench-forge evaluate --model mock:strong
docker run --rm -e ANTHROPIC_API_KEY -v "$PWD/data:/app/data" legalbench-forge \
  evaluate --model anthropic:claude-opus-5-5 --grader anthropic:claude-opus-5-5
```

## Usage

### Generate synthetic evaluation data

```bash
# List the 12 task templates
lbforge tasks

# Generate samples for all legal domains
lbforge generate --domains all --samples-per-task 200

# Generate for specific domain with custom difficulty
lbforge generate --domain contract_analysis --difficulty hard --samples 500

# Generate with quality filtering (reject samples below threshold)
lbforge generate --domains all --quality-threshold 0.7 --output data/samples/
```

With a real provider, `--strategy auto` uses few-shot LLM generation seeded from the templates;
with `mock` it renders the templates programmatically (statutes and case citations are real,
parties and facts are fictional). Each generated sample includes full provenance:
```json
{
  "sample_id": "contract_clause_ext_0042",
  "task_name": "clause_extraction",
  "domain": "contract_analysis",
  "difficulty": "medium",
  "prompt": "Extract all indemnification clauses from the following agreement...",
  "reference_answer": "Clause 7.2 provides mutual indemnification for...",
  "generation_config": {
    "model": "gpt-4o",
    "temperature": 0.7,
    "seed_template": "contract_clause_v2",
    "timestamp": "2024-12-13T19:30:00Z"
  },
  "content_hash": "a3f8c2e1b4d7...",
  "quality_score": 0.84,
  "accepted": true
}
```

### Run evaluations

```bash
# Evaluate a model against the full benchmark
lbforge evaluate --model openai:legal-ft-v0.4 --benchmark lbf-v1

# Evaluate with specific rubric dimensions
lbforge evaluate --model openai:legal-ft-v0.4 --tasks citation_accuracy,hallucination_detection \
  --rubric-dims correctness,citation_accuracy,reasoning_quality

# Compare base vs post-trained model
lbforge evaluate --models openai:base-llm,openai:legal-ft-v0.4 --benchmark lbf-v1 --compare
```

### Calibrate automated graders

Expert annotations are JSONL rows matching `ExpertAnnotation` in `src/models.py`
(`sample_id`, `annotator_id`, `dimension_scores`, `overall_label`, `overall_score`, and optionally
`metadata.model_id` to pin the annotation to one model's response).

```bash
# Run calibration against expert annotations
lbforge calibrate --annotations data/expert_annotations.jsonl --domain contract_analysis

# Output: Cohen's kappa, ICC, confusion matrix, per-dimension reliability

# No annotators yet? Simulate some to try the workflow (clearly flagged as simulated):
lbforge simulate-annotations --results data/results/<run>.json
```

Kappa, ICC(2,1)/ICC(3,1), and Krippendorff's α are implemented directly and tested against
published reference values (Shrout & Fleiss 1979; Krippendorff 2011). Each calibration is
appended to `data/provenance/grader_reliability.jsonl`, and a drop in κ between reports is
flagged as drift.

Example calibration output (illustrative):
```
Grader Calibration Report — contract_analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Overall Cohen's κ:  0.82 (substantial agreement)
ICC (two-way mixed):  0.87

Per-dimension:
  correctness       κ=0.85  ██████████████████░░  good
  reasoning_quality  κ=0.78  ████████████████░░░░  good
  citation_accuracy  κ=0.71  ██████████████░░░░░░  moderate
  completeness      κ=0.80  ████████████████░░░░  good

Confusion Matrix (Expert × Grader):
              Correct  Partial  Incorrect
  Correct       142       18         5
  Partial        12      128         8
  Incorrect       3       11        73

⚠ citation_accuracy below 0.75 threshold — review grading prompts
```

### Generate preference pairs for training

```bash
# Convert graded eval results into chosen/rejected pairs for DPO/RLHF
lbforge preferences --results data/results/run_847.json --min-score-gap 0.3

# Generate preference pairs with expert annotations as the reward signal
lbforge preferences --results data/results/run_847.json \
  --annotations data/expert_annotations.jsonl --format dpo
```

Each preference pair includes the rubric-grounded reasoning for why one response was preferred:
```json
{
  "sample_id": "contract_clause_ext_0042",
  "prompt": "Extract all indemnification clauses from...",
  "chosen": "Clause 7.2 provides mutual indemnification...",
  "rejected": "The contract contains indemnification provisions...",
  "chosen_score": 0.91,
  "rejected_score": 0.44,
  "reward_signal": "correctness: chosen identifies specific clause numbers and parties; rejected gives vague summary without clause references",
  "domain": "contract_analysis"
}
```

### Detect contamination

```bash
# Scan for training/eval overlap
lbforge contaminate --train-data data/training_set.jsonl \
  --eval-data data/samples/ --ngram-size 8

# Output: overlap percentages, flagged pairs, recommendations
```

Training data may be plain `{"text": ...}`, `prompt`/`completion`, or chat `messages` records.
Embedding similarity uses sentence-transformers when installed and TF-IDF otherwise.

### Run the full benchmark

```bash
# Full benchmark run with all checks
lbforge run --model openai:legal-ft-v0.4 --benchmark lbf-v1 \
  --contamination-check --calibration-report

# Contamination + calibration in one run, plus a CSV export
lbforge run --model mock:strong --contamination-check --train-data data/training_set.jsonl \
  --calibration-report --export csv
```

### Launch the dashboard

```bash
# Start Streamlit dashboard (reads from data/results/)
lbforge dashboard

# Or directly:
streamlit run src/dashboard/app.py
```

## Project Structure

```
├── src/
│   ├── models.py              # Pydantic data models (EvalSample, Rubric, EvalResult, ...)
│   ├── config.py              # Pipeline configuration + YAML / .env loading
│   ├── llm.py                 # OpenAI / Anthropic / Mock clients (provider:model ids)
│   ├── io.py                  # JSONL / JSON / YAML helpers
│   ├── text.py                # Legal-aware sentence splitting, tokens, citation extraction
│   ├── cli.py                 # Typer CLI entry point (lbforge)
│   ├── generator/
│   │   ├── templates.py       # 12 legal task templates with builders and seeds
│   │   ├── pipeline.py        # Synthetic data generation + quality filtering
│   │   ├── quality_filter.py  # Heuristic + LLM quality scoring, near-dup rejection
│   │   └── preferences.py     # Chosen/rejected pair generation for DPO/RLHF
│   ├── evaluator/
│   │   ├── rubrics.py         # 4-dimension rubrics, domain weights, YAML overrides
│   │   ├── grader.py          # LLM-as-judge + heuristic grader
│   │   └── scorer.py          # Aggregation, bootstrap CIs, paired model comparison
│   ├── calibration/
│   │   ├── agreement.py       # Cohen's kappa, ICC, Krippendorff's alpha
│   │   ├── confusion.py       # Confusion matrix generation and analysis
│   │   └── reliability.py     # Calibration reports, simulated annotations, drift tracking
│   ├── contamination/
│   │   ├── ngram.py           # N-gram overlap detection
│   │   ├── embedding.py       # Embedding similarity (sentence-transformers or TF-IDF)
│   │   └── detector.py        # Unified contamination detection pipeline
│   ├── benchmark/
│   │   ├── runner.py          # Benchmark orchestration
│   │   ├── provenance.py      # Provenance log, eval-set manifests and fingerprints
│   │   └── coverage.py        # Domain and difficulty coverage analysis
│   └── dashboard/
│       └── app.py             # Streamlit dashboard
├── configs/
│   ├── pipeline.yaml          # Default pipeline config
│   ├── benchmark_lbf_v1.yaml  # LBF benchmark task definitions
│   └── rubrics/               # Per-task rubric overrides (see _example.yaml)
├── data/                      # samples/, results/, provenance/ (generated, git-ignored)
├── tests/                     # pytest suite (offline; runs in CI on 3.10–3.12)
├── Dockerfile
├── pyproject.toml
├── PLAN.md                    # Build plan and phase log
└── README.md
```

## Key Design Decisions

**Why LLM-as-judge over heuristic graders?**
Legal reasoning quality can't be captured by keyword matching or ROUGE scores. A response might contain the right conclusion but via flawed reasoning, or cite a real case for the wrong proposition. LLM-as-judge with structured rubrics captures these distinctions, and calibration against expert annotations tells us exactly where the automated grader falls short.

**Why multi-dimensional rubrics?**
A single correctness score hides important failure modes. A model that gets the law right but hallucinates citations is a different problem than one that cites correctly but reasons poorly. Separating dimensions means training teams can target specific weaknesses.

**Why contamination detection matters here?**
Legal benchmarks are especially vulnerable to contamination because legal texts are heavily recycled — the same contract clauses and case holdings appear across many sources. Without active contamination checks, a score improvement might reflect memorization rather than reasoning ability.

**Why provenance tracking?**
When a benchmark score drops after retraining, the first question is "did the eval data change?" Full provenance (every sample traced to its generation config, every grading decision logged) makes this answerable in seconds instead of days.

## Example: Closing the Feedback Loop

This is the workflow the pipeline is built around (the numbers are an illustrative scenario, not
measured results):

1. **Customer reports** citation hallucinations in contract review → 47 tickets
2. **New eval task** created: `citation_hallucination_detection` with 240 expert-curated samples
3. **Baseline measured**: model v0.3 scores 34% on the new eval
4. **Synthetic training data** generated: 1,200 citation-grounded contract samples + 800 chosen/rejected preference pairs
5. **Post-training** (SFT + DPO): model v0.4 scores 71% on the same eval (+37 pts)
6. **Validation**: citation hallucination tickets drop 68% in production

The pipeline automates steps 2-5, while steps 1 and 6 connect to product telemetry.

## Tech Stack

- **Python 3.10+** with type hints throughout
- **Pydantic v2** for data validation and serialization
- **OpenAI / Anthropic SDKs** for LLM calls (optional `[llm]` extra; a mock provider runs offline)
- **SciPy + scikit-learn** for statistical calibration (kappa, ICC, confusion matrices)
- **sentence-transformers** for embedding-based contamination detection (optional; TF-IDF fallback)
- **Streamlit + Plotly** for the interactive dashboard
- **Typer + Rich** for the CLI
- **Docker** for reproducible runs
- **JSONL** for data storage with append-friendly provenance logs

## License

MIT
