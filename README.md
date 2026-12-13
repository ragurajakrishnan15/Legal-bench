# LegalBench Forge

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
git clone https://github.com/yourusername/legalbench-forge.git
cd legalbench-forge
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Configure your LLM provider
cp .env.example .env
# Edit .env with your API key (OpenAI or Anthropic)
```

**Docker:**
```bash
docker build -t legalbench-forge .
docker run -e OPENAI_API_KEY=$OPENAI_API_KEY legalbench-forge run --tasks all
```

## Usage

### Generate synthetic evaluation data

```bash
# Generate samples for all legal domains
lbforge generate --domains all --samples-per-task 200

# Generate for specific domain with custom difficulty
lbforge generate --domain contract_analysis --difficulty hard --samples 500

# Generate with quality filtering (reject samples below threshold)
lbforge generate --domains all --quality-threshold 0.7 --output data/samples/
```

Each generated sample includes full provenance:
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
lbforge evaluate --model legal-ft-v0.4 --benchmark lbf-v1

# Evaluate with specific rubric dimensions
lbforge evaluate --model legal-ft-v0.4 --tasks citation_verification \
  --rubric-dims correctness,citation_accuracy,reasoning

# Compare base vs post-trained model
lbforge evaluate --models base-llm,legal-ft-v0.4 --benchmark lbf-v1 --compare
```

### Calibrate automated graders

```bash
# Run calibration against expert annotations
lbforge calibrate --annotations data/expert_annotations.jsonl --domain contract_analysis

# Output: Cohen's kappa, ICC, confusion matrix, per-dimension reliability
```

Example calibration output:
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

### Run the full benchmark

```bash
# Full benchmark run with all checks
lbforge run --model legal-ft-v0.4 --benchmark lbf-v1 \
  --contamination-check --calibration-report

# Export results for the dashboard
lbforge run --model legal-ft-v0.4 --benchmark lbf-v1 --export json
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
legalbench-forge/
├── src/
│   ├── models.py              # Pydantic data models (EvalSample, Rubric, etc.)
│   ├── config.py              # Pipeline configuration
│   ├── cli.py                 # Typer CLI entry point
│   ├── generator/
│   │   ├── templates.py       # Legal task templates with seed examples
│   │   ├── pipeline.py        # Synthetic data generation + quality filtering
│   │   ├── quality_filter.py  # LLM-based quality scoring and filtering
│   │   └── preferences.py     # Chosen/rejected pair generation for DPO/RLHF
│   ├── evaluator/
│   │   ├── rubrics.py         # Multi-dimensional grading rubrics
│   │   ├── grader.py          # LLM-as-judge automated grading
│   │   └── scorer.py          # Score aggregation and normalization
│   ├── calibration/
│   │   ├── agreement.py       # Cohen's kappa, ICC, Krippendorff's alpha
│   │   ├── confusion.py       # Confusion matrix generation and analysis
│   │   └── reliability.py     # Grader reliability tracking over time
│   ├── contamination/
│   │   ├── ngram.py           # N-gram overlap detection
│   │   ├── embedding.py       # Embedding similarity scanning
│   │   └── detector.py        # Unified contamination detection pipeline
│   ├── benchmark/
│   │   ├── runner.py          # Benchmark orchestration
│   │   ├── provenance.py      # Data provenance tracking
│   │   └── coverage.py        # Domain and difficulty coverage analysis
│   └── dashboard/
│       └── app.py             # Streamlit dashboard
├── configs/
│   ├── pipeline.yaml          # Default pipeline config
│   ├── benchmark_lbf_v1.yaml  # LBF benchmark task definitions
│   └── rubrics/               # Task-specific grading rubrics
├── data/
│   ├── samples/               # Generated eval samples (JSONL)
│   ├── results/               # Benchmark run results
│   └── provenance/            # Generation and grading provenance logs
├── tests/
│   ├── test_generator.py
│   ├── test_evaluator.py
│   ├── test_calibration.py
│   ├── test_contamination.py
│   └── test_benchmark.py
├── Dockerfile
├── pyproject.toml
├── .env.example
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

This is the workflow the pipeline is built around:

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
- **OpenAI / Anthropic SDKs** for LLM calls (generation and grading)
- **SciPy + scikit-learn** for statistical calibration (kappa, ICC, confusion matrices)
- **sentence-transformers** for embedding-based contamination detection
- **Streamlit + Plotly** for the interactive dashboard
- **Typer + Rich** for the CLI
- **Docker** for reproducible runs
- **JSONL** for data storage with append-friendly provenance logs

## License

MIT
