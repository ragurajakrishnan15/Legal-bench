"""Pipeline configuration."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    """Configuration for LLM API calls."""

    provider: str = Field(default="openai", description="'openai' or 'anthropic'")
    model: str = Field(default="gpt-4o-mini")
    temperature: float = 0.7
    max_tokens: int = 2048
    api_key: str = Field(default="")

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        env_var = "OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY"
        key = os.environ.get(env_var, "")
        if not key:
            raise ValueError(f"Set {env_var} or pass api_key in config")
        return key


class GeneratorConfig(BaseModel):
    """Configuration for synthetic data generation."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    samples_per_task: int = 200
    quality_threshold: float = 0.6
    max_retries: int = 3
    batch_size: int = 10
    seed_examples_per_task: int = 3


class EvaluatorConfig(BaseModel):
    """Configuration for the evaluation harness."""

    grader_llm: LLMConfig = Field(default_factory=LLMConfig)
    batch_size: int = 5
    max_concurrent: int = 3


class ContaminationConfig(BaseModel):
    """Configuration for contamination detection."""

    ngram_size: int = 8
    # A sample is flagged when this fraction of its n-grams also occur in training data.
    ngram_overlap_threshold: float = 0.1
    embedding_similarity_threshold: float = 0.95
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_backend: str = "auto"  # auto | sentence-transformers | tfidf
    # The eval set is "clean" when fewer than this percent of samples are flagged.
    max_contaminated_pct: float = 1.0


class CalibrationConfig(BaseModel):
    """Configuration for grader calibration."""

    min_annotations: int = 50
    kappa_warning_threshold: float = 0.6
    kappa_good_threshold: float = 0.75


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""

    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    evaluator: EvaluatorConfig = Field(default_factory=EvaluatorConfig)
    contamination: ContaminationConfig = Field(default_factory=ContaminationConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    data_dir: Path = Field(default=Path("data"))
    output_dir: Path = Field(default=Path("data/results"))
    provenance_dir: Path = Field(default=Path("data/provenance"))

    def ensure_dirs(self) -> None:
        for d in [self.data_dir, self.output_dir, self.provenance_dir,
                  self.data_dir / "samples"]:
            d.mkdir(parents=True, exist_ok=True)

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @classmethod
    def load(cls, path: str | Path | None = None) -> PipelineConfig:
        """Load from YAML; defaults to ``configs/pipeline.yaml`` when it exists."""
        import yaml

        path = Path(path) if path else Path("configs/pipeline.yaml")
        if not path.exists():
            return cls()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (no extra dependency). Existing env vars win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
