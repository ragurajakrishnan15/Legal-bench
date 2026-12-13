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
    ngram_overlap_threshold: float = 0.1  # percent
    embedding_similarity_threshold: float = 0.95
    embedding_model: str = "all-MiniLM-L6-v2"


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
