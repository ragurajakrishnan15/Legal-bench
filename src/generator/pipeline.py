"""Synthetic evaluation data generation with quality filtering and provenance."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.config import GeneratorConfig
from src.generator.quality_filter import QualityFilter
from src.generator.templates import TaskTemplate, tasks_for
from src.io import write_jsonl
from src.llm import LLMClient, LLMError, get_client
from src.models import Difficulty, EvalSample

FEW_SHOT_PROMPT = """You are generating evaluation items for a legal-reasoning benchmark.

TASK: {task_name} — {description}
DOMAIN: {domain}
TARGET DIFFICULTY: {difficulty}

Here are example items:
{examples}

Write ONE new item for this task at the target difficulty. Use fictional parties and facts, but
any statutes or cases you cite must be real and cited accurately. The reference answer must be
correct, specific, and complete. Return JSON only:
{{"prompt": "...", "reference_answer": "..."}}"""


@dataclass
class GenerationStats:
    generated: int = 0
    accepted: int = 0
    rejected: int = 0
    errors: int = 0
    by_task: Counter = field(default_factory=Counter)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.generated if self.generated else 0.0


class SyntheticDataGenerator:
    """Generate :class:`EvalSample` objects for one or more tasks.

    ``strategy``:
      * ``"template"`` — programmatic rendering from task builders (offline, verifiable)
      * ``"llm"``      — few-shot generation from template seeds via the configured LLM
      * ``"auto"``     — ``llm`` for real providers, ``template`` for the mock provider
    """

    def __init__(self, config: GeneratorConfig | None = None, strategy: str = "auto",
                 seed: int = 13, client: LLMClient | None = None):
        self.config = config or GeneratorConfig()
        llm = self.config.llm
        self.client = client or get_client(f"{llm.provider}:{llm.model}", llm)
        if strategy == "auto":
            strategy = "template" if self.client.spec.provider == "mock" else "llm"
        if strategy not in {"template", "llm"}:
            raise ValueError("strategy must be 'template', 'llm', or 'auto'")
        self.strategy = strategy
        self.seed = seed
        self.filter = QualityFilter(threshold=self.config.quality_threshold,
                                    judge=self.client)
        self.stats = GenerationStats()

    # -- single sample ---------------------------------------------------
    def _render(self, template: TaskTemplate, difficulty: Difficulty, rng: random.Random
                ) -> tuple[str, str, dict]:
        if self.strategy == "template":
            return template.render(rng, difficulty)
        seeds = template.make_seeds(self.config.seed_examples_per_task, seed=self.seed)
        examples = "\n\n".join(
            f"Example {i + 1} ({s['difficulty']}):\n" + json.dumps(
                {"prompt": s["prompt"], "reference_answer": s["reference_answer"]}, indent=2)
            for i, s in enumerate(seeds))
        prompt = FEW_SHOT_PROMPT.format(task_name=template.task_name,
                                        description=template.description,
                                        domain=template.domain.value,
                                        difficulty=difficulty.value, examples=examples)
        last_err: Exception | None = None
        for _ in range(self.config.max_retries):
            try:
                out = self.client.complete_json(prompt, temperature=self.config.llm.temperature)
                return str(out["prompt"]), str(out["reference_answer"]), {}
            except (LLMError, KeyError) as e:
                last_err = e
        raise LLMError(f"generation failed after retries: {last_err}")

    def generate_one(self, template: TaskTemplate, difficulty: Difficulty, index: int
                     ) -> EvalSample:
        rng = random.Random(f"{self.seed}:{template.task_name}:{difficulty.value}:{index}")
        prompt, reference, meta = self._render(template, difficulty, rng)
        sample = EvalSample(
            sample_id=f"{template.task_name}_{difficulty.value[0]}{index:04d}",
            task_name=template.task_name,
            domain=template.domain,
            difficulty=difficulty,
            prompt=prompt,
            reference_answer=reference,
            metadata={"template_meta": meta},
            generation_config={
                "strategy": self.strategy,
                "model": self.client.model_id,
                "temperature": self.config.llm.temperature,
                "seed": self.seed,
                "seed_template": template.template_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            source_template=template.template_id,
        )
        return self.filter.apply(sample)

    # -- batch -----------------------------------------------------------
    def generate(self, domains: list[str] | None = None, tasks: list[str] | None = None,
                 difficulty: str | None = None, samples_per_task: int | None = None,
                 keep_rejected: bool = False) -> list[EvalSample]:
        n = samples_per_task or self.config.samples_per_task
        out: list[EvalSample] = []
        for template in tasks_for(domains, tasks):
            diffs = [Difficulty(difficulty)] if difficulty else list(template.difficulties)
            if difficulty and Difficulty(difficulty) not in template.difficulties:
                # Still allowed — builders support every level — but record that it's off-range.
                pass
            accepted_for_task = 0
            attempts = 0
            max_attempts = n * (self.config.max_retries + 1)
            while accepted_for_task < n and attempts < max_attempts:
                diff = diffs[attempts % len(diffs)]
                attempts += 1
                try:
                    s = self.generate_one(template, diff, attempts)
                except LLMError:
                    self.stats.errors += 1
                    continue
                self.stats.generated += 1
                if s.accepted:
                    self.stats.accepted += 1
                    accepted_for_task += 1
                    self.stats.by_task[template.task_name] += 1
                    out.append(s)
                else:
                    self.stats.rejected += 1
                    if keep_rejected:
                        out.append(s)
        return out

    @staticmethod
    def save(samples: list[EvalSample], output_dir: str | Path, name: str | None = None
             ) -> Path:
        output_dir = Path(output_dir)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = output_dir / f"{name or 'samples_' + ts}.jsonl"
        write_jsonl(path, samples)
        return path
