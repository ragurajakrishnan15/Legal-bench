"""Provider-agnostic LLM clients.

Model identifiers use ``provider:model`` form:

* ``openai:gpt-4o-mini``          — OpenAI Chat Completions (``pip install .[llm]``)
* ``anthropic:claude-opus-5-5``   — Anthropic Messages API (``pip install .[llm]``)
* ``mock:strong`` / ``mock:weak`` — deterministic offline stand-ins used for tests and demos

A bare name (``gpt-4o-mini``) is resolved against ``LLM_PROVIDER``.
SDKs are imported lazily so the package works without them installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.config import LLMConfig

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-opus-5-5",
    "mock": "strong",
}


class LLMError(RuntimeError):
    """Raised when an LLM call fails or returns unusable output."""


@dataclass
class ModelSpec:
    provider: str
    model: str

    @property
    def model_id(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_model_id(model_id: str, default_provider: str | None = None) -> ModelSpec:
    """Split ``provider:model``; fall back to ``LLM_PROVIDER`` for bare names."""
    if ":" in model_id:
        provider, model = model_id.split(":", 1)
    else:
        provider = default_provider or os.environ.get("LLM_PROVIDER", "openai")
        model = model_id
    provider = provider.lower().strip()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown provider '{provider}'. Use one of {sorted(DEFAULT_MODELS)}")
    return ModelSpec(provider=provider, model=model or DEFAULT_MODELS[provider])


class LLMClient(ABC):
    """Minimal text-in / text-out interface used by every pipeline stage."""

    def __init__(self, spec: ModelSpec, config: LLMConfig | None = None):
        self.spec = spec
        self.config = config or LLMConfig(provider=spec.provider, model=spec.model)

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @abstractmethod
    def complete(self, prompt: str, system: str = "", **kwargs: Any) -> str:
        """Return the model's text response."""

    def complete_json(self, prompt: str, system: str = "", **kwargs: Any) -> dict[str, Any]:
        """Return a JSON object parsed from the model's response."""
        text = self.complete(prompt, system=system, **kwargs)
        return extract_json(text)


class OpenAIClient(LLMClient):
    def __init__(self, spec: ModelSpec, config: LLMConfig | None = None):
        super().__init__(spec, config)
        try:
            import openai
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise LLMError("openai not installed: pip install 'legalbench-forge[llm]'") from e
        cfg = self.config.model_copy(update={"provider": "openai"})
        self._client = openai.OpenAI(api_key=cfg.resolve_api_key())

    def complete(self, prompt: str, system: str = "", **kwargs: Any) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=self.spec.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.config.temperature),
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
        )
        return resp.choices[0].message.content or ""


class AnthropicClient(LLMClient):
    """Anthropic Messages API client.

    Sampling parameters (temperature) are not sent: current Claude models reject them.
    Server-side refusal fallback is enabled by default; set
    ``LBF_ANTHROPIC_FALLBACKS=0`` to disable it.
    """

    def __init__(self, spec: ModelSpec, config: LLMConfig | None = None):
        super().__init__(spec, config)
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise LLMError("anthropic not installed: pip install 'legalbench-forge[llm]'") from e
        api_key = self.config.api_key or os.environ.get("ANTHROPIC_API_KEY") or None
        # With no key the SDK still resolves ANTHROPIC_AUTH_TOKEN / `ant auth login` profiles.
        self._client = anthropic.Anthropic(api_key=api_key)
        self._fallbacks = os.environ.get("LBF_ANTHROPIC_FALLBACKS", "1") != "0"

    def complete(self, prompt: str, system: str = "", **kwargs: Any) -> str:
        params: dict[str, Any] = {
            "model": self.spec.model,
            "max_tokens": kwargs.get("max_tokens", max(self.config.max_tokens, 4096)),
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            params["system"] = system
        if self._fallbacks:
            resp = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
            )
        else:
            resp = self._client.messages.create(**params)
        if resp.stop_reason == "refusal":
            raise LLMError(f"Model declined the request ({self.model_id})")
        return "".join(b.text for b in resp.content if b.type == "text")


class MockClient(LLMClient):
    """Deterministic offline client.

    The mock understands the structured prompts produced by this package:

    * Prompts containing ``REFERENCE ANSWER:`` (benchmark questions with an answer key
      injected by the runner for mock models) are answered by degrading the reference
      according to the model's *skill*: ``strong`` ≈ 0.9, ``medium`` ≈ 0.6, ``weak`` ≈ 0.3.
    * Judge prompts asking for JSON grades return heuristic-derived scores.
    * Anything else returns a short deterministic echo.
    """

    SKILL = {"strong": 0.9, "medium": 0.6, "weak": 0.3, "oracle": 1.0}

    @property
    def skill(self) -> float:
        name = self.spec.model.lower()
        if name in self.SKILL:
            return self.SKILL[name]
        try:
            return max(0.0, min(1.0, float(name)))
        except ValueError:
            return 0.6

    def _rng(self, text: str) -> random.Random:
        seed = int(hashlib.sha256(f"{self.spec.model}|{text}".encode()).hexdigest()[:12], 16)
        return random.Random(seed)

    def complete(self, prompt: str, system: str = "", **kwargs: Any) -> str:
        if "REFERENCE ANSWER:" in prompt:
            reference = prompt.split("REFERENCE ANSWER:", 1)[1].strip()
            return degrade_answer(reference, self.skill, self._rng(prompt))
        if '"dimension_scores"' in prompt or "Return JSON" in prompt:
            # Judge-style request; the heuristic grader does the real work offline.
            return json.dumps({"mock": True})
        return f"[mock:{self.spec.model}] {prompt[:200]}"


def degrade_answer(reference: str, skill: float, rng: random.Random) -> str:
    """Produce a deterministic answer whose fidelity to ``reference`` tracks ``skill``.

    Sentences are kept with probability ≈ skill; citations are corrupted with probability
    ≈ (1 - skill); low-skill answers add a vague filler sentence.
    """
    from src.text import split_sentences

    sentences = split_sentences(reference)
    if not sentences:
        return "I am not certain."
    kept = [s for s in sentences if rng.random() < skill] or [sentences[0]]
    out = []
    for s in kept:
        if rng.random() > skill:
            s = re.sub(
                r"\b(\d+)\s+(U\.S\.|F\.\dd|F\. Supp\.)",
                lambda m: f"{int(m.group(1)) + 7} {m.group(2)}",
                s,
            )
            s = re.sub(r"§\s*(\d+)", lambda m: f"§ {int(m.group(1)) + 3}", s)
        out.append(s)
    if skill < 0.5:
        out.append("Generally, the parties should consult the relevant provisions.")
    return " ".join(out)


_CACHE: dict[str, LLMClient] = {}


def get_client(model_id: str | None = None, config: LLMConfig | None = None) -> LLMClient:
    """Build (and cache) a client for ``model_id`` or the configured default."""
    if model_id is None:
        cfg = config or LLMConfig(
            provider=os.environ.get("LLM_PROVIDER", "openai"),
            model=os.environ.get("LLM_MODEL", ""),
        )
        model_id = f"{cfg.provider}:{cfg.model or DEFAULT_MODELS.get(cfg.provider, '')}"
    spec = parse_model_id(model_id)
    key = spec.model_id
    if key in _CACHE:
        return _CACHE[key]
    cls: type[LLMClient] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
        "mock": MockClient,
    }[spec.provider]
    client = cls(spec, config)
    _CACHE[key] = client
    return client


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in ``text`` (handles code fences and leading prose)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        start = cand.find("{")
        while start != -1:
            depth = 0
            for i in range(start, len(cand)):
                if cand[i] == "{":
                    depth += 1
                elif cand[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start : i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            pass
                        break
            start = cand.find("{", start + 1)
    raise LLMError(f"No JSON object found in model output: {text[:200]!r}")
