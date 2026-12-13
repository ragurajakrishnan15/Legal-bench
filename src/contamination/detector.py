"""Unified contamination scan: exact match + n-gram overlap + embedding similarity."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ContaminationConfig
from src.contamination.embedding import Embedder, max_similarity
from src.contamination.ngram import NgramIndex
from src.io import read_records
from src.models import ContaminationReport, EvalSample
from src.text import normalize

TEXT_FIELDS = ("text", "prompt", "completion", "reference_answer", "response", "chosen",
               "content", "question", "answer")


def record_text(rec: dict[str, Any]) -> str:
    """Flatten a training record (plain text, prompt/completion, chat messages) to text."""
    if isinstance(rec, str):
        return rec
    parts = [str(rec[k]) for k in TEXT_FIELDS if rec.get(k)]
    for m in rec.get("messages", []) or []:
        if isinstance(m, dict) and m.get("content"):
            parts.append(str(m["content"]))
    return "\n".join(parts)


def load_training_texts(path: str | Path) -> list[str]:
    return [t for t in (record_text(r) for r in read_records(path)) if t.strip()]


def sample_text(s: EvalSample) -> str:
    return f"{s.prompt}\n{s.reference_answer}"


def _norm_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


@dataclass
class SampleFinding:
    sample_id: str
    exact_match: bool
    ngram_overlap: float
    max_similarity: float
    nearest_train_index: int
    reasons: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return bool(self.reasons)


class ContaminationDetector:
    def __init__(self, config: ContaminationConfig | None = None,
                 embedder: Embedder | None = None, use_embeddings: bool = True):
        self.config = config or ContaminationConfig()
        self.use_embeddings = use_embeddings
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.config.embedding_backend,
                                      self.config.embedding_model)
        return self._embedder

    def scan(self, train_texts: Sequence[str], eval_samples: Sequence[EvalSample],
             scan_id: str | None = None) -> tuple[ContaminationReport, list[SampleFinding]]:
        cfg = self.config
        eval_texts = [sample_text(s) for s in eval_samples]

        train_hashes = {_norm_hash(t) for t in train_texts}
        # Also match a training record that is exactly the eval prompt.
        index = NgramIndex(cfg.ngram_size).add_all(train_texts)

        if self.use_embeddings and train_texts:
            sims, nearest = max_similarity(train_texts, eval_texts, self.embedder)
        else:
            sims, nearest = [0.0] * len(eval_texts), [-1] * len(eval_texts)

        findings: list[SampleFinding] = []
        for i, s in enumerate(eval_samples):
            exact = (_norm_hash(eval_texts[i]) in train_hashes
                     or _norm_hash(s.prompt) in train_hashes)
            ov = index.overlap(eval_texts[i])
            f = SampleFinding(sample_id=s.sample_id, exact_match=exact,
                              ngram_overlap=round(ov, 4), max_similarity=round(float(sims[i]), 4),
                              nearest_train_index=int(nearest[i]))
            if exact:
                f.reasons.append("exact match")
            if ov >= cfg.ngram_overlap_threshold:
                f.reasons.append(f"{cfg.ngram_size}-gram overlap {ov:.0%}")
            if self.use_embeddings and f.max_similarity >= cfg.embedding_similarity_threshold:
                f.reasons.append(f"embedding similarity {f.max_similarity:.3f}")
            findings.append(f)

        n_eval = max(1, len(eval_samples))
        report = ContaminationReport(
            scan_id=scan_id or f"scan_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}",
            training_set_size=len(train_texts),
            eval_set_size=len(eval_samples),
            ngram_overlap_pct=round(100 * sum(
                f.ngram_overlap >= cfg.ngram_overlap_threshold for f in findings) / n_eval, 3),
            high_similarity_pairs=sum(
                f.max_similarity >= cfg.embedding_similarity_threshold for f in findings)
            if self.use_embeddings else 0,
            exact_matches=sum(f.exact_match for f in findings),
            flagged_sample_ids=[f.sample_id for f in findings if f.flagged],
            threshold_config={
                "ngram_pct": cfg.max_contaminated_pct,
                "ngram_size": float(cfg.ngram_size),
                "ngram_overlap_threshold": cfg.ngram_overlap_threshold,
                "embedding_similarity_threshold": cfg.embedding_similarity_threshold,
            },
        )
        return report, findings

    def recommendations(self, report: ContaminationReport) -> list[str]:
        recs = []
        if report.exact_matches:
            recs.append(f"Remove {report.exact_matches} exact-match sample(s) from the eval set "
                        "or the training set before reporting scores.")
        if report.ngram_overlap_pct >= report.threshold_config.get("ngram_pct", 1.0):
            recs.append("N-gram overlap exceeds the allowed rate: regenerate flagged samples "
                        "with new seeds/templates or deduplicate the training corpus.")
        if report.high_similarity_pairs:
            recs.append(f"Review {report.high_similarity_pairs} near-duplicate pair(s); "
                        "paraphrased leakage inflates scores without improving reasoning.")
        if not recs:
            recs.append("No contamination above thresholds; eval set is clean.")
        backend = self.embedder.backend if self.use_embeddings else "off"
        recs.append(f"Embedding backend: {backend}.")
        return recs
