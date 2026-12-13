"""Embedding-similarity scanning.

Uses sentence-transformers when installed (``pip install 'legalbench-forge[embeddings]'``);
otherwise falls back to TF-IDF vectors (word 1-2 grams), which catches near-verbatim reuse
and light paraphrase but not deep paraphrase.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class Embedder:
    def __init__(self, backend: str = "auto", model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._st = None
        if backend in ("auto", "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._st = SentenceTransformer(model_name)
                backend = "sentence-transformers"
            except Exception:  # ImportError or model download failure
                if backend == "sentence-transformers":
                    raise
                backend = "tfidf"
        if backend != "sentence-transformers" and backend != "tfidf":
            raise ValueError("backend must be auto, sentence-transformers, or tfidf")
        self.backend = backend

    def encode_pair(self, a: Sequence[str], b: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Encode two corpora into a shared, L2-normalized vector space."""
        if self.backend == "sentence-transformers":
            ea = self._st.encode(list(a), normalize_embeddings=True, show_progress_bar=False)
            eb = self._st.encode(list(b), normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(ea), np.asarray(eb)
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        vec.fit(list(a) + list(b))
        return (_normalize(vec.transform(list(a)).toarray()),
                _normalize(vec.transform(list(b)).toarray()))


def max_similarity(train_texts: Sequence[str], eval_texts: Sequence[str],
                   embedder: Embedder | None = None, chunk: int = 512
                   ) -> tuple[np.ndarray, np.ndarray]:
    """For each eval text, the max cosine similarity to any training text and its index."""
    if not train_texts or not eval_texts:
        return np.zeros(len(eval_texts)), np.full(len(eval_texts), -1)
    embedder = embedder or Embedder()
    tr, ev = embedder.encode_pair(train_texts, eval_texts)
    best = np.full(len(eval_texts), -1.0)
    arg = np.full(len(eval_texts), -1)
    for start in range(0, tr.shape[0], chunk):
        sims = ev @ tr[start : start + chunk].T
        idx = sims.argmax(axis=1)
        vals = sims[np.arange(len(eval_texts)), idx]
        better = vals > best
        best[better] = vals[better]
        arg[better] = idx[better] + start
    return best, arg
