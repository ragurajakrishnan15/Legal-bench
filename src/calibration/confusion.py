"""Expert × grader confusion matrices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.models import GradeLabel

DEFAULT_LABELS = [GradeLabel.CORRECT, GradeLabel.PARTIAL, GradeLabel.INCORRECT]


@dataclass
class ConfusionMatrix:
    labels: list[str]
    matrix: np.ndarray  # rows = expert, cols = grader

    @property
    def n(self) -> int:
        return int(self.matrix.sum())

    @property
    def accuracy(self) -> float:
        return float(np.trace(self.matrix) / self.n) if self.n else float("nan")

    def per_class(self) -> dict[str, dict[str, float]]:
        out = {}
        for i, lab in enumerate(self.labels):
            tp = self.matrix[i, i]
            col, row = self.matrix[:, i].sum(), self.matrix[i, :].sum()
            out[lab] = {
                "precision": float(tp / col) if col else float("nan"),
                "recall": float(tp / row) if row else float("nan"),
                "support": int(row),
            }
        return out

    def leniency(self) -> float:
        """Share of items the grader rated *higher* than the expert (label order best→worst).

        Positive values mean the automated grader is too lenient.
        """
        if not self.n:
            return float("nan")
        # Labels are ordered best→worst, so cell [i, j] with j < i (lower triangle) means the
        # grader gave a better label than the expert; the upper triangle is the reverse.
        lenient = np.tril(self.matrix, -1).sum()
        harsh = np.triu(self.matrix, 1).sum()
        return float((lenient - harsh) / self.n)

    def to_dict(self) -> dict:
        return {"labels": self.labels, "matrix": self.matrix.astype(int).tolist(),
                "accuracy": self.accuracy, "leniency": self.leniency()}

    def format(self) -> str:
        width = max(len(lab) for lab in self.labels) + 2
        head = " " * (width + 2) + "".join(f"{lab.title():>{width}}" for lab in self.labels)
        rows = [head]
        for i, lab in enumerate(self.labels):
            cells = "".join(f"{int(v):>{width}}" for v in self.matrix[i])
            rows.append(f"  {lab.title():<{width}}{cells}")
        return "\n".join(rows)


def confusion_matrix(expert: Sequence[str | GradeLabel], grader: Sequence[str | GradeLabel],
                     labels: Sequence[str | GradeLabel] = DEFAULT_LABELS) -> ConfusionMatrix:
    labs = [GradeLabel(x).value for x in labels]
    idx = {lab: i for i, lab in enumerate(labs)}
    m = np.zeros((len(labs), len(labs)), dtype=float)
    for e, g in zip(expert, grader):
        m[idx[GradeLabel(e).value], idx[GradeLabel(g).value]] += 1
    return ConfusionMatrix(labels=labs, matrix=m)
