"""Domain × difficulty coverage analysis for an eval set."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.models import Difficulty, EvalSample, LegalDomain


def coverage_table(samples: Sequence[EvalSample]) -> pd.DataFrame:
    """Counts of accepted samples per domain (rows) and difficulty (columns)."""
    rows = [{"domain": s.domain.value, "difficulty": s.difficulty.value}
            for s in samples if s.accepted]
    df = pd.DataFrame(rows, columns=["domain", "difficulty"])
    table = pd.crosstab(df["domain"], df["difficulty"]) if not df.empty else pd.DataFrame()
    table = table.reindex(index=[d.value for d in LegalDomain],
                          columns=[d.value for d in Difficulty], fill_value=0)
    table["total"] = table.sum(axis=1)
    return table


def task_counts(samples: Sequence[EvalSample]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in samples:
        if s.accepted:
            out[s.task_name] = out.get(s.task_name, 0) + 1
    return out


def coverage_gaps(samples: Sequence[EvalSample], expected_tasks: Sequence[str],
                  min_per_task: int) -> list[str]:
    counts = task_counts(samples)
    gaps = []
    for t in expected_tasks:
        if counts.get(t, 0) < min_per_task:
            gaps.append(f"{t}: {counts.get(t, 0)}/{min_per_task} samples")
    table = coverage_table(samples)
    for domain, row in table.iterrows():
        if row["total"] == 0:
            gaps.append(f"domain {domain} has no samples")
    return gaps
