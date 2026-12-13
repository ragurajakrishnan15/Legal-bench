"""JSONL / JSON / YAML helpers shared by all pipeline stages."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def _to_dict(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    return obj


def write_jsonl(path: str | Path, records: Iterable[Any], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a" if append else "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(_to_dict(r), ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from e


def read_jsonl(path: str | Path, model: type[M] | None = None) -> list[Any]:
    rows = list(iter_jsonl(path))
    return [model.model_validate(r) for r in rows] if model else rows


def read_records(path: str | Path, model: type[M] | None = None) -> list[Any]:
    """Read a JSONL file, a JSON list, or every ``*.jsonl`` file in a directory."""
    path = Path(path)
    if path.is_dir():
        out: list[Any] = []
        for p in sorted(path.glob("*.jsonl")):
            out.extend(read_jsonl(p, model))
        return out
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("results") or data.get("records") or [data]
        return [model.model_validate(r) for r in data] if model else data
    return read_jsonl(path, model)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_dict(obj), indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_yaml(path: str | Path) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
