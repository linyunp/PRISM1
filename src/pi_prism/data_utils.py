from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def get_statement(example: dict[str, Any]) -> str:
    for key in ("statement", "text", "claim"):
        if key in example:
            return str(example[key])
    raise KeyError("No statement/text/claim field found.")


def get_label(example: dict[str, Any], label_flip: bool = False) -> int:
    label = int(example["label"])
    if label_flip:
        label = 1 - label
    if label not in (0, 1):
        raise ValueError(f"Expected binary label 0/1, got {label}.")
    return label


def load_examples(data_file: str | Path, max_samples: int = -1, label_flip: bool = False) -> tuple[list[str], list[int]]:
    data_file = Path(data_file)
    if data_file.suffix.lower() == ".jsonl":
        records = []
        with data_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        with data_file.open("r", encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, dict):
            for key in ("data", "examples", "records"):
                if key in records and isinstance(records[key], list):
                    records = records[key]
                    break
        if not isinstance(records, list):
            raise ValueError(f"Unsupported JSON structure in {data_file}.")

    if max_samples is not None and max_samples > 0:
        records = records[:max_samples]

    statements = [get_statement(x) for x in records]
    labels = [get_label(x, label_flip=label_flip) for x in records]
    return statements, labels


def domain_to_file(data_root: str | Path, domain: str) -> Path:
    data_root = Path(data_root)
    for suffix in (".json", ".jsonl"):
        path = data_root / f"{domain}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"No data file found for domain {domain} under {data_root}.")

