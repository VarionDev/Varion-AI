"""Loading and preparing the project's synthetic multilingual demo corpus."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

PILOT_LANGUAGES = ("en", "fa", "ar", "es")


def load_corpus(path: str | Path) -> list[dict[str, str]]:
    """Load validated JSONL rows containing a pilot language and non-empty text."""
    rows: list[dict[str, str]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("language") not in PILOT_LANGUAGES or not row.get("text", "").strip():
                raise ValueError(f"Invalid demo corpus row at line {line_number}")
            rows.append({"language": row["language"], "text": row["text"].strip()})
    if not rows:
        raise ValueError("The demo corpus contains no usable rows")
    return rows


def split_corpus(
    rows: list[dict[str, str]],
    *,
    val_fraction: float = 0.25,
    seed: int = 17,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically split corpus rows into disjoint train and validation sets per language."""
    if not rows:
        raise ValueError("Cannot split an empty corpus")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1 (exclusive)")

    by_language: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_language[row["language"]].append(row)

    rng = random.Random(seed)
    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []

    for language in sorted(by_language):
        lang_rows = list(by_language[language])
        if len(lang_rows) < 2:
            raise ValueError(
                f"Language '{language}' needs at least 2 rows to split into train and val sets"
            )
        rng.shuffle(lang_rows)
        val_count = max(1, min(len(lang_rows) - 1, round(len(lang_rows) * val_fraction)))
        val_rows.extend(lang_rows[:val_count])
        train_rows.extend(lang_rows[val_count:])

    return train_rows, val_rows


def save_corpus(rows: list[dict[str, str]], path: str | Path) -> Path:
    """Write corpus rows as UTF-8 JSONL to the given path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target
