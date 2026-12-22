"""Evaluate a trained causal language model on held-out multilingual data.

Language-specific evaluation data is identified via the ``"language"`` field on
each JSONL row (validated against :data:`varion_ai.corpus.PILOT_LANGUAGES`), paired
with a non-empty ``"text"`` field.

Metrics computed on the bundled synthetic demo corpus are smoke-test numbers only
and are not evidence of language quality.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from varion_ai.corpus import load_corpus
from varion_ai.model import TinyTransformerLM

_MAX_LOG_PERPLEXITY = 700.0


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from a non-negative finite cross-entropy loss.

    Uses float64 and clamps the exponent argument so large losses do not overflow.
    """
    if not math.isfinite(loss):
        raise ValueError(f"Loss must be finite, got {loss!r}")
    if loss < 0.0:
        raise ValueError(f"Loss must be non-negative, got {loss!r}")
    clamped = min(float(loss), _MAX_LOG_PERPLEXITY)
    return float(torch.exp(torch.tensor(clamped, dtype=torch.float64)).item())


def _chunk_token_ids(token_ids: list[int], max_seq_len: int) -> list[list[int]]:
    """Split a token sequence into chunks of length <= max_seq_len without target overlap."""
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2 for causal language modeling")
    if len(token_ids) < 2:
        return []
    if len(token_ids) <= max_seq_len:
        return [token_ids]

    chunks: list[list[int]] = []
    step = max_seq_len - 1
    start = 0
    while start < len(token_ids) - 1:
        chunk = token_ids[start : start + max_seq_len]
        if len(chunk) >= 2:
            chunks.append(chunk)
        if start + max_seq_len >= len(token_ids):
            break
        start += step
    return chunks


def evaluate_rows(
    model: TinyTransformerLM,
    tokenizer: Tokenizer,
    rows: list[dict[str, str]],
    device: torch.device | None = None,
    *,
    data_source: str | None = None,
) -> dict[str, Any]:
    """Evaluate a model on language-tagged rows without updating weights or tracking gradients."""
    if not rows:
        raise ValueError("Evaluation dataset is empty")

    by_language: dict[str, list[str]] = defaultdict(list)
    for index, row in enumerate(rows, start=1):
        language = row.get("language")
        text = row.get("text", "")
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"Evaluation row {index} is missing a valid 'language' field")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Evaluation row {index} has empty 'text'")
        by_language[language].append(text.strip())

    resolved_device = device if device is not None else next(model.parameters()).device
    eos_id = tokenizer.token_to_id("[EOS]")
    vocab_size = tokenizer.get_vocab_size()

    was_training = model.training
    model.eval()

    total_loss_sum = 0.0
    total_tokens = 0
    languages_report: dict[str, dict[str, Any]] = {}

    try:
        with torch.no_grad():
            for language in sorted(by_language):
                texts = by_language[language]
                lang_loss_sum = 0.0
                lang_tokens = 0

                for text in texts:
                    token_ids = list(tokenizer.encode(text).ids)
                    if eos_id is not None:
                        token_ids.append(eos_id)
                    for chunk in _chunk_token_ids(token_ids, model.max_seq_len):
                        batch = torch.tensor([chunk], dtype=torch.long, device=resolved_device)
                        logits = model(batch)
                        shifted_logits = logits[:, :-1, :].reshape(-1, vocab_size)
                        shifted_targets = batch[:, 1:].reshape(-1)
                        nll_sum = F.cross_entropy(
                            shifted_logits, shifted_targets, reduction="sum"
                        )
                        lang_loss_sum += float(nll_sum.item())
                        lang_tokens += int(shifted_targets.numel())

                if lang_tokens == 0:
                    raise ValueError(
                        f"Language '{language}' produced no evaluable target tokens"
                    )

                lang_loss = lang_loss_sum / lang_tokens
                languages_report[language] = {
                    "loss": lang_loss,
                    "perplexity": compute_perplexity(lang_loss),
                    "examples": len(texts),
                    "tokens": lang_tokens,
                }
                total_loss_sum += lang_loss_sum
                total_tokens += lang_tokens
    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Evaluation dataset produced no evaluable target tokens")

    overall_loss = total_loss_sum / total_tokens
    report: dict[str, Any] = {
        "status": "smoke_evaluation_only",
        "warning": (
            "Metrics computed on synthetic or small demo data are not evidence of "
            "language quality."
        ),
        "examples": len(rows),
        "tokens_evaluated": total_tokens,
        "evaluation": {
            "overall_loss": overall_loss,
            "overall_perplexity": compute_perplexity(overall_loss),
            "languages": languages_report,
        },
    }
    if data_source is not None:
        report["data_path"] = data_source
    return report


def save_evaluation_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write an evaluation report as formatted UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    target.write_text(payload, encoding="utf-8")
    return target


def _resolve_model_config(
    *,
    config_path: Path | None,
    checkpoint_dir: Path | None,
    vocab_size: int,
) -> dict[str, Any]:
    if config_path is not None:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return {
            "vocab_size": vocab_size,
            "d_model": int(raw["d_model"]),
            "n_heads": int(raw["n_heads"]),
            "n_layers": int(raw["n_layers"]),
            "max_seq_len": int(raw.get("max_seq_len", raw["seq_len"])),
            "dropout": float(raw.get("dropout", 0.0)),
        }

    if checkpoint_dir is not None:
        run_path = checkpoint_dir / "run.json"
        if run_path.exists():
            run_data = json.loads(run_path.read_text(encoding="utf-8"))
            if "model_config" in run_data:
                return dict(run_data["model_config"])

    raise ValueError(
        "Model architecture config is required: pass --config or use a checkpoint "
        "directory containing run.json with model_config."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir
    model_path = args.model or (checkpoint_dir / "model.pt" if checkpoint_dir else None)
    tokenizer_path = args.tokenizer or (
        checkpoint_dir / "tokenizer.json" if checkpoint_dir else None
    )
    data_path = args.data or (checkpoint_dir / "val.jsonl" if checkpoint_dir else None)
    output_path = args.output or (
        checkpoint_dir / "evaluation.json"
        if checkpoint_dir
        else Path("outputs/demo/evaluation.json")
    )

    if model_path is None or tokenizer_path is None:
        raise ValueError("Provide --checkpoint-dir or both --model and --tokenizer")
    if data_path is None:
        raise ValueError("Provide --data pointing to a held-out evaluation JSONL file")

    rows = load_corpus(data_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model_config = _resolve_model_config(
        config_path=args.config,
        checkpoint_dir=checkpoint_dir,
        vocab_size=tokenizer.get_vocab_size(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTransformerLM(
        int(model_config["vocab_size"]),
        d_model=int(model_config["d_model"]),
        n_heads=int(model_config["n_heads"]),
        n_layers=int(model_config["n_layers"]),
        max_seq_len=int(model_config["max_seq_len"]),
        dropout=float(model_config.get("dropout", 0.0)),
    ).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    report = evaluate_rows(model, tokenizer, rows, device=device, data_source=str(data_path))
    save_evaluation_report(report, output_path)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
