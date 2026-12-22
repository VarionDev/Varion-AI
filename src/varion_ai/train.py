"""Train a short smoke-demo baseline; not a research pretraining run."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from varion_ai.corpus import load_corpus, save_corpus, split_corpus
from varion_ai.model import TinyTransformerLM
from varion_ai.tokenization import train_bpe


def make_batches(tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    if len(tokens) <= seq_len + 1:
        raise ValueError("Corpus token stream must be longer than seq_len + 1")
    starts = torch.randint(len(tokens) - seq_len - 1, (batch_size,))
    x = torch.stack([tokens[i : i + seq_len] for i in starts])
    y = torch.stack([tokens[i + 1 : i + seq_len + 1] for i in starts])
    return x.to(device), y.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo_multilingual.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 17))
    random.seed(seed)
    torch.manual_seed(seed)
    rows = load_corpus(args.data)
    val_fraction = config.get("val_fraction")
    if val_fraction is not None:
        train_rows, val_rows = split_corpus(rows, val_fraction=float(val_fraction), seed=seed)
    else:
        train_rows, val_rows = rows, []

    tokenizer = train_bpe([row["text"] for row in train_rows], int(config["vocab_size"]))
    tokenizer.add_special_tokens(["[EOS]"])
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer is missing the [EOS] special token")
    tokens = [
        token for row in train_rows for token in tokenizer.encode(row["text"]).ids + [eos_id]
    ]
    token_stream = torch.tensor(tokens, dtype=torch.long)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "d_model": int(config["d_model"]),
        "n_heads": int(config["n_heads"]),
        "n_layers": int(config["n_layers"]),
        "max_seq_len": int(config["seq_len"]),
        "dropout": float(config.get("dropout", 0.0)),
    }
    model = TinyTransformerLM(
        model_config["vocab_size"],
        d_model=model_config["d_model"],
        n_heads=model_config["n_heads"],
        n_layers=model_config["n_layers"],
        max_seq_len=model_config["max_seq_len"],
        dropout=model_config["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    model.train()
    final_loss = 0.0
    for _ in range(int(config["steps"])):
        x, y = make_batches(token_stream, int(config["batch_size"]), int(config["seq_len"]), device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, tokenizer.get_vocab_size()), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output / "tokenizer.json"))
    torch.save(model.state_dict(), args.output / "model.pt")
    if val_rows:
        save_corpus(val_rows, args.output / "val.jsonl")
    metadata = {
        "status": "smoke_demo_only",
        "seed": seed,
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "tokens_seen_in_corpus": len(token_stream),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "steps": int(config["steps"]),
        "final_training_loss": final_loss,
        "model_config": model_config,
        "warning": "Synthetic toy data; this run is not evidence of language quality.",
    }
    if val_fraction is not None:
        metadata["val_fraction"] = float(val_fraction)
    (args.output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
