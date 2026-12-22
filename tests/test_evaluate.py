import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from varion_ai.corpus import load_corpus, split_corpus
from varion_ai.evaluate import compute_perplexity, evaluate_rows, save_evaluation_report
from varion_ai.model import TinyTransformerLM
from varion_ai.tokenization import train_bpe

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_compute_perplexity_values_and_stability():
    assert compute_perplexity(0.0) == pytest.approx(1.0)
    assert compute_perplexity(2.0) == pytest.approx(math.exp(2.0))

    large_ppl = compute_perplexity(1000.0)
    assert math.isfinite(large_ppl)
    assert large_ppl > 0.0


@pytest.mark.parametrize("bad_loss", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_compute_perplexity_rejects_invalid_loss(bad_loss: float):
    with pytest.raises(ValueError):
        compute_perplexity(bad_loss)


def test_split_corpus_is_deterministic_and_disjoint():
    rows = load_corpus(REPO_ROOT / "data" / "demo_multilingual.jsonl")
    train_a, val_a = split_corpus(rows, val_fraction=0.25, seed=17)
    train_b, val_b = split_corpus(rows, val_fraction=0.25, seed=17)

    assert train_a == train_b
    assert val_a == val_b
    assert len(train_a) + len(val_a) == len(rows)
    assert {r["language"] for r in train_a} == {"en", "fa", "ar", "es"}
    assert {r["language"] for r in val_a} == {"en", "fa", "ar", "es"}

    train_texts = {r["text"] for r in train_a}
    val_texts = {r["text"] for r in val_a}
    assert train_texts.isdisjoint(val_texts)


def test_split_corpus_validation():
    with pytest.raises(ValueError, match="empty"):
        split_corpus([])
    rows = [{"language": "en", "text": "one"}, {"language": "en", "text": "two"}]
    with pytest.raises(ValueError, match="val_fraction"):
        split_corpus(rows, val_fraction=0.0)
    with pytest.raises(ValueError, match="val_fraction"):
        split_corpus(rows, val_fraction=1.0)
    with pytest.raises(ValueError, match="at least 2 rows"):
        split_corpus([{"language": "en", "text": "only one"}], val_fraction=0.5)


def test_evaluate_rows_matches_manual_loss_and_preserves_weights_and_no_grad():
    torch.manual_seed(7)
    eval_rows = [
        {"language": "en", "text": "Hello world from tests."},
        {"language": "fa", "text": "سلام دنیا از آزمایش."},
    ]
    tokenizer = train_bpe([row["text"] for row in eval_rows], vocab_size=300)
    tokenizer.add_special_tokens(["[EOS]"])
    eos_id = tokenizer.token_to_id("[EOS]")
    vocab_size = tokenizer.get_vocab_size()

    model = TinyTransformerLM(
        vocab_size=vocab_size, d_model=32, n_heads=4, n_layers=1, max_seq_len=64
    )
    model.train()
    before_params = [param.detach().clone() for param in model.parameters()]

    report = evaluate_rows(model, tokenizer, eval_rows)

    assert model.training is True
    for before, after in zip(before_params, model.parameters()):
        assert torch.equal(before, after)
        assert after.grad is None

    # Compute expected token-weighted cross-entropy manually
    model.eval()
    expected_by_lang: dict[str, tuple[float, int]] = {}
    with torch.no_grad():
        for row in eval_rows:
            ids = list(tokenizer.encode(row["text"]).ids)
            if eos_id is not None:
                ids.append(eos_id)
            batch = torch.tensor([ids], dtype=torch.long)
            logits = model(batch)
            nll = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, vocab_size),
                batch[:, 1:].reshape(-1),
                reduction="sum",
            )
            expected_by_lang[row["language"]] = (float(nll.item()), len(ids) - 1)

    total_nll = sum(v[0] for v in expected_by_lang.values())
    total_tokens = sum(v[1] for v in expected_by_lang.values())
    expected_overall_loss = total_nll / total_tokens

    evaluation = report["evaluation"]
    assert evaluation["overall_loss"] == pytest.approx(expected_overall_loss)
    assert evaluation["overall_perplexity"] == pytest.approx(math.exp(expected_overall_loss))
    assert set(evaluation["languages"]) == {"en", "fa"}
    for lang, (nll_sum, count) in expected_by_lang.items():
        lang_loss = nll_sum / count
        assert evaluation["languages"][lang]["loss"] == pytest.approx(lang_loss)
        assert evaluation["languages"][lang]["perplexity"] == pytest.approx(math.exp(lang_loss))


def test_evaluate_rows_handles_sequences_longer_than_max_seq_len():
    long_text = " ".join(["word"] * 40)
    rows = [{"language": "en", "text": long_text}]
    tokenizer = train_bpe([long_text], vocab_size=280)
    tokenizer.add_special_tokens(["[EOS]"])
    model = TinyTransformerLM(
        vocab_size=tokenizer.get_vocab_size(), d_model=16, n_heads=2, n_layers=1, max_seq_len=8
    )

    report = evaluate_rows(model, tokenizer, rows)
    assert math.isfinite(report["evaluation"]["overall_loss"])
    assert math.isfinite(report["evaluation"]["overall_perplexity"])


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([], "empty"),
        ([{"language": "", "text": "hello"}], "language"),
        ([{"language": "en", "text": "   "}], "empty 'text'"),
    ],
)
def test_evaluate_rows_rejects_empty_or_invalid_inputs(rows, match):
    tokenizer = train_bpe(["hello"], vocab_size=260)
    model = TinyTransformerLM(
        vocab_size=tokenizer.get_vocab_size(), d_model=16, n_heads=2, n_layers=1, max_seq_len=8
    )
    with pytest.raises(ValueError, match=match):
        evaluate_rows(model, tokenizer, rows)


def test_save_evaluation_report_writes_valid_json(tmp_path: Path):
    output_file = tmp_path / "nested" / "evaluation.json"
    report = {"evaluation": {"overall_loss": 1.5, "overall_perplexity": math.exp(1.5)}}
    saved = save_evaluation_report(report, output_file)
    assert saved == output_file
    loaded = json.loads(output_file.read_text(encoding="utf-8"))
    assert loaded == report


def test_cli_train_split_and_evaluate_integration(tmp_path: Path):
    src_path = str(REPO_ROOT / "src")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_path
    )

    data_path = REPO_ROOT / "data" / "demo_multilingual.jsonl"
    config_path = tmp_path / "train_config.json"
    config_path.write_text(
        json.dumps(
            {
                "seed": 17,
                "vocab_size": 320,
                "d_model": 32,
                "n_heads": 4,
                "n_layers": 1,
                "seq_len": 16,
                "batch_size": 2,
                "steps": 2,
                "learning_rate": 0.0003,
                "dropout": 0.0,
                "val_fraction": 0.25,
            }
        ),
        encoding="utf-8",
    )

    train_dir = tmp_path / "train_run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "varion_ai.train",
            "--data",
            str(data_path),
            "--config",
            str(config_path),
            "--output",
            str(train_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    val_path = train_dir / "val.jsonl"
    assert val_path.exists()
    run_meta = json.loads((train_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["train_examples"] == 12
    assert run_meta["val_examples"] == 4

    eval_output = tmp_path / "evaluation.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "varion_ai.evaluate",
            "--checkpoint-dir",
            str(train_dir),
            "--output",
            str(eval_output),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    assert eval_output.exists()
    eval_report = json.loads(eval_output.read_text(encoding="utf-8"))
    assert "warning" in eval_report
    evaluation = eval_report["evaluation"]
    assert math.isfinite(evaluation["overall_loss"])
    assert math.isfinite(evaluation["overall_perplexity"])
    assert set(evaluation["languages"]) == {"ar", "en", "es", "fa"}
    for lang_metrics in evaluation["languages"].values():
        assert math.isfinite(lang_metrics["loss"])
        assert math.isfinite(lang_metrics["perplexity"])
