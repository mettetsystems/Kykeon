import base64
import json
import shutil
from pathlib import Path

import pytest

from kykeon_backend.checkpoints import inspect_checkpoint
from kykeon_backend.errors import UnsupportedModel
from kykeon_backend.tokenizer_support import load_checkpoint_tokenizer, tokenizer_requirement
from tests.conftest import HEADERS


def _sentencepiece_checkpoint(source: Path, dest: Path) -> Path:
    import sentencepiece as spm

    shutil.copytree(source, dest)
    (dest / "tokenizer.json").unlink()
    corpus = dest / "corpus.txt"
    corpus.write_text(("hello world\n" * 30) + ("abcdefghijklmnopqrstuvwxyz\n" * 10))
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(dest / "tokenizer"),
        vocab_size=48,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        minloglevel=2,
    )
    corpus.unlink()
    (dest / "tokenizer.vocab").unlink(missing_ok=True)
    (dest / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            }
        )
    )
    return dest


def _tiktoken_checkpoint(source: Path, dest: Path) -> Path:
    shutil.copytree(source, dest)
    (dest / "tokenizer.json").unlink()
    lines = []
    for rank, value in enumerate(range(256)):
        lines.append(f"{base64.b64encode(bytes([value])).decode()} {rank}")
    lines.append(f"{base64.b64encode(b'hi').decode()} 256")
    (dest / "tokenizer.model").write_text("\n".join(lines) + "\n")
    (dest / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizer",
                "bos_token": "<|begin_of_text|>",
                "eos_token": "<|end_of_text|>",
            }
        )
    )
    return dest


def test_fast_tokenizer_fixture_still_registers(world):
    inspection = inspect_checkpoint(world["model"])
    assert inspection["tokenizer"]["backend"] == "tokenizers"
    assert inspection["tokenizer"]["source"] == "tokenizer.json"


def test_sentencepiece_tokenizer_loads_and_keeps_spaces(world, tmp_path: Path):
    model = _sentencepiece_checkpoint(world["model"], tmp_path / "sp-llama")
    requirement = tokenizer_requirement(model)
    assert requirement["backend"] == "sentencepiece"
    tokenizer, summary = load_checkpoint_tokenizer(model)
    assert summary["backend"] == "sentencepiece"
    decoded = tokenizer.decode(tokenizer("hello world")["input_ids"], skip_special_tokens=True)
    assert "hello world" in decoded.replace("▁", " ")


def test_tiktoken_tokenizer_model_loads(world, tmp_path: Path):
    model = _tiktoken_checkpoint(world["model"], tmp_path / "tik-llama")
    assert tokenizer_requirement(model)["backend"] == "tiktoken"
    tokenizer, summary = load_checkpoint_tokenizer(model)
    assert summary["backend"] == "tiktoken"
    assert tokenizer.decode(tokenizer("hi")["input_ids"], skip_special_tokens=True).strip() == "hi"


def test_missing_sentencepiece_is_named(world, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = _sentencepiece_checkpoint(world["model"], tmp_path / "sp-missing")
    monkeypatch.setattr(
        "kykeon_backend.tokenizer_support.library_status",
        lambda: {
            "tokenizers": True,
            "sentencepiece": False,
            "protobuf": False,
            "tiktoken": True,
        },
    )
    with pytest.raises(UnsupportedModel, match="sentencepiece"):
        load_checkpoint_tokenizer(model)


def test_register_reports_tokenizer_backend(world):
    response = world["client"].post(
        "/api/v1/models/register",
        headers=HEADERS,
        json={"path": str(world["model"])},
    )
    assert response.status_code == 200, response.text
    assert response.json()["tokenizer"]["backend"] == "tokenizers"
