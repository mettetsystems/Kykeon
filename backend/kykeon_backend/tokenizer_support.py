"""Load a local Llama tokenizer with the library its files actually need.

Llama checkpoints use either a fast tokenizer.json, a SentencePiece
tokenizer.model, or a tiktoken BPE file. Those libraries are optional in
Transformers, so Kykeon checks them before AutoTokenizer and names the
missing package instead of surfacing a generic load failure.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from .errors import MalformedCheckpoint, UnsupportedModel


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def library_status() -> dict[str, bool]:
    return {
        "tokenizers": _installed("tokenizers"),
        "sentencepiece": _installed("sentencepiece"),
        "protobuf": _installed("google.protobuf"),
        "tiktoken": _installed("tiktoken"),
    }


def _looks_like_tiktoken(path: Path) -> bool:
    sample = path.read_bytes()[:240]
    try:
        text = sample.decode("ascii")
    except UnicodeDecodeError:
        return False
    line = next((item for item in text.splitlines() if item.strip()), "")
    parts = line.split()
    return len(parts) == 2 and parts[1].isdigit()


def _sentencepiece_loads(path: Path) -> bool:
    if not _installed("sentencepiece"):
        return False
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor()
    try:
        processor.Load(str(path))
    except Exception:
        return False
    return True


def tokenizer_requirement(directory: Path) -> dict[str, Any]:
    json_path = directory / "tokenizer.json"
    model_path = directory / "tokenizer.model"
    legacy_path = directory / "tiktoken.model"
    if json_path.is_file():
        return {
            "source": "tokenizer.json",
            "backend": "tokenizers",
            "libraries": ["tokenizers"],
        }
    if legacy_path.is_file():
        return {
            "source": "tiktoken.model",
            "backend": "tiktoken",
            "libraries": ["tiktoken"],
        }
    if not model_path.is_file():
        raise MalformedCheckpoint(
            "This checkpoint has no tokenizer.json, tokenizer.model, or tiktoken.model. "
            "Kykeon does not download a tokenizer."
        )
    if _looks_like_tiktoken(model_path):
        return {
            "source": "tokenizer.model",
            "backend": "tiktoken",
            "libraries": ["tiktoken"],
        }
    status = library_status()
    if not status["sentencepiece"] or not status["protobuf"]:
        missing = [
            name
            for name in ("sentencepiece", "protobuf")
            if not status[name]
        ]
        raise UnsupportedModel(
            "This checkpoint uses a SentencePiece tokenizer.model, and "
            + " and ".join(missing)
            + " is not installed. Install the pinned backend requirements. "
            "Kykeon will not guess a different tokenizer."
        )
    if not _sentencepiece_loads(model_path):
        return {
            "source": "tokenizer.model",
            "backend": "tiktoken",
            "libraries": ["tiktoken"],
        }
    return {
        "source": "tokenizer.model",
        "backend": "sentencepiece",
        "libraries": ["sentencepiece", "protobuf"],
    }


def require_tokenizer_libraries(directory: Path) -> dict[str, Any]:
    requirement = tokenizer_requirement(directory)
    missing = []
    status = library_status()
    for library in requirement["libraries"]:
        key = "protobuf" if library == "protobuf" else library
        if not status.get(key, False):
            missing.append(library)
    if missing:
        raise UnsupportedModel(
            f"Loading {requirement['source']} needs {', '.join(missing)}. "
            "Install the pinned backend requirements. Kykeon will not substitute another tokenizer."
        )
    return requirement


def load_checkpoint_tokenizer(directory: Path):
    from transformers import AutoTokenizer

    requirement = require_tokenizer_libraries(directory)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            directory,
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception as exc:
        raise UnsupportedModel(
            f"The local tokenizer could not be loaded ({requirement['backend']}): {exc}"
        ) from exc
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    summary = {
        **requirement,
        "class_name": type(tokenizer).__name__,
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
    }
    return tokenizer, summary
