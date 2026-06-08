"""Tests for deterministic fingerprint utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from datagenome.core.fingerprint import (
    compute_corpus_fingerprint,
    sha256_file,
    sha256_text,
    validate_embedder_compatibility,
)
from datagenome.core.types import EmbedderFingerprint


def _embedder() -> EmbedderFingerprint:
    return EmbedderFingerprint(
        provider="sentence-transformers",
        model_name="all-MiniLM-L6-v2",
        model_revision="sha256:embedder",
        embedding_dimension=384,
        pooling="mean",
        normalized=True,
        distance_metric="cosine",
    )


def test_sha256_text_is_deterministic() -> None:
    text = "DataGenome foundation layer"
    expected = hashlib.sha256(text.encode("utf-8")).hexdigest()

    assert sha256_text(text) == expected
    assert sha256_text(text) == sha256_text(text)


def test_sha256_file_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "document.txt"
    path.write_text("stable file content", encoding="utf-8")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    assert sha256_file(path) == expected
    assert sha256_file(path) == sha256_file(path)


def test_corpus_fingerprint_is_order_independent() -> None:
    documents = ("alpha", "beta", "gamma")

    first = compute_corpus_fingerprint(documents, source_path="memory://corpus")
    second = compute_corpus_fingerprint(tuple(reversed(documents)), source_path="memory://corpus")

    assert first.corpus_sha256 == second.corpus_sha256
    assert first.n_docs == second.n_docs == 3
    assert first.source_path == second.source_path == "memory://corpus"


def test_corpus_fingerprint_changes_when_document_changes() -> None:
    original = compute_corpus_fingerprint(("alpha", "beta"), source_path="memory://corpus")
    changed = compute_corpus_fingerprint(("alpha", "changed"), source_path="memory://corpus")

    assert original.corpus_sha256 != changed.corpus_sha256
    assert original.n_docs == changed.n_docs == 2


def test_embedder_compatibility_success() -> None:
    embedder = _embedder()

    assert validate_embedder_compatibility(current=embedder, cached=embedder)


def test_embedder_compatibility_failure() -> None:
    current = _embedder()
    cached = current.model_copy(update={"model_revision": "sha256:older"})

    with pytest.raises(ValueError, match="Embedder fingerprint mismatch"):
        validate_embedder_compatibility(current=current, cached=cached)
