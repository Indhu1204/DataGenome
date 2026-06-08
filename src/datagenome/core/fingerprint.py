"""Deterministic fingerprint utilities for DataGenome.

Layer 0 fingerprinting deliberately contains no caching, model loading, or
registry behavior. It only provides stable SHA-256 helpers, corpus fingerprint
construction, and embedder compatibility validation.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from datagenome.core.types import CorpusFingerprint, EmbedderFingerprint


def sha256_text(text: str) -> str:
    """Return the SHA-256 hexadecimal digest for UTF-8 encoded text.

    The function is deterministic across platforms because it always encodes
    text as UTF-8 before hashing and returns the canonical lowercase hex digest.
    """

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hexadecimal digest for a file's raw bytes.

    The file is read in fixed-size binary chunks so large files can be hashed
    without loading the complete file into memory.
    """

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_corpus_fingerprint(
    documents: Sequence[str],
    source_path: str,
) -> CorpusFingerprint:
    """Compute an order-independent fingerprint for a corpus.

    Each document is hashed independently with SHA-256. The document hashes are
    sorted lexicographically, joined with newline separators, and hashed again
    to produce the corpus digest. Sorting the per-document hashes makes the
    result deterministic regardless of document order while still changing when
    any document changes.
    """

    document_hashes = sorted(sha256_text(document) for document in documents)
    corpus_sha256 = sha256_text("\n".join(document_hashes))
    return CorpusFingerprint(
        corpus_sha256=corpus_sha256,
        n_docs=len(documents),
        source_path=source_path,
        computed_at=datetime.now(UTC),
    )


def validate_embedder_compatibility(
    current: EmbedderFingerprint,
    cached: EmbedderFingerprint,
) -> bool:
    """Validate that cached embeddings are compatible with the current embedder.

    Returns ``True`` when the embedder fingerprints match. Raises ``ValueError``
    with both fingerprints included when cached embeddings cannot be reused.
    """

    if current.is_compatible(cached):
        return True

    msg = (
        "Embedder fingerprint mismatch: current embedder is not compatible "
        f"with cached embedder. current={current.model_dump(mode='json')!r}; "
        f"cached={cached.model_dump(mode='json')!r}"
    )
    raise ValueError(msg)
