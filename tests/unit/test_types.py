"""Tests for DataGenome foundation types."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ValidationError

from datagenome.core.types import (
    ClusterSummary,
    CorpusFingerprint,
    CoverageReport,
    EmbedderFingerprint,
    GapRegion,
    RunManifest,
    SelectionConfig,
)


def _embedder() -> EmbedderFingerprint:
    return EmbedderFingerprint(
        provider="sentence-transformers",
        model_name="all-MiniLM-L6-v2",
        model_revision="sha256:embedder",
        embedding_dimension=3,
        pooling="mean",
        normalized=True,
        distance_metric="cosine",
    )


def _corpus() -> CorpusFingerprint:
    return CorpusFingerprint(
        corpus_sha256="a" * 64,
        n_docs=42,
        source_path="memory://support-faq",
        computed_at=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
    )


def _cluster() -> ClusterSummary:
    return ClusterSummary(
        cluster_id="cluster-a",
        size=10,
        centroid=(0.1, 0.2, 0.3),
        coverage_score=0.8,
        representative_ids=("doc-1", "doc-2"),
    )


def _gap() -> GapRegion:
    return GapRegion(
        gap_id="gap-a",
        centroid=(0.4, 0.5, 0.6),
        severity=0.7,
        nearest_cluster_ids=("cluster-a",),
        required_examples=3,
    )


def _coverage_report() -> CoverageReport:
    return CoverageReport(
        corpus=_corpus(),
        embedder=_embedder(),
        generated_at=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
        clusters=(_cluster(),),
        gaps=(_gap(),),
        overall_coverage=0.72,
    )


def _selection() -> SelectionConfig:
    return SelectionConfig(
        target_examples=25,
        min_per_gap=2,
        max_per_cluster=10,
        gap_weight=0.6,
        diversity_weight=0.4,
        random_seed=1337,
        deduplicate=True,
    )


def _manifest() -> RunManifest:
    return RunManifest(
        run_id="run-001",
        created_at=datetime(2026, 6, 8, 1, 0, tzinfo=UTC),
        datagenome_version="0.1.0",
        corpus=_corpus(),
        embedder=_embedder(),
        selection=_selection(),
        coverage_report=_coverage_report(),
        metadata={"operator": "unit-test", "dry_run": True},
    )


def test_foundation_types_serialize_to_json_compatible_payloads() -> None:
    manifest = _manifest()

    payload = manifest.to_jsonable()

    assert payload["created_at"] == "2026-06-08T01:00:00Z"
    assert payload["coverage_report"]["generated_at"] == "2026-06-08T00:00:00Z"
    assert payload["coverage_report"]["clusters"][0]["centroid"] == [0.1, 0.2, 0.3]
    assert payload["selection"]["deduplicate"] is True


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (EmbedderFingerprint, {"provider": "", "embedding_dimension": 0}),
        (CorpusFingerprint, {"corpus_sha256": "", "n_docs": -1, "source_path": ""}),
        (ClusterSummary, {"cluster_id": "x", "size": 0, "centroid": (), "coverage_score": 2.0}),
        (GapRegion, {"gap_id": "x", "centroid": (), "severity": -0.1, "required_examples": 0}),
        (
            SelectionConfig,
            {
                "target_examples": 5,
                "min_per_gap": 6,
                "max_per_cluster": 1,
                "gap_weight": 0.5,
                "diversity_weight": 0.5,
                "random_seed": 1,
                "deduplicate": True,
            },
        ),
    ],
)
def test_foundation_types_validate_invalid_payloads(
    model: type[BaseModel],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_coverage_report_rejects_centroid_dimension_mismatch() -> None:
    with pytest.raises(ValidationError, match="centroid dimension"):
        CoverageReport(
            corpus=_corpus(),
            embedder=_embedder(),
            generated_at=datetime(2026, 6, 8, 0, 0, tzinfo=UTC),
            clusters=(
                ClusterSummary(
                    cluster_id="cluster-b",
                    size=1,
                    centroid=(0.1, 0.2),
                    coverage_score=0.5,
                ),
            ),
            gaps=(),
            overall_coverage=0.5,
        )


def test_compatibility_checks_compare_exact_fingerprints() -> None:
    report = _coverage_report()
    changed_embedder = _embedder().model_copy(update={"model_revision": "sha256:changed"})
    changed_corpus = _corpus().model_copy(update={"corpus_sha256": "b" * 64})

    assert _embedder().is_compatible_with(_embedder())
    assert _corpus().is_compatible_with(_corpus())
    assert report.is_compatible_with(corpus=_corpus(), embedder=_embedder())
    assert not report.is_compatible_with(corpus=_corpus(), embedder=changed_embedder)
    assert not report.is_compatible_with(corpus=changed_corpus, embedder=_embedder())


def test_run_manifest_rejects_incompatible_coverage_report() -> None:
    incompatible_report = _coverage_report().model_copy(
        update={"corpus": _corpus().model_copy(update={"corpus_sha256": "b" * 64})}
    )

    with pytest.raises(ValidationError, match="coverage_report must match"):
        RunManifest(
            run_id="run-002",
            created_at=datetime(2026, 6, 8, 1, 0, tzinfo=UTC),
            datagenome_version="0.1.0",
            corpus=_corpus(),
            embedder=_embedder(),
            selection=_selection(),
            coverage_report=incompatible_report,
        )


def test_manifest_roundtrip_preserves_contracts() -> None:
    manifest = _manifest()
    encoded = manifest.model_dump_json()

    decoded = RunManifest.model_validate_json(encoded)

    assert decoded == manifest
    assert decoded.to_jsonable() == manifest.to_jsonable()
