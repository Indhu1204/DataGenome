"""Typed foundation contracts for DataGenome.

This module defines the Layer 0 models that other DataGenome layers use to
describe corpus identity, embedding identity, cluster coverage, gap regions,
selection policy, and reproducible run metadata.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _StrictModel(BaseModel):
    """Base model that makes all foundation contracts strict and immutable."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, validate_assignment=True
    )


class EmbedderFingerprint(_StrictModel):
    """Stable identity for an embedding model and its vector-space contract.

    The fingerprint captures every property that must match for embeddings to be
    comparable without recomputation. DataGenome treats mismatched embedder
    fingerprints as incompatible because vector dimensionality, normalization,
    pooling, or model revision changes can alter geometry.
    """

    provider: str = Field(..., min_length=1, description="Embedding provider or runtime.")
    model_name: str = Field(..., min_length=1, description="Provider model identifier.")
    model_revision: str = Field(..., min_length=1, description="Exact model revision or digest.")
    embedding_dimension: int = Field(..., gt=0, description="Positive embedding vector length.")
    pooling: Literal["mean", "cls", "max", "weighted_mean"] = Field(
        ..., description="Pooling strategy used to produce sentence embeddings."
    )
    normalized: bool = Field(..., description="Whether vectors are L2-normalized.")
    distance_metric: Literal["cosine", "dot", "euclidean"] = Field(
        ..., description="Distance metric expected for downstream comparisons."
    )

    def is_compatible_with(self, other: EmbedderFingerprint) -> bool:
        """Return whether two embedder fingerprints share the same vector contract."""

        return self == other

    def is_compatible(self, other: EmbedderFingerprint) -> bool:
        """Return whether another embedder fingerprint can reuse cached embeddings."""

        return self.is_compatible_with(other)


class CorpusFingerprint(_StrictModel):
    """Stable identity and shape metadata for a source corpus.

    A corpus fingerprint records the deterministic corpus hash, document count,
    source path, and timestamp for the corpus hashing operation. The corpus hash
    is derived from individually hashed documents sorted lexicographically,
    making it stable regardless of input document order.
    """

    corpus_sha256: str = Field(
        ..., min_length=64, max_length=64, description="SHA-256 digest of sorted document hashes."
    )
    n_docs: int = Field(..., ge=0, description="Number of documents in the corpus.")
    source_path: str = Field(
        ..., min_length=1, description="Source path associated with the corpus."
    )
    computed_at: datetime = Field(..., description="Timezone-aware fingerprint timestamp.")

    @field_validator("computed_at")
    @classmethod
    def _computed_at_must_be_timezone_aware(cls, value: datetime) -> datetime:
        """Require timezone-aware corpus fingerprint timestamps."""

        if value.tzinfo is None or value.utcoffset() is None:
            msg = "computed_at must be timezone-aware"
            raise ValueError(msg)
        return value

    def is_compatible_with(self, other: CorpusFingerprint) -> bool:
        """Return whether two corpus fingerprints describe the same corpus state."""

        return self == other

    def is_compatible(self, other: CorpusFingerprint) -> bool:
        """Return whether another corpus fingerprint describes the same source state."""

        return self.is_compatible_with(other)


class ClusterSummary(_StrictModel):
    """Aggregate coverage statistics for one discovered semantic cluster.

    Cluster summaries are compact records used by reporting and selection logic.
    The model stores the cluster's size, centroid position, coverage ratio, and
    representative document identifiers without carrying full embeddings or
    source documents.
    """

    cluster_id: str = Field(..., min_length=1, description="Stable cluster identifier.")
    size: int = Field(..., gt=0, description="Number of corpus items assigned to the cluster.")
    centroid: tuple[float, ...] = Field(..., min_length=1, description="Cluster centroid vector.")
    coverage_score: float = Field(..., ge=0.0, le=1.0, description="Coverage score in [0, 1].")
    representative_ids: tuple[str, ...] = Field(
        default_factory=tuple, description="Representative document identifiers."
    )

    @field_validator("representative_ids")
    @classmethod
    def _representative_ids_must_be_non_empty_strings(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Validate representative identifiers when provided."""

        if any(identifier == "" for identifier in value):
            msg = "representative_ids cannot contain empty strings"
            raise ValueError(msg)
        return value


class GapRegion(_StrictModel):
    """Description of an uncovered or weakly covered region in embedding space.

    Gap regions identify semantic neighborhoods where coverage is insufficient.
    They include a centroid, severity score, nearest clusters, and the number of
    desired examples needed to close the gap.
    """

    gap_id: str = Field(..., min_length=1, description="Stable gap identifier.")
    centroid: tuple[float, ...] = Field(..., min_length=1, description="Gap centroid vector.")
    severity: float = Field(..., ge=0.0, le=1.0, description="Gap severity in [0, 1].")
    nearest_cluster_ids: tuple[str, ...] = Field(
        default_factory=tuple, description="Nearest covered cluster identifiers."
    )
    required_examples: int = Field(..., ge=1, description="Examples needed to cover the gap.")

    @field_validator("nearest_cluster_ids")
    @classmethod
    def _nearest_cluster_ids_must_be_non_empty_strings(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Validate nearest-cluster identifiers when provided."""

        if any(identifier == "" for identifier in value):
            msg = "nearest_cluster_ids cannot contain empty strings"
            raise ValueError(msg)
        return value


class CoverageReport(_StrictModel):
    """Complete coverage report for a corpus under one embedder contract.

    The report binds corpus and embedder fingerprints to cluster summaries and
    gap regions. It is the primary compatibility boundary for later selection
    and evaluation stages.
    """

    corpus: CorpusFingerprint = Field(..., description="Corpus state covered by this report.")
    embedder: EmbedderFingerprint = Field(..., description="Embedder used to build the report.")
    generated_at: datetime = Field(..., description="Timezone-aware report creation timestamp.")
    clusters: tuple[ClusterSummary, ...] = Field(
        default_factory=tuple, description="Discovered cluster summaries."
    )
    gaps: tuple[GapRegion, ...] = Field(default_factory=tuple, description="Detected gap regions.")
    overall_coverage: float = Field(..., ge=0.0, le=1.0, description="Overall coverage in [0, 1].")

    @field_validator("generated_at")
    @classmethod
    def _generated_at_must_be_timezone_aware(cls, value: datetime) -> datetime:
        """Require timezone-aware report timestamps."""

        if value.tzinfo is None or value.utcoffset() is None:
            msg = "generated_at must be timezone-aware"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _centroid_dimensions_must_match_embedder(self) -> CoverageReport:
        """Ensure every centroid matches the embedding dimension."""

        expected_dimension = self.embedder.embedding_dimension
        for cluster in self.clusters:
            if len(cluster.centroid) != expected_dimension:
                msg = (
                    f"cluster {cluster.cluster_id!r} centroid dimension "
                    f"{len(cluster.centroid)} does not match embedder dimension "
                    f"{expected_dimension}"
                )
                raise ValueError(msg)
        for gap in self.gaps:
            if len(gap.centroid) != expected_dimension:
                msg = (
                    f"gap {gap.gap_id!r} centroid dimension "
                    f"{len(gap.centroid)} does not match embedder dimension {expected_dimension}"
                )
                raise ValueError(msg)
        return self

    def is_compatible_with(
        self,
        *,
        corpus: CorpusFingerprint,
        embedder: EmbedderFingerprint,
    ) -> bool:
        """Return whether this report matches the provided corpus and embedder."""

        return self.corpus.is_compatible_with(corpus) and self.embedder.is_compatible_with(embedder)


class SelectionConfig(_StrictModel):
    """Configuration for selecting examples from coverage reports.

    Selection configuration is intentionally serializable and deterministic. It
    records limits, gap weighting, deduplication behavior, and a random seed so
    repeated runs can be reproduced from a run manifest.
    """

    target_examples: int = Field(..., ge=1, description="Total examples to select.")
    min_per_gap: int = Field(..., ge=0, description="Minimum examples selected per gap.")
    max_per_cluster: int = Field(..., ge=1, description="Maximum examples selected per cluster.")
    gap_weight: float = Field(..., ge=0.0, le=1.0, description="Selection weight assigned to gaps.")
    diversity_weight: float = Field(
        ..., ge=0.0, le=1.0, description="Selection weight assigned to diversity."
    )
    random_seed: int = Field(..., ge=0, description="Deterministic random seed.")
    deduplicate: bool = Field(..., description="Whether duplicate candidate ids are removed.")

    @model_validator(mode="after")
    def _selection_limits_must_be_consistent(self) -> SelectionConfig:
        """Ensure lower selection limits do not exceed upper selection limits."""

        if self.min_per_gap > self.target_examples:
            msg = "min_per_gap cannot exceed target_examples"
            raise ValueError(msg)
        if self.max_per_cluster > self.target_examples:
            msg = "max_per_cluster cannot exceed target_examples"
            raise ValueError(msg)
        return self


class RunManifest(_StrictModel):
    """Reproducible manifest for a DataGenome coverage and selection run.

    The manifest binds run identity, timestamps, corpus and embedder
    fingerprints, selection configuration, the resulting coverage report, and
    implementation version metadata. It is designed for roundtrip JSON storage
    and compatibility checks before reuse.
    """

    run_id: str = Field(..., min_length=1, description="Stable run identifier.")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timezone-aware manifest creation timestamp.",
    )
    datagenome_version: str = Field(..., min_length=1, description="DataGenome version.")
    corpus: CorpusFingerprint = Field(..., description="Corpus fingerprint for this run.")
    embedder: EmbedderFingerprint = Field(..., description="Embedder fingerprint for this run.")
    selection: SelectionConfig = Field(..., description="Selection policy for this run.")
    coverage_report: CoverageReport = Field(..., description="Coverage report used by this run.")
    metadata: dict[str, str | int | float | bool] = Field(
        default_factory=dict, description="Primitive manifest metadata."
    )

    @field_validator("created_at")
    @classmethod
    def _created_at_must_be_timezone_aware(cls, value: datetime) -> datetime:
        """Require timezone-aware manifest timestamps."""

        if value.tzinfo is None or value.utcoffset() is None:
            msg = "created_at must be timezone-aware"
            raise ValueError(msg)
        return value

    @field_validator("metadata")
    @classmethod
    def _metadata_keys_must_be_non_empty(cls, value: dict[str, str | int | float | bool]) -> dict[
        str, str | int | float | bool
    ]:
        """Validate metadata keys for stable JSON roundtrips."""

        if any(key == "" for key in value):
            msg = "metadata keys cannot be empty"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _coverage_report_must_match_manifest_fingerprints(self) -> RunManifest:
        """Ensure embedded coverage report matches manifest fingerprints."""

        if not self.coverage_report.is_compatible_with(corpus=self.corpus, embedder=self.embedder):
            msg = "coverage_report must match manifest corpus and embedder fingerprints"
            raise ValueError(msg)
        return self

    def to_jsonable(self) -> dict[str, Any]:
        """Return a JSON-compatible manifest dictionary."""

        return self.model_dump(mode="json")
