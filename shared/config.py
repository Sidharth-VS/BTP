from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_JUDGE_CONFIG_PATH = Path("coordinator/judge_config.yaml")


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> "AppSettings":
        path = Path(yaml_path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data: Dict[str, Any] = yaml.safe_load(f) or {}
        return cls(**data)


class RerankConfig(BaseModel):
    """Cross-encoder reranker settings (default: disabled)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    backend: Literal["sentence_transformers", "onnx"] = "sentence_transformers"
    device: str = "cpu"
    batch_size: int = Field(default=32, ge=1)
    max_length: int = Field(default=512, ge=16)
    max_candidates: int = Field(default=50, ge=1)
    normalization: Literal["sigmoid", "minmax"] = "sigmoid"
    timeout_s: float = Field(default=5.0, gt=0.0)
    local_files_only: bool = True
    cache_dir: Optional[str] = None


class IntegrityStageConfig(BaseModel):
    """Stage 0: text sanity and returned-vs-recomputed embedding check."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_embedding_cosine: float = Field(default=0.90, ge=-1.0, le=1.0)
    max_chars: int = Field(default=8000, ge=1)


class OutlierStageConfig(BaseModel):
    """Stage 1: per-node Welford z-score outlier detection against profile centroid."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    z_reject: float = Field(default=4.0, gt=0.0)
    z_flag: float = Field(default=2.5, gt=0.0)
    min_samples: int = Field(default=30, ge=2)

    @model_validator(mode="after")
    def _validate_z_thresholds(self) -> "OutlierStageConfig":
        if self.z_flag >= self.z_reject:
            raise ValueError(
                f"verifier.outlier.z_flag ({self.z_flag}) must be strictly less than "
                f"verifier.outlier.z_reject ({self.z_reject})"
            )
        return self


class RelevanceGateConfig(BaseModel):
    """Stage 2: three-band relevance gate over cross-encoder rerank scores."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    reject_below: float = Field(default=0.20, ge=0.0, le=1.0)
    accept_above: float = Field(default=0.80, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bands(self) -> "RelevanceGateConfig":
        if self.reject_below >= self.accept_above:
            raise ValueError(
                f"verifier.relevance_gate.reject_below ({self.reject_below}) must be "
                f"strictly less than accept_above ({self.accept_above})"
            )
        return self


class NLIStageConfig(BaseModel):
    """Stage 3: NLI contradiction/entailment check against accepted anchor chunks."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model: str = "cross-encoder/nli-deberta-v3-base"
    max_length: int = Field(default=384, ge=16)
    anchors: int = Field(default=3, ge=1)
    max_pairs: int = Field(default=60, ge=1)
    contradiction_reject: float = Field(default=0.80, ge=0.0, le=1.0)
    entailment_accept: float = Field(default=0.70, ge=0.0, le=1.0)
    timeout_s: float = Field(default=8.0, gt=0.0)
    local_files_only: bool = True
    cache_dir: Optional[str] = None


class VerifierConfig(BaseModel):
    """Cascaded verifier settings (default: disabled, fail-open)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    fail_open: bool = True
    node_stats_path: str = "workspace/coordinator/verifier_node_stats.json"
    integrity: IntegrityStageConfig = Field(default_factory=IntegrityStageConfig)
    outlier: OutlierStageConfig = Field(default_factory=OutlierStageConfig)
    relevance_gate: RelevanceGateConfig = Field(default_factory=RelevanceGateConfig)
    nli: NLIStageConfig = Field(default_factory=NLIStageConfig)


class RankingConfig(BaseModel):
    """Evidence ranking formula selection (default: legacy)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["legacy", "rerank"] = "legacy"


class TrustIntegrationConfig(BaseModel):
    """Optional TASR feedback hooks (default: disabled)."""

    model_config = ConfigDict(extra="forbid")

    verifier_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    rerank_as_relevance: bool = False


class JudgeConfig(BaseModel):
    """Top-level configuration for the cross-encoder reranker and cascaded verifier.

    Validates cross-section dependencies at startup so misconfigurations fail
    fast rather than degrading silently at query time.
    """

    model_config = ConfigDict(extra="forbid")

    rerank: RerankConfig = Field(default_factory=RerankConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    trust: TrustIntegrationConfig = Field(default_factory=TrustIntegrationConfig)

    @model_validator(mode="after")
    def _validate_cross_section_rules(self) -> "JudgeConfig":
        if (
            self.verifier.enabled
            and self.verifier.relevance_gate.enabled
            and not self.rerank.enabled
        ):
            raise ValueError(
                "Invalid judge config: verifier.relevance_gate.enabled is true while "
                "rerank.enabled is false. Either enable rerank or disable relevance_gate."
            )
        if self.ranking.mode == "rerank" and not self.rerank.enabled:
            raise ValueError(
                "Invalid judge config: ranking.mode is 'rerank' while "
                "rerank.enabled is false."
            )
        if self.trust.rerank_as_relevance and not self.rerank.enabled:
            raise ValueError(
                "Invalid judge config: trust.rerank_as_relevance is true while "
                "rerank.enabled is false."
            )
        if self.trust.verifier_weight > 0.0 and not self.verifier.enabled:
            raise ValueError(
                "Invalid judge config: trust.verifier_weight > 0 while "
                "verifier.enabled is false."
            )
        return self

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> "JudgeConfig":
        """Load and validate a JudgeConfig from a YAML file.

        Returns all-OFF defaults if the file does not exist (Ground Rule 2).
        """
        path = Path(yaml_path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data: Dict[str, Any] = yaml.safe_load(f) or {}
        return cls(**data)


def load_judge_config(yaml_path: Path | str | None = None) -> JudgeConfig:
    """Load JudgeConfig from explicit path, ``JUDGE_CONFIG`` env var, or default path."""
    resolved = yaml_path or os.getenv("JUDGE_CONFIG") or DEFAULT_JUDGE_CONFIG_PATH
    return JudgeConfig.from_yaml(resolved)

