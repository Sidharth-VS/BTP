"""Unit tests for JudgeConfig defaults, YAML loading, and startup validation."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from shared.config import JudgeConfig, load_judge_config


def test_default_config_has_all_features_off() -> None:
    cfg = JudgeConfig()

    assert cfg.rerank.enabled is False
    assert cfg.rerank.local_files_only is True
    assert cfg.verifier.enabled is False
    assert cfg.verifier.fail_open is True
    assert cfg.verifier.nli.enabled is False
    assert cfg.verifier.nli.local_files_only is True
    assert cfg.ranking.mode == "legacy"
    assert cfg.trust.verifier_weight == 0.0
    assert cfg.trust.rerank_as_relevance is False


def test_repository_judge_config_yaml_loads_cleanly() -> None:
    cfg = load_judge_config(Path("coordinator/judge_config.yaml"))
    assert cfg.rerank.enabled is False
    assert cfg.verifier.enabled is False
    assert cfg.ranking.mode == "legacy"


def test_missing_yaml_falls_back_to_all_off_defaults(tmp_path: Path) -> None:
    cfg = JudgeConfig.from_yaml(tmp_path / "does_not_exist.yaml")
    assert cfg == JudgeConfig()


def test_env_var_overrides_config_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom_judge.yaml"
    custom.write_text(
        yaml.safe_dump({"rerank": {"enabled": True, "max_candidates": 25}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("JUDGE_CONFIG", str(custom))

    cfg = load_judge_config()
    assert cfg.rerank.enabled is True
    assert cfg.rerank.max_candidates == 25
    assert cfg.verifier.enabled is False


def test_verifier_with_relevance_gate_requires_rerank() -> None:
    with pytest.raises(ValidationError, match="relevance_gate.enabled"):
        JudgeConfig(
            rerank={"enabled": False},
            verifier={"enabled": True, "relevance_gate": {"enabled": True}},
        )


def test_verifier_without_relevance_gate_allows_rerank_off() -> None:
    cfg = JudgeConfig(
        rerank={"enabled": False},
        verifier={"enabled": True, "relevance_gate": {"enabled": False}},
    )
    assert cfg.verifier.enabled is True
    assert cfg.rerank.enabled is False


def test_ranking_mode_rerank_requires_rerank_enabled() -> None:
    with pytest.raises(ValidationError, match="ranking.mode"):
        JudgeConfig(
            rerank={"enabled": False},
            ranking={"mode": "rerank"},
        )


def test_rerank_as_relevance_requires_rerank_enabled() -> None:
    with pytest.raises(ValidationError, match="rerank_as_relevance"):
        JudgeConfig(
            rerank={"enabled": False},
            trust={"rerank_as_relevance": True},
        )


def test_verifier_weight_requires_verifier_enabled() -> None:
    with pytest.raises(ValidationError, match="verifier_weight"):
        JudgeConfig(
            verifier={"enabled": False},
            trust={"verifier_weight": 0.25},
        )


def test_threshold_ordering_validation() -> None:
    with pytest.raises(ValidationError, match="reject_below"):
        JudgeConfig(
            verifier={"relevance_gate": {"reject_below": 0.85, "accept_above": 0.80}}
        )
    with pytest.raises(ValidationError, match="z_flag"):
        JudgeConfig(verifier={"outlier": {"z_flag": 4.0, "z_reject": 4.0}})


def test_unknown_config_key_fails_fast() -> None:
    with pytest.raises(ValidationError):
        JudgeConfig(rerank={"enabled": False, "typo_key": 123})


        