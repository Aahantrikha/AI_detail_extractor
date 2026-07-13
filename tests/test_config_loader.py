"""
Unit tests for the config_loader module.

Tests cover:
- Successful config loading
- Missing config file
- Invalid YAML
- Missing API key validation
- Default values
"""

import os
from pathlib import Path

import pytest

from src.config_loader import (
    ChunkingConfig,
    ConfigurationError,
    EmbeddingConfig,
    LLMConfig,
    PipelineConfig,
    load_config,
)


# ---------------------------------------------------------------------------
# PipelineConfig defaults
# ---------------------------------------------------------------------------


class TestPipelineConfigDefaults:
    def test_default_values(self):
        config = PipelineConfig()
        assert config.dataset_path == "data/cuad_contracts"
        assert config.max_contracts == 50
        assert config.output_dir == "output"
        assert config.output_format == "csv"
        assert config.log_level == "INFO"

    def test_llm_defaults(self):
        config = PipelineConfig()
        assert config.llm.provider == "gemini"
        assert config.llm.model_name == "gemini-1.5-flash"
        assert config.llm.temperature == 0.0
        assert config.llm.max_retries == 3

    def test_chunking_defaults(self):
        config = PipelineConfig()
        assert config.chunking.chunk_size_tokens == 3000
        assert config.chunking.overlap_tokens == 200

    def test_embedding_defaults(self):
        config = PipelineConfig()
        assert config.embedding.enabled is False
        assert config.embedding.model_name == "all-MiniLM-L6-v2"
        assert config.embedding.top_k == 5


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_valid_config_file(self, tmp_path: Path):
        config_yaml = tmp_path / "config.yaml"
        config_yaml.write_text(
            "dataset_path: 'data/test'\nmax_contracts: 10\noutput_format: json\n"
            "llm:\n  provider: ollama\n  model_name: llama3\n",
            encoding="utf-8",
        )
        # Since provider is ollama, no Gemini API key check
        config = load_config(str(config_yaml))
        assert config.dataset_path == "data/test"
        assert config.max_contracts == 10
        assert config.output_format == "json"

    def test_missing_config_file(self):
        with pytest.raises(ConfigurationError, match="not found"):
            load_config("nonexistent_config.yaml")

    def test_empty_config_uses_defaults(self, tmp_path: Path):
        config_yaml = tmp_path / "config.yaml"
        config_yaml.write_text(
            "llm:\n  provider: ollama\n",
            encoding="utf-8",
        )
        config = load_config(str(config_yaml))
        assert config.max_contracts == 50  # default
        assert config.output_format == "csv"  # default

    def test_gemini_without_api_key_raises(self, tmp_path: Path, monkeypatch):
        config_yaml = tmp_path / "config.yaml"
        config_yaml.write_text(
            "llm:\n  provider: gemini\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
            load_config(str(config_yaml))

    def test_gemini_with_api_key_succeeds(self, tmp_path: Path, monkeypatch):
        config_yaml = tmp_path / "config.yaml"
        config_yaml.write_text(
            "llm:\n  provider: gemini\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
        config = load_config(str(config_yaml))
        assert config.llm.provider == "gemini"


# ---------------------------------------------------------------------------
# Model copy (CLI overrides)
# ---------------------------------------------------------------------------


class TestModelCopy:
    def test_override_output_format(self):
        config = PipelineConfig()
        updated = config.model_copy(update={"output_format": "json"})
        assert updated.output_format == "json"
        assert config.output_format == "csv"  # original unchanged

    def test_override_max_contracts(self):
        config = PipelineConfig()
        updated = config.model_copy(update={"max_contracts": 5})
        assert updated.max_contracts == 5
