"""
config_loader.py
================
Loads and validates the pipeline's ``config.yaml`` file using PyYAML and
Pydantic v2 models.

Public API
----------
- ``ConfigurationError``   – raised for invalid or missing configuration.
- ``LLMConfig``            – Pydantic model for LLM-related settings.
- ``ChunkingConfig``       – Pydantic model for text-chunking settings.
- ``EmbeddingConfig``      – Pydantic model for semantic-search settings.
- ``PipelineConfig``       – Top-level Pydantic model for all pipeline settings.
- ``load_config(path)``    – Read *config.yaml*, validate, and return a
                             ``PipelineConfig`` instance.

Requirements satisfied: 6.1, 7.4
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConfigurationError(Exception):
    """Raised when the pipeline configuration is invalid or incomplete.

    Examples include a missing ``GEMINI_API_KEY`` environment variable when
    the primary LLM provider is ``"gemini"``, or a ``config.yaml`` file that
    fails Pydantic validation.
    """


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class LLMConfig(BaseModel):
    """Settings for the LLM client (primary provider and optional fallback).

    Attributes
    ----------
    provider:
        Primary LLM provider to use.  One of ``"gemini"``, ``"ollama"``, or
        ``"huggingface"``.
    model_name:
        Model identifier for the primary provider (e.g. ``"gemini-1.5-flash"``).
    fallback_provider:
        Secondary provider used when the primary is unavailable.  Set to
        ``None`` to disable the fallback entirely.
    fallback_model_name:
        Model identifier for the fallback provider.
    temperature:
        Sampling temperature.  ``0.0`` produces deterministic output.
    max_output_tokens:
        Maximum number of tokens the LLM may produce per request.
    timeout_s:
        Request timeout in seconds.  A ``TimeoutError`` is raised if the API
        does not respond within this window.
    max_retries:
        Maximum number of retry attempts after an HTTP 429 rate-limit error.
    backoff_s:
        Base back-off duration (in seconds) between retries.  Exponential
        jitter is applied on top of this value.
    few_shot_examples:
        Optional list of ``{"input": ..., "output": ...}`` dicts injected into
        the clause-extraction prompt to guide the model.
    """

    provider: Literal["gemini", "ollama", "huggingface"] = "gemini"
    model_name: str = "gemini-1.5-flash"
    fallback_provider: Literal["ollama", "huggingface"] | None = "ollama"
    fallback_model_name: str = "llama3"
    temperature: float = 0.0
    max_output_tokens: int = 2048
    timeout_s: int = 120
    max_retries: int = 3
    backoff_s: float = 60.0
    few_shot_examples: list[dict] = Field(default_factory=list)


class ChunkingConfig(BaseModel):
    """Settings that control how contract text is split into LLM-sized chunks.

    Attributes
    ----------
    chunk_size_tokens:
        Maximum number of tokens per chunk (measured with ``tiktoken``).
    overlap_tokens:
        Number of tokens shared between consecutive chunks to preserve
        cross-boundary context.  Must be strictly less than
        ``chunk_size_tokens``.
    """

    chunk_size_tokens: int = 3000
    overlap_tokens: int = 200


class EmbeddingConfig(BaseModel):
    """Settings for the optional semantic-search / embedding layer.

    Attributes
    ----------
    enabled:
        When ``False`` the ``EmbeddingEngine`` and ``SemanticSearchIndex``
        are skipped entirely.
    model_name:
        ``sentence-transformers`` model identifier used to produce embeddings.
    index_path:
        Directory path where the FAISS index and metadata JSON are persisted.
    top_k:
        Default number of nearest neighbours returned by a similarity search.
    min_similarity_threshold:
        Minimum cosine-similarity score (0–1) a clause must achieve to appear
        in search results.
    """

    enabled: bool = False
    model_name: str = "all-MiniLM-L6-v2"
    index_path: str = "output/semantic_index"
    top_k: int = 5
    min_similarity_threshold: float = 0.3


class PipelineConfig(BaseModel):
    """Top-level configuration model for the entire pipeline.

    All parameters are loaded from ``config.yaml`` and validated here.
    Nested sub-configurations (``chunking``, ``llm``, ``embedding``) each have
    their own model with sensible defaults so that omitting a section from the
    YAML file is always safe.

    Attributes
    ----------
    dataset_path:
        Path (relative or absolute) to the directory containing CUAD PDF files.
    max_contracts:
        Maximum number of contracts to process in a single pipeline run.
    output_dir:
        Directory where the output CSV or JSON file (and optional FAISS index)
        will be written.
    output_format:
        File format for the structured output — either ``"csv"`` or ``"json"``.
    chunking:
        Token-chunking configuration.
    llm:
        LLM provider and model configuration.
    embedding:
        Semantic-search / embedding configuration.
    log_level:
        Python logging level name (e.g. ``"INFO"``, ``"DEBUG"``, ``"WARNING"``).
    """

    dataset_path: str = "data/cuad_contracts"
    max_contracts: int = 50
    output_dir: str = "output"
    output_format: Literal["csv", "json"] = "csv"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    log_level: str = "INFO"


# ---------------------------------------------------------------------------
# Loader function
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> PipelineConfig:
    """Read *config.yaml*, validate its contents, and return a ``PipelineConfig``.

    The function performs three steps:

    1. **Read** – opens and parses the YAML file at *path* using PyYAML's
       safe loader.
    2. **Validate** – passes the parsed mapping to ``PipelineConfig`` for
       Pydantic v2 validation.  Any type mismatch or unknown field raises a
       ``ConfigurationError`` wrapping Pydantic's ``ValidationError``.
    3. **Credential check** – if ``config.llm.provider == "gemini"`` and the
       ``GEMINI_API_KEY`` environment variable is absent (or empty), raises a
       ``ConfigurationError`` with an actionable message.

    Parameters
    ----------
    path:
        Filesystem path to the ``config.yaml`` file.  Accepts both
        ``str`` and :class:`pathlib.Path`.

    Returns
    -------
    PipelineConfig
        A fully validated pipeline configuration object.

    Raises
    ------
    ConfigurationError
        If the YAML file cannot be read, if its contents fail Pydantic
        validation, or if the ``GEMINI_API_KEY`` environment variable is
        missing when the primary provider is ``"gemini"``.
    FileNotFoundError
        Re-raised as ``ConfigurationError`` when *path* does not exist.
    """
    path = Path(path)

    # Step 1 – read the YAML file.
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw: dict = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        raise ConfigurationError(
            f"Configuration file not found: '{path}'. "
            "Please create config.yaml (see the project README for a template)."
        )
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Failed to parse configuration file '{path}': {exc}"
        ) from exc

    # Step 2 – validate with Pydantic.
    try:
        config = PipelineConfig.model_validate(raw)
    except Exception as exc:  # pydantic.ValidationError
        raise ConfigurationError(
            f"Invalid configuration in '{path}': {exc}"
        ) from exc

    # Step 3 – credential check for the Gemini provider.
    if config.llm.provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "The LLM provider is set to 'gemini' but the GEMINI_API_KEY "
                "environment variable is not set or is empty. "
                "Export your Gemini API key before running the pipeline:\n"
                "  export GEMINI_API_KEY='your-key-here'  # Linux / macOS\n"
                "  $Env:GEMINI_API_KEY='your-key-here'    # PowerShell"
            )

    return config
