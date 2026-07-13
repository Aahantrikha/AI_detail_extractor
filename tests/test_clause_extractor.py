"""
Unit tests for the ClauseExtractor component.

Tests cover:
- JSON response parsing (valid, invalid, missing keys)
- Chunk aggregation (longest-candidate strategy)
- Graceful fallback on LLM errors
"""

from unittest.mock import MagicMock

import pytest

from src.clause_extractor import ClauseExtractor, ExtractedClauses
from src.config_loader import PipelineConfig
from src.text_normalizer import NormalizedContract


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_config() -> PipelineConfig:
    return PipelineConfig()


def _make_normalized(
    chunks: list[str], contract_id: str = "test_contract"
) -> NormalizedContract:
    return NormalizedContract(
        contract_id=contract_id,
        full_text=" ".join(chunks),
        chunks=chunks,
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


class TestResponseParsing:
    def test_valid_json_response(self):
        """All three fields present and non-empty."""
        llm = MagicMock()
        llm.generate.return_value = (
            '{"termination_clause": "30 days notice", '
            '"confidentiality_clause": "Must keep secret", '
            '"liability_clause": "Capped at $1M"}'
        )
        extractor = ClauseExtractor(_make_config(), llm)

        normalized = _make_normalized(["chunk text"])
        result = extractor.extract(normalized)

        assert result.termination_clause == "30 days notice"
        assert result.confidentiality_clause == "Must keep secret"
        assert result.liability_clause == "Capped at $1M"

    def test_empty_fields_in_response(self):
        """Fields present but empty → should remain empty strings."""
        llm = MagicMock()
        llm.generate.return_value = (
            '{"termination_clause": "", '
            '"confidentiality_clause": "", '
            '"liability_clause": ""}'
        )
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(_make_normalized(["chunk"]))
        assert result.termination_clause == ""
        assert result.confidentiality_clause == ""
        assert result.liability_clause == ""

    def test_invalid_json_response(self):
        """Non-JSON response → all fields should fall back to empty."""
        llm = MagicMock()
        llm.generate.return_value = "this is not valid json"
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(_make_normalized(["chunk"]))
        assert result.termination_clause == ""
        assert result.confidentiality_clause == ""
        assert result.liability_clause == ""

    def test_missing_keys_in_response(self):
        """JSON response missing some keys → missing ones default to empty."""
        llm = MagicMock()
        llm.generate.return_value = '{"termination_clause": "30 days notice"}'
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(_make_normalized(["chunk"]))
        assert result.termination_clause == "30 days notice"
        assert result.confidentiality_clause == ""
        assert result.liability_clause == ""


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_longest_candidate_wins(self):
        """When multiple chunks provide a clause, the longest wins."""
        llm = MagicMock()
        # Chunk 1 returns short termination, chunk 2 returns longer one
        llm.generate.side_effect = [
            '{"termination_clause": "short", "confidentiality_clause": "", "liability_clause": ""}',
            '{"termination_clause": "this is a much longer termination clause", "confidentiality_clause": "secret", "liability_clause": ""}',
        ]
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(_make_normalized(["chunk1", "chunk2"]))
        assert result.termination_clause == "this is a much longer termination clause"
        assert result.confidentiality_clause == "secret"

    def test_all_empty_across_chunks(self):
        """When all chunks return empty for a field, final value is empty."""
        llm = MagicMock()
        llm.generate.side_effect = [
            '{"termination_clause": "", "confidentiality_clause": "", "liability_clause": ""}',
            '{"termination_clause": "", "confidentiality_clause": "", "liability_clause": ""}',
        ]
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(_make_normalized(["c1", "c2"]))
        assert result.termination_clause == ""


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_llm_exception_falls_back_to_empty(self):
        """If the LLM call raises an exception, chunk falls back to empty."""
        llm = MagicMock()
        llm.generate.side_effect = TimeoutError("LLM timed out")
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(_make_normalized(["chunk"]))
        assert result.termination_clause == ""
        assert result.confidentiality_clause == ""
        assert result.liability_clause == ""

    def test_contract_id_propagated(self):
        llm = MagicMock()
        llm.generate.return_value = (
            '{"termination_clause": "x", "confidentiality_clause": "", "liability_clause": ""}'
        )
        extractor = ClauseExtractor(_make_config(), llm)

        result = extractor.extract(
            _make_normalized(["chunk"], contract_id="my_contract")
        )
        assert result.contract_id == "my_contract"
