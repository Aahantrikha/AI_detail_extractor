"""
Unit tests for prompt template modules.

Tests cover:
- Clause extraction prompt construction (with and without few-shot)
- Summarization prompt construction
- Retry prompt includes word count
- Word count helpers
"""

import pytest

from src.prompts.clause_extraction import (
    CLAUSE_RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    build_clause_extraction_prompt,
)
from src.prompts.summarization import (
    build_retry_summarization_prompt,
    build_summarization_prompt,
    count_words,
    is_valid_summary,
)


# ---------------------------------------------------------------------------
# Clause Extraction Prompts
# ---------------------------------------------------------------------------


class TestClauseExtractionPrompt:
    def test_contains_system_prompt(self):
        prompt = build_clause_extraction_prompt(
            chunk_text="Sample text.", few_shot_examples=[]
        )
        assert SYSTEM_PROMPT in prompt

    def test_contains_contract_text_markers(self):
        prompt = build_clause_extraction_prompt(
            chunk_text="Sample text.", few_shot_examples=[]
        )
        assert "[CONTRACT TEXT]" in prompt
        assert "[END CONTRACT TEXT]" in prompt
        assert "Sample text." in prompt

    def test_no_examples_block_when_empty(self):
        prompt = build_clause_extraction_prompt(
            chunk_text="text", few_shot_examples=[]
        )
        assert "Examples:" not in prompt

    def test_few_shot_examples_included(self):
        examples = [
            {
                "input": "Termination on 30 days notice.",
                "output": '{"termination_clause": "Termination on 30 days notice."}',
            }
        ]
        prompt = build_clause_extraction_prompt(
            chunk_text="text", few_shot_examples=examples
        )
        assert "Examples:" in prompt
        assert "Termination on 30 days notice." in prompt
        assert "[EXAMPLE CONTRACT TEXT]" in prompt
        assert "[EXAMPLE EXTRACTION]" in prompt

    def test_response_schema_structure(self):
        assert CLAUSE_RESPONSE_SCHEMA["type"] == "object"
        props = CLAUSE_RESPONSE_SCHEMA["properties"]
        assert "termination_clause" in props
        assert "confidentiality_clause" in props
        assert "liability_clause" in props
        required = CLAUSE_RESPONSE_SCHEMA["required"]
        assert len(required) == 3


# ---------------------------------------------------------------------------
# Summarization Prompts
# ---------------------------------------------------------------------------


class TestSummarizationPrompt:
    def test_initial_prompt_structure(self):
        prompt = build_summarization_prompt("Contract text here.")
        assert "legal document analyst" in prompt.lower() or "summarize" in prompt.lower()
        assert "[CONTRACT TEXT]" in prompt
        assert "[END CONTRACT TEXT]" in prompt
        assert "Contract text here." in prompt

    def test_retry_prompt_includes_word_count(self):
        prompt = build_retry_summarization_prompt("Contract text.", word_count=85)
        assert "85" in prompt
        assert "100" in prompt and "150" in prompt
        assert "IMPORTANT" in prompt

    def test_retry_prompt_preserves_original_context(self):
        prompt = build_retry_summarization_prompt("Original text.", word_count=200)
        assert "Original text." in prompt


# ---------------------------------------------------------------------------
# Word Count Helpers
# ---------------------------------------------------------------------------


class TestWordCount:
    def test_count_words_basic(self):
        assert count_words("Hello world") == 2

    def test_count_words_empty(self):
        assert count_words("") == 0

    def test_count_words_whitespace_only(self):
        assert count_words("   ") == 0

    def test_count_words_multiline(self):
        assert count_words("One\ntwo\nthree") == 3


class TestIsValidSummary:
    def test_exactly_100_words(self):
        text = " ".join(["word"] * 100)
        assert is_valid_summary(text) is True

    def test_exactly_150_words(self):
        text = " ".join(["word"] * 150)
        assert is_valid_summary(text) is True

    def test_99_words_invalid(self):
        text = " ".join(["word"] * 99)
        assert is_valid_summary(text) is False

    def test_151_words_invalid(self):
        text = " ".join(["word"] * 151)
        assert is_valid_summary(text) is False

    def test_125_words_valid(self):
        text = " ".join(["word"] * 125)
        assert is_valid_summary(text) is True
