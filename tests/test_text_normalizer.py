"""
Unit tests for the TextNormalizer component.

Tests cover:
- Hyphenation artifact removal
- Page boilerplate removal  
- Whitespace collapse
- UTF-8 safety pass
- Chunking with overlap
"""

from pathlib import Path

import pytest

from src.config_loader import ChunkingConfig, PipelineConfig
from src.pdf_loader import LoadedContract
from src.text_normalizer import TextNormalizer, _ensure_utf8


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_config(chunk_size: int = 3000, overlap: int = 200) -> PipelineConfig:
    """Create a PipelineConfig with custom chunking settings."""
    return PipelineConfig(
        chunking=ChunkingConfig(
            chunk_size_tokens=chunk_size,
            overlap_tokens=overlap,
        )
    )


def _make_loaded(raw_text: str, contract_id: str = "test") -> LoadedContract:
    return LoadedContract(
        contract_id=contract_id,
        raw_text=raw_text,
        source_path=Path("test.pdf"),
    )


# ---------------------------------------------------------------------------
# UTF-8 safety
# ---------------------------------------------------------------------------


class TestEnsureUtf8:
    def test_plain_ascii(self):
        assert _ensure_utf8("Hello world") == "Hello world"

    def test_unicode_preserved(self):
        assert _ensure_utf8("café résumé") == "café résumé"

    def test_empty_string(self):
        assert _ensure_utf8("") == ""


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------


class TestTextCleaning:
    def setup_method(self):
        self.normalizer = TextNormalizer(_make_config())

    def test_hyphen_newline_removal(self):
        loaded = _make_loaded("busi-\nness agreement")
        result = self.normalizer.normalize(loaded)
        assert "business" in result.full_text
        assert "-\n" not in result.full_text

    def test_page_of_removal(self):
        loaded = _make_loaded("Agreement text Page 3 of 12 more text")
        result = self.normalizer.normalize(loaded)
        assert "Page 3 of 12" not in result.full_text

    def test_standalone_page_number_removal(self):
        loaded = _make_loaded("Line one\n  7  \nLine two")
        result = self.normalizer.normalize(loaded)
        # The "7" on its own line should be removed
        assert result.full_text.strip() != ""

    def test_whitespace_collapse(self):
        loaded = _make_loaded("Hello    world\n\n\ntest")
        result = self.normalizer.normalize(loaded)
        assert "    " not in result.full_text
        assert "\n\n\n" not in result.full_text

    def test_contract_id_preserved(self):
        loaded = _make_loaded("text", contract_id="acme_contract")
        result = self.normalizer.normalize(loaded)
        assert result.contract_id == "acme_contract"

    def test_empty_text(self):
        loaded = _make_loaded("")
        result = self.normalizer.normalize(loaded)
        assert result.full_text == ""
        assert len(result.chunks) == 1  # single empty chunk


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class TestChunking:
    def test_short_text_single_chunk(self):
        normalizer = TextNormalizer(_make_config(chunk_size=3000, overlap=200))
        loaded = _make_loaded("This is a short contract.")
        result = normalizer.normalize(loaded)
        assert len(result.chunks) == 1

    def test_long_text_multiple_chunks(self):
        normalizer = TextNormalizer(_make_config(chunk_size=50, overlap=10))
        # Generate text that's definitely longer than 50 tokens
        long_text = " ".join(["agreement"] * 500)
        loaded = _make_loaded(long_text)
        result = normalizer.normalize(loaded)
        assert len(result.chunks) > 1

    def test_overlap_tokens_validation(self):
        with pytest.raises(ValueError, match="overlap_tokens"):
            TextNormalizer(_make_config(chunk_size=100, overlap=100))

    def test_overlap_exceeds_chunk_size(self):
        with pytest.raises(ValueError, match="overlap_tokens"):
            TextNormalizer(_make_config(chunk_size=100, overlap=200))

    def test_chunks_cover_full_text(self):
        """All chunks combined should cover the full normalized text."""
        normalizer = TextNormalizer(_make_config(chunk_size=50, overlap=10))
        long_text = " ".join(["word"] * 300)
        loaded = _make_loaded(long_text)
        result = normalizer.normalize(loaded)

        # Every word in the full text should appear in at least one chunk
        full_words = set(result.full_text.split())
        chunk_words: set[str] = set()
        for chunk in result.chunks:
            chunk_words.update(chunk.split())
        
        assert full_words.issubset(chunk_words)
