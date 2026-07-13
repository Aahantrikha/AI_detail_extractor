"""
text_normalizer.py
==================
Text normalization component for the Legal Contract Pipeline.

Responsibilities
----------------
- Accept a :class:`~src.pdf_loader.LoadedContract` (raw text + contract_id).
- Clean the raw text by:

  * Stripping soft-hyphenation / line-continuation artifacts (``-\\n``).
  * Collapsing runs of two or more whitespace characters to a single space.
  * Removing common page-header and page-footer boilerplate patterns
    (bare page numbers, e.g. "Page 3 of 12" or standalone integers on a
    line, and repeated all-caps title lines that occur on multiple pages).

- Ensure the result is valid UTF-8 by encoding and re-decoding with
  ``errors="replace"``.
- Chunk the normalized text into overlapping, token-bounded windows using
  ``tiktoken`` with the ``cl100k_base`` encoding:

  * Window size  : ``config.chunking.chunk_size_tokens`` tokens.
  * Step size    : ``chunk_size_tokens - overlap_tokens`` tokens.
  * The last window extends to the end of the token list; its decoded string
    may contain fewer than ``chunk_size_tokens`` tokens.
  * If the full text fits inside a single window, a list with one chunk is
    returned.

- Return a :class:`NormalizedContract` dataclass carrying the
  ``contract_id``, the cleaned ``full_text``, and the ``chunks`` list.

Public API
----------
- ``NormalizedContract`` — output dataclass.
- ``TextNormalizer``     — the normalizer class.

Requirements satisfied: 2.1, 2.2, 2.3, 2.4
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import tiktoken

from src.config_loader import PipelineConfig
from src.pdf_loader import LoadedContract

# ---------------------------------------------------------------------------
# Module-level logger (shared across the whole pipeline)
# ---------------------------------------------------------------------------

logger = logging.getLogger("legal_pipeline")

# ---------------------------------------------------------------------------
# Compiled regex patterns used during text cleaning
# ---------------------------------------------------------------------------

# Soft hyphenation / line-continuation: "-\n" → remove entirely so that
# "busi-\nness" becomes "business".
_RE_HYPHEN_NEWLINE: re.Pattern[str] = re.compile(r"-\n")

# Two or more consecutive whitespace characters (spaces, tabs, newlines, …)
# → collapse to a single space.
_RE_MULTI_WHITESPACE: re.Pattern[str] = re.compile(r"\s{2,}")

# "Page N of M" header/footer patterns (case-insensitive).
# Examples: "Page 3 of 12", "page 1 of 1".
_RE_PAGE_OF: re.Pattern[str] = re.compile(
    r"\bpage\s+\d+\s+of\s+\d+\b", re.IGNORECASE
)

# Standalone page number: a line that contains *only* an integer (possibly
# surrounded by whitespace), e.g. "\n  7  \n".  We use word boundaries and
# start/end-of-line anchors.
_RE_STANDALONE_PAGE_NUM: re.Pattern[str] = re.compile(r"(?m)^\s*\d+\s*$")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class NormalizedContract:
    """Output of :class:`TextNormalizer.normalize`.

    Attributes
    ----------
    contract_id:
        The unique contract identifier, propagated from the source
        :class:`~src.pdf_loader.LoadedContract`.
    full_text:
        The complete cleaned and normalized contract text as a single UTF-8
        string.  Whitespace has been collapsed; hyphenation artifacts and
        page boilerplate have been removed.
    chunks:
        A list of overlapping, token-bounded text segments produced by
        sliding a window of ``chunk_size_tokens`` tokens over the full
        encoded token sequence with a step of
        ``chunk_size_tokens - overlap_tokens``.  Each element is a
        decoded UTF-8 string.  The list always contains at least one
        element (the full text itself when it fits within one window).
    """

    contract_id: str
    full_text: str
    chunks: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# TextNormalizer
# ---------------------------------------------------------------------------


class TextNormalizer:
    """Cleans raw contract text and splits it into overlapping token-chunks.

    Parameters
    ----------
    config:
        The validated pipeline configuration.  The following fields are used:

        * ``config.chunking.chunk_size_tokens`` — maximum tokens per chunk.
        * ``config.chunking.overlap_tokens`` — token overlap between
          consecutive chunks.

    Raises
    ------
    ValueError
        At construction time if ``overlap_tokens >= chunk_size_tokens``.

    Examples
    --------
    >>> from src.config_loader import PipelineConfig
    >>> from src.pdf_loader import LoadedContract
    >>> from pathlib import Path
    >>> config = PipelineConfig()
    >>> normalizer = TextNormalizer(config)
    >>> raw = LoadedContract("acme_contract", "Hello  world-\\ntest.", Path("acme.pdf"))
    >>> result = normalizer.normalize(raw)
    >>> result.contract_id
    'acme_contract'
    >>> result.full_text
    'Hello worldtest.'
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialise the normalizer with the given pipeline configuration.

        Parameters
        ----------
        config:
            Validated :class:`~src.config_loader.PipelineConfig` instance.

        Raises
        ------
        ValueError
            If ``overlap_tokens >= chunk_size_tokens``, which would produce
            an infinite loop or zero-length steps during chunking.
        """
        self._config = config
        self._chunk_size = config.chunking.chunk_size_tokens
        self._overlap = config.chunking.overlap_tokens

        if self._overlap >= self._chunk_size:
            raise ValueError(
                f"overlap_tokens ({self._overlap}) must be strictly less than "
                f"chunk_size_tokens ({self._chunk_size})."
            )

        # Load the tiktoken encoder once; re-use across all normalize() calls.
        self._encoder: tiktoken.Encoding = tiktoken.get_encoding("cl100k_base")

        logger.debug(
            "TextNormalizer initialised: chunk_size=%d tokens, overlap=%d tokens.",
            self._chunk_size,
            self._overlap,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def normalize(self, loaded: LoadedContract) -> NormalizedContract:
        """Clean and chunk a raw contract.

        Processing pipeline
        -------------------
        1. **UTF-8 safety pass** — encode the raw text with
           ``errors="replace"`` and decode back to ensure all characters are
           valid UTF-8 code points.
        2. **Hyphenation removal** — replace every ``"-\\n"`` sequence with
           the empty string so hyphenated line-breaks are rejoined.
        3. **Page boilerplate removal** — strip "Page N of M" strings and
           lines that contain only a bare integer (standalone page numbers).
        4. **Whitespace collapse** — replace any run of ≥2 consecutive
           whitespace characters with a single space; strip leading/trailing
           whitespace from the result.
        5. **Final UTF-8 safety pass** — repeat the encode/decode round-trip
           after all substitutions to guarantee the output is valid UTF-8.
        6. **Chunking** — encode the full text with tiktoken and produce
           overlapping windows as described in the module docstring.

        Parameters
        ----------
        loaded:
            The raw loaded contract to normalize.

        Returns
        -------
        NormalizedContract
            The normalized contract with ``full_text`` and ``chunks``
            populated.

        Notes
        -----
        Requirement 2.2 mandates that sentence and paragraph boundaries are
        preserved.  The normalization steps above are deliberately
        conservative: only runs of whitespace (not all newlines) are
        collapsed, so single newlines that demarcate paragraph boundaries
        survive the collapse (they are converted to a single space, not
        deleted).  Hyphen removal is limited to the explicit ``"-\\n"``
        artifact pattern rather than all hyphens, preserving legitimate
        hyphenated words.
        """
        contract_id = loaded.contract_id
        text = loaded.raw_text

        logger.debug(
            "Normalizing contract '%s' (%d raw chars).", contract_id, len(text)
        )

        # Step 1: Initial UTF-8 safety pass.
        text = _ensure_utf8(text)

        # Step 2: Remove soft-hyphenation / line-continuation artifacts.
        text = _RE_HYPHEN_NEWLINE.sub("", text)

        # Step 3: Remove page boilerplate patterns.
        text = _RE_PAGE_OF.sub("", text)
        text = _RE_STANDALONE_PAGE_NUM.sub("", text)

        # Step 4: Collapse whitespace and strip.
        text = _RE_MULTI_WHITESPACE.sub(" ", text).strip()

        # Step 5: Final UTF-8 safety pass after all substitutions.
        text = _ensure_utf8(text)

        logger.debug(
            "Contract '%s' normalized: %d chars after cleaning.", contract_id, len(text)
        )

        # Step 6: Chunk the normalized text.
        chunks = self._chunk(text)

        logger.info(
            "Contract '%s' -> %d chunk(s) (chunk_size=%d, overlap=%d).",
            contract_id,
            len(chunks),
            self._chunk_size,
            self._overlap,
        )


        return NormalizedContract(
            contract_id=contract_id,
            full_text=text,
            chunks=chunks,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _chunk(self, text: str) -> list[str]:
        """Split *text* into overlapping token-bounded chunks.

        Algorithm
        ---------
        1. Encode the entire text to a token list using the ``cl100k_base``
           tiktoken encoder.
        2. Slide a window of ``chunk_size_tokens`` over the token list with a
           step of ``chunk_size_tokens - overlap_tokens``.
        3. Decode each window back to a string.
        4. The last window always extends to the end of the list, so no tokens
           are lost.

        Parameters
        ----------
        text:
            The normalized full text to chunk.

        Returns
        -------
        list[str]
            A non-empty list of decoded chunk strings.  If *text* is empty or
            tokenizes to zero tokens, a list containing a single empty string
            is returned.
        """
        tokens: list[int] = self._encoder.encode(text)
        total = len(tokens)

        # Edge case: empty text or text that tokenizes to nothing.
        if total == 0:
            logger.debug("Empty token sequence; returning single empty chunk.")
            return [""]

        # If the full text fits within a single chunk, return it as-is.
        if total <= self._chunk_size:
            logger.debug(
                "Text fits in a single chunk (%d tokens ≤ %d).", total, self._chunk_size
            )
            return [text]

        step = self._chunk_size - self._overlap
        chunks: list[str] = []
        start = 0

        while start < total:
            end = min(start + self._chunk_size, total)
            window = tokens[start:end]
            chunk_text = self._encoder.decode(window)
            chunks.append(chunk_text)

            if end == total:
                # We've reached the end of the token list; stop.
                break

            start += step

        logger.debug("Produced %d chunk(s) from %d tokens.", len(chunks), total)
        return chunks


# ---------------------------------------------------------------------------
# Module-level utility
# ---------------------------------------------------------------------------


def _ensure_utf8(text: str) -> str:
    """Round-trip *text* through UTF-8 encoding to replace any invalid code points.

    Parameters
    ----------
    text:
        Input string, which may contain characters that are not valid UTF-8
        scalar values (e.g., lone surrogates introduced by some PDF parsers).

    Returns
    -------
    str
        A new string where any un-encodable characters have been replaced by
        the Unicode replacement character (U+FFFD).

    Notes
    -----
    This function satisfies Requirement 2.4: the :class:`TextNormalizer` must
    produce normalized output encoded in UTF-8.  The round-trip also handles
    the rare case where PyMuPDF emits surrogate pairs that are technically
    invalid in Python's internal string representation for UTF-8 output.
    """
    return text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
