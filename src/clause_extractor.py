"""
clause_extractor.py
===================
Clause extraction component for the Legal Contract Pipeline.

Responsibilities
----------------
- Accept a :class:`~src.text_normalizer.NormalizedContract` (normalized text +
  chunks + contract_id).
- For each chunk, call :meth:`~src.llm_client.LLMClient.generate` with the
  structured prompt built by :func:`~src.prompts.clause_extraction.build_clause_extraction_prompt`
  and enforce JSON output via :data:`~src.prompts.clause_extraction.CLAUSE_RESPONSE_SCHEMA`.
- Parse the JSON response into three clause fields (``termination_clause``,
  ``confidentiality_clause``, ``liability_clause``).  On
  :class:`json.JSONDecodeError` or missing/unexpected keys, fall back to empty
  strings and emit a ``WARNING`` log record.
- Aggregate candidates across all chunks by retaining the **longest** non-empty
  string per clause field; fall back to ``""`` if every chunk returned empty for
  that field.
- Return a fully-populated :class:`ExtractedClauses` dataclass.

Public API
----------
- ``ExtractedClauses``  — output dataclass.
- ``ClauseExtractor``   — the extractor class.

Requirements satisfied: 3.1, 3.2, 3.3, 3.4, 3.5
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from src.config_loader import PipelineConfig
from src.llm_client import LLMClient
from src.prompts.clause_extraction import (
    CLAUSE_RESPONSE_SCHEMA,
    build_clause_extraction_prompt,
)
from src.text_normalizer import NormalizedContract

# ---------------------------------------------------------------------------
# Module-level logger (shared across the whole pipeline)
# ---------------------------------------------------------------------------

logger = logging.getLogger("legal_pipeline")

# ---------------------------------------------------------------------------
# Constants – ordered list of clause field names
# ---------------------------------------------------------------------------

_CLAUSE_FIELDS: tuple[str, ...] = (
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ExtractedClauses:
    """Holds the three extracted clause strings for a single contract.

    Each field contains either a verbatim excerpt taken from the contract text
    (the longest candidate found across all chunks) or an empty string if the
    clause type was not found.

    Attributes
    ----------
    contract_id:
        The unique identifier for the contract, propagated from the source
        :class:`~src.text_normalizer.NormalizedContract`.
    termination_clause:
        Conditions under which the agreement may be ended, as extracted by the
        LLM.  Empty string if not found.
    confidentiality_clause:
        Obligations around non-disclosure of information, as extracted by the
        LLM.  Empty string if not found.
    liability_clause:
        Each party's legal exposure and financial responsibility, as extracted
        by the LLM.  Empty string if not found.
    """

    contract_id: str
    termination_clause: str
    confidentiality_clause: str
    liability_clause: str


# ---------------------------------------------------------------------------
# ClauseExtractor
# ---------------------------------------------------------------------------


class ClauseExtractor:
    """Extracts termination, confidentiality, and liability clauses from contracts.

    The extractor iterates over every chunk produced by :class:`~src.text_normalizer.TextNormalizer`
    and submits a structured JSON prompt to the LLM for each one.  After
    collecting all per-chunk responses, it aggregates them into a single
    :class:`ExtractedClauses` by retaining the longest non-empty candidate for
    each clause field.

    Parameters
    ----------
    config:
        The validated pipeline configuration.  The following fields are used:

        * ``config.llm.few_shot_examples`` — optional few-shot examples
          injected into every extraction prompt (Requirement 3.6).
    llm:
        An initialised :class:`~src.llm_client.LLMClient` instance used to
        call the LLM.

    Examples
    --------
    >>> from src.config_loader import PipelineConfig
    >>> from unittest.mock import MagicMock
    >>> config = PipelineConfig()
    >>> llm = MagicMock()
    >>> llm.generate.return_value = (
    ...     '{"termination_clause": "Either party may terminate upon 30 days notice.",'
    ...     '"confidentiality_clause": "", "liability_clause": ""}'
    ... )
    >>> extractor = ClauseExtractor(config, llm)
    """

    def __init__(self, config: PipelineConfig, llm: LLMClient) -> None:
        """Initialise the extractor with configuration and an LLM client.

        Parameters
        ----------
        config:
            A fully-validated :class:`~src.config_loader.PipelineConfig`
            instance (typically produced by
            :func:`~src.config_loader.load_config`).
        llm:
            An initialised :class:`~src.llm_client.LLMClient` used to send
            prompts and receive JSON responses.
        """
        self._config = config
        self._llm = llm

        logger.debug(
            "ClauseExtractor initialised (few_shot_examples=%d).",
            len(config.llm.few_shot_examples),
        )

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def extract(self, normalized: NormalizedContract) -> ExtractedClauses:
        """Extract the three clause types from a normalized contract.

        Processing pipeline
        -------------------
        1. **Per-chunk LLM calls** — for each chunk in
           ``normalized.chunks``, build the extraction prompt via
           :func:`~src.prompts.clause_extraction.build_clause_extraction_prompt`
           (injecting any configured few-shot examples) and call
           :meth:`~src.llm_client.LLMClient.generate` with
           :data:`~src.prompts.clause_extraction.CLAUSE_RESPONSE_SCHEMA`
           to request structured JSON output.
        2. **JSON parsing** — parse each response string with
           :func:`json.loads`.  On :class:`json.JSONDecodeError` or any other
           :class:`Exception`, log a ``WARNING`` and treat all three clause
           fields as empty strings for that chunk.  Missing keys within a
           valid JSON object are also treated as empty strings (Requirement 3.3).
        3. **Aggregation** — after processing all chunks, for each of the
           three clause fields, select the longest non-empty string found
           across all chunk results.  If every chunk returned empty for a
           field, the final value is ``""`` (Requirements 3.4).

        Parameters
        ----------
        normalized:
            The normalized contract to process, including its ``contract_id``
            and ``chunks`` list.

        Returns
        -------
        ExtractedClauses
            An :class:`ExtractedClauses` instance with ``contract_id``
            populated and each clause field set to the best (longest
            non-empty) candidate found, or ``""`` if not found.

        Notes
        -----
        Requirement 3.5 is satisfied because every LLM call passes
        ``response_schema=CLAUSE_RESPONSE_SCHEMA``, instructing Gemini to
        return structured JSON output without relying on prompt parsing alone.

        Requirement 3.1 is satisfied because a structured prompt is submitted
        for every chunk in the normalized contract.

        Requirement 3.2 is satisfied because the parsed JSON keys are mapped
        directly to the corresponding ``ExtractedClauses`` fields.

        Requirement 3.3 is satisfied because absent or unparseable clause
        values default to ``""``.

        Requirement 3.4 is satisfied by the chunk aggregation strategy
        (longest non-empty candidate wins).
        """
        contract_id = normalized.contract_id
        chunks = normalized.chunks
        few_shot_examples = self._config.llm.few_shot_examples

        logger.debug(
            "Starting clause extraction for contract '%s' (%d chunk(s)).",
            contract_id,
            len(chunks),
        )

        # Collect per-chunk results: list of dicts mapping field -> str
        chunk_results: list[dict[str, str]] = []

        for chunk_index, chunk_text in enumerate(chunks):
            logger.debug(
                "Processing chunk %d/%d for contract '%s'.",
                chunk_index + 1,
                len(chunks),
                contract_id,
            )

            # Build the structured extraction prompt for this chunk
            prompt = build_clause_extraction_prompt(
                chunk_text=chunk_text,
                few_shot_examples=few_shot_examples,
            )

            # Call the LLM with the structured JSON schema
            try:
                raw_response = self._llm.generate(
                    prompt,
                    response_schema=CLAUSE_RESPONSE_SCHEMA,
                    contract_id=contract_id,
                    operation="clause_extraction",
                )
            except Exception as exc:  # broad catch: timeout, retry exhaustion, etc.
                logger.warning(
                    "LLM call failed for contract '%s', chunk %d/%d: %s. "
                    "Falling back to empty strings for this chunk.",
                    contract_id,
                    chunk_index + 1,
                    len(chunks),
                    exc,
                )
                chunk_results.append(self._empty_chunk_result())
                continue

            # Parse the JSON response into clause field strings
            parsed = self._parse_response(
                raw_response=raw_response,
                contract_id=contract_id,
                chunk_index=chunk_index,
                total_chunks=len(chunks),
            )
            chunk_results.append(parsed)

        # Aggregate across chunks: retain the longest non-empty candidate per field
        aggregated = self._aggregate(chunk_results)

        logger.info(
            "Clause extraction complete for contract '%s': "
            "termination=%d chars, confidentiality=%d chars, liability=%d chars.",
            contract_id,
            len(aggregated["termination_clause"]),
            len(aggregated["confidentiality_clause"]),
            len(aggregated["liability_clause"]),
        )

        return ExtractedClauses(
            contract_id=contract_id,
            termination_clause=aggregated["termination_clause"],
            confidentiality_clause=aggregated["confidentiality_clause"],
            liability_clause=aggregated["liability_clause"],
        )

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _parse_response(
        self,
        raw_response: str,
        contract_id: str,
        chunk_index: int,
        total_chunks: int,
    ) -> dict[str, str]:
        """Parse a raw LLM response string into a clause field dictionary.

        Attempts to decode *raw_response* as JSON and extract the three clause
        fields.  Any parse failure (invalid JSON, unexpected structure, or
        missing keys) is handled gracefully: a ``WARNING`` is logged and an
        all-empty result dict is returned.

        Parameters
        ----------
        raw_response:
            The raw string returned by :meth:`~src.llm_client.LLMClient.generate`.
        contract_id:
            The contract identifier, used only for logging.
        chunk_index:
            Zero-based index of the current chunk, used only for logging.
        total_chunks:
            Total number of chunks in this contract, used only for logging.

        Returns
        -------
        dict[str, str]
            A mapping with exactly the three clause field keys.  Values are
            non-None strings; absent or null values are coerced to ``""``.
        """
        try:
            parsed_json = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            logger.warning(
                "JSON decode error for contract '%s', chunk %d/%d: %s. "
                "Raw response (first 200 chars): %r. "
                "Falling back to empty strings.",
                contract_id,
                chunk_index + 1,
                total_chunks,
                exc,
                raw_response[:200],
            )
            return self._empty_chunk_result()
        except Exception as exc:  # unexpected errors during parsing
            logger.warning(
                "Unexpected error parsing LLM response for contract '%s', "
                "chunk %d/%d: %s. Falling back to empty strings.",
                contract_id,
                chunk_index + 1,
                total_chunks,
                exc,
            )
            return self._empty_chunk_result()

        # Ensure the parsed value is actually a dict
        if not isinstance(parsed_json, dict):
            logger.warning(
                "LLM response for contract '%s', chunk %d/%d is not a JSON object "
                "(got %s). Falling back to empty strings.",
                contract_id,
                chunk_index + 1,
                total_chunks,
                type(parsed_json).__name__,
            )
            return self._empty_chunk_result()

        # Extract each field; missing or non-string values default to ""
        result: dict[str, str] = {}
        for field in _CLAUSE_FIELDS:
            value = parsed_json.get(field, "")
            if not isinstance(value, str):
                logger.warning(
                    "Field '%s' in LLM response for contract '%s', chunk %d/%d "
                    "has unexpected type %s (expected str). Using empty string.",
                    field,
                    contract_id,
                    chunk_index + 1,
                    total_chunks,
                    type(value).__name__,
                )
                value = ""
            result[field] = value

        return result

    @staticmethod
    def _empty_chunk_result() -> dict[str, str]:
        """Return a dict with all three clause fields set to empty strings.

        Used as the fall-back result whenever a chunk's LLM response cannot
        be parsed or the LLM call itself fails.

        Returns
        -------
        dict[str, str]
            ``{"termination_clause": "", "confidentiality_clause": "", "liability_clause": ""}``
        """
        return {field: "" for field in _CLAUSE_FIELDS}

    @staticmethod
    def _aggregate(chunk_results: list[dict[str, str]]) -> dict[str, str]:
        """Aggregate per-chunk clause results by retaining the longest candidate.

        For each of the three clause fields, this method iterates over all
        chunk results and selects the longest non-empty string found.  If
        every chunk returned an empty string for a given field, the aggregated
        value for that field is ``""``.

        Parameters
        ----------
        chunk_results:
            A list of per-chunk result dicts, each with exactly the three
            clause field keys.  May be empty (e.g., if the contract had no
            chunks), in which case all fields are ``""``.

        Returns
        -------
        dict[str, str]
            A single aggregated dict with the longest non-empty candidate per
            field (or ``""`` if all candidates were empty).
        """
        aggregated: dict[str, str] = {field: "" for field in _CLAUSE_FIELDS}

        for field in _CLAUSE_FIELDS:
            best: str = ""
            for chunk_result in chunk_results:
                candidate = chunk_result.get(field, "")
                if candidate and len(candidate) > len(best):
                    best = candidate
            aggregated[field] = best

        return aggregated
