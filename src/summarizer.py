"""
summarizer.py
=============
Generates a concise 100–150 word summary of a legal contract by submitting
a structured prompt to the LLM client, then optionally retrying once when
the initial response falls outside the required word-count range.

Public API
----------
- ``Summarizer`` — the summarizer class.

Requirements satisfied: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6
"""

from __future__ import annotations

import logging

from src.config_loader import PipelineConfig
from src.llm_client import LLMClient
from src.prompts.summarization import (
    build_retry_summarization_prompt,
    build_summarization_prompt,
    count_words,
    is_valid_summary,
)
from src.text_normalizer import NormalizedContract

# ---------------------------------------------------------------------------
# Module-level logger (shared across the whole pipeline)
# ---------------------------------------------------------------------------

logger = logging.getLogger("legal_pipeline")


# ---------------------------------------------------------------------------
# Summarizer
# ---------------------------------------------------------------------------


class Summarizer:
    """Generates concise 100–150 word summaries of legal contracts.

    The :class:`Summarizer` wraps the :class:`~src.llm_client.LLMClient` and
    the summarization prompt helpers in ``src.prompts.summarization``.  Its
    single public method, :meth:`summarize`, follows the two-attempt strategy
    described in Requirements 4.1–4.6:

    1. Select the input text — use the full contract text when it fits within
       the context limit; otherwise fall back to the first chunk.
    2. Build and submit the initial summarization prompt.
    3. Validate the response word count (100–150 words inclusive).
    4. If valid, return immediately (no warning, no retry — Requirement 4.6).
    5. If invalid, issue **exactly one** retry with a word-count-constraint
       suffix appended to the prompt (Requirement 4.4); do **not** log a
       warning for this first invalid response (Requirement 4.6).
    6. If the retry response is also invalid, log a ``WARNING`` and return
       the retry response as-is (Requirement 4.5).

    Parameters
    ----------
    config:
        A fully-validated :class:`~src.config_loader.PipelineConfig` instance.
    llm:
        An initialised :class:`~src.llm_client.LLMClient` instance used to
        submit all LLM requests.

    Examples
    --------
    Typical usage inside the pipeline orchestrator::

        summarizer = Summarizer(config, llm_client)
        summary = summarizer.summarize(normalized_contract)
    """

    def __init__(self, config: PipelineConfig, llm: LLMClient) -> None:
        """Initialise the Summarizer.

        Parameters
        ----------
        config:
            Validated :class:`~src.config_loader.PipelineConfig` instance.
            The following field is used internally:

            * ``config.llm.max_output_tokens`` — used together with a
              factor of 4 as a rough token-count proxy to decide whether the
              full contract text fits within the model's context window.
        llm:
            Ready-to-use :class:`~src.llm_client.LLMClient` instance.
        """
        self._config = config
        self._llm = llm

        logger.debug("Summarizer initialised.")

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def summarize(self, normalized: NormalizedContract) -> str:
        """Generate a 100–150 word plain-English summary of *normalized*.

        Processing steps
        ----------------
        1. **Context-limit check** — estimate whether ``normalized.full_text``
           fits within the model's context window by comparing
           ``llm.count_tokens(normalized.full_text)`` against
           ``config.llm.max_output_tokens * 4`` (a conservative proxy for the
           usable input-context size).  If within the limit, the full text is
           used; otherwise, the first chunk (``normalized.chunks[0]``) is
           used instead.
        2. **Initial request** — build the initial summarization prompt via
           :func:`~src.prompts.summarization.build_summarization_prompt` and
           submit it to :meth:`~src.llm_client.LLMClient.generate` with
           ``operation="summarization"``.
        3. **Word-count validation** — count the words in the response using
           :func:`~src.prompts.summarization.count_words` and check with
           :func:`~src.prompts.summarization.is_valid_summary`.
        4. **Early return** — if the first response is within the 100–150 word
           range, return it immediately.  No warning is emitted (Requirement
           4.6).
        5. **Single retry** — if the first response is out of range, build a
           retry prompt via
           :func:`~src.prompts.summarization.build_retry_summarization_prompt`
           (passing the contract text and the actual word count) and submit it
           as a second :meth:`~src.llm_client.LLMClient.generate` call.
           No warning is logged for the first invalid response (Requirement
           4.6).
        6. **Retry validation** — if the retry response is within range, return
           it immediately.
        7. **Fallback** — if the retry response is *also* out of range, log a
           ``WARNING`` at the ``legal_pipeline`` logger (Requirement 4.5) and
           return the retry response as-is.

        Parameters
        ----------
        normalized:
            The normalized contract produced by
            :class:`~src.text_normalizer.TextNormalizer`.  Both
            ``normalized.full_text`` and ``normalized.chunks`` must be
            populated (the :class:`~src.text_normalizer.TextNormalizer`
            always ensures at least one chunk exists).

        Returns
        -------
        str
            The generated summary string.  Under normal operation this will
            contain between 100 and 150 whitespace-delimited words.  When
            both attempts fail, the retry response is returned as-is and a
            ``WARNING`` is emitted to the ``legal_pipeline`` logger.

        Raises
        ------
        TimeoutError
            Propagated from :meth:`~src.llm_client.LLMClient.generate` if the
            LLM API does not respond within the configured timeout.
        tenacity.RetryError
            Propagated from :meth:`~src.llm_client.LLMClient.generate` if
            HTTP 429 rate-limit errors persist after all retries are exhausted.

        Notes
        -----
        The context-limit heuristic ``max_output_tokens * 4`` is intentionally
        conservative.  Most Gemini models support a far larger input context
        than their output-token limit, but using ``max_output_tokens * 4`` as a
        proxy avoids the overhead of a real ``count_tokens`` API call and still
        covers typical legal-contract sizes that fit comfortably in one chunk.
        """
        contract_id = normalized.contract_id

        # ------------------------------------------------------------------
        # Step 1: Choose input text (full_text vs first chunk)
        # ------------------------------------------------------------------
        context_token_limit: int = self._config.llm.max_output_tokens * 4
        full_text_tokens: int = self._llm.count_tokens(normalized.full_text)

        if full_text_tokens <= context_token_limit:
            contract_text = normalized.full_text
            logger.debug(
                "Contract '%s': using full_text (%d tokens ≤ limit %d) for summarization.",
                contract_id,
                full_text_tokens,
                context_token_limit,
            )
        else:
            contract_text = normalized.chunks[0]
            logger.debug(
                "Contract '%s': full_text exceeds context limit (%d > %d); "
                "using chunks[0] for summarization.",
                contract_id,
                full_text_tokens,
                context_token_limit,
            )

        # ------------------------------------------------------------------
        # Step 2: Initial LLM request
        # ------------------------------------------------------------------
        initial_prompt = build_summarization_prompt(contract_text)
        logger.debug(
            "Contract '%s': submitting initial summarization prompt.", contract_id
        )
        try:
            first_response: str = self._llm.generate(
                initial_prompt,
                contract_id=contract_id,
                operation="summarization",
            )
        except Exception as exc:
            logger.warning(
                "Contract '%s': summarization LLM call failed: %s. Returning empty summary.",
                contract_id, exc,
            )
            return ""

        # ------------------------------------------------------------------
        # Step 3 & 4: Validate and return if in range
        # ------------------------------------------------------------------
        first_word_count: int = count_words(first_response)

        if is_valid_summary(first_response):
            logger.debug(
                "Contract '%s': initial summary is valid (%d words). Returning.",
                contract_id,
                first_word_count,
            )
            return first_response

        # ------------------------------------------------------------------
        # Step 5: Single retry (no warning for first invalid response — Req 4.6)
        # ------------------------------------------------------------------
        logger.debug(
            "Contract '%s': initial summary has %d words (out of range 100–150); "
            "issuing one retry.",
            contract_id,
            first_word_count,
        )
        retry_prompt = build_retry_summarization_prompt(contract_text, first_word_count)
        retry_response: str = self._llm.generate(
            retry_prompt,
            contract_id=contract_id,
            operation="summarization",
        )

        # ------------------------------------------------------------------
        # Step 6: Validate retry response and return if in range
        # ------------------------------------------------------------------
        retry_word_count: int = count_words(retry_response)

        if is_valid_summary(retry_response):
            logger.debug(
                "Contract '%s': retry summary is valid (%d words). Returning.",
                contract_id,
                retry_word_count,
            )
            return retry_response

        # ------------------------------------------------------------------
        # Step 7: Both attempts failed — log WARNING and return retry as-is
        # ------------------------------------------------------------------
        logger.warning(
            "Contract '%s': summary word count still out of range after retry "
            "(%d words; required 100–150). Storing response as-is.",
            contract_id,
            retry_word_count,
        )
        return retry_response
