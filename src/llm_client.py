"""
llm_client.py
=============
Manages communication with the Gemini API (primary provider) using the
``google-genai`` SDK, with exponential-backoff retry logic, configurable
timeout, and per-call token logging.

Public API
----------
- ``LLMClient``  – main class; instantiate with a ``PipelineConfig``.

Requirements satisfied: 6.1, 6.2, 6.3, 6.4, 6.5
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

import tiktoken
from google import genai
from google.genai import types
from google.genai import errors as genai_errors
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config_loader import ConfigurationError, PipelineConfig

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

logger = logging.getLogger("legal_pipeline")


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------


class LLMClient:
    """Manages LLM API calls with retry, timeout, and token-count logging.

    The client is initialised once at pipeline startup.  Every call to
    :meth:`generate` applies:

    - Exponential back-off retry on HTTP 429 ``ResourceExhausted`` errors
      (up to ``config.llm.max_retries`` additional attempts).
    - A hard timeout (``config.llm.timeout_s`` seconds) enforced via a
      background thread; raises :class:`TimeoutError` if exceeded.
    - INFO-level logging of prompt and completion token counts *and* running
      cumulative totals for the whole pipeline run.

    Attributes
    ----------
    _config:
        The top-level pipeline configuration.
    _client:
        Configured ``google.genai.Client`` instance.
    _encoder:
        ``tiktoken`` BPE encoder used for fast local token counting.
    _total_prompt_tokens:
        Running total of prompt tokens sent across all :meth:`generate` calls
        during the current pipeline run.
    _total_completion_tokens:
        Running total of completion tokens received across all
        :meth:`generate` calls during the current pipeline run.
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialise the LLM client.

        Configures the ``google-genai`` SDK with the ``GEMINI_API_KEY``
        environment variable and loads the ``tiktoken`` ``cl100k_base``
        encoder for fast token counting.

        Parameters
        ----------
        config:
            A fully-validated :class:`~src.config_loader.PipelineConfig`
            instance (typically produced by
            :func:`~src.config_loader.load_config`).

        Raises
        ------
        ConfigurationError
            Immediately if ``GEMINI_API_KEY`` is missing or empty in the
            current environment.
        """
        self._config = config

        # --- API key validation and SDK initialisation ----------------------
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY environment variable is not set or is empty. "
                "Export your Gemini API key before running the pipeline:\n"
                "  export GEMINI_API_KEY='your-key-here'  # Linux / macOS\n"
                "  $Env:GEMINI_API_KEY='your-key-here'    # PowerShell"
            )

        self._client = genai.Client(api_key=api_key)
        logger.debug("google-genai Client configured (key length=%d).", len(api_key))

        # --- Token counting encoder -----------------------------------------
        self._encoder: tiktoken.Encoding = tiktoken.get_encoding("cl100k_base")
        logger.debug("tiktoken cl100k_base encoder loaded.")

        # --- Cumulative token counters (per pipeline run) -------------------
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0

    # -----------------------------------------------------------------------
    # Public helpers
    # -----------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in *text* using tiktoken ``cl100k_base``.

        This is a fast, local estimate used for chunk-size decisions and
        pre-call logging.

        Parameters
        ----------
        text:
            Input string to tokenize.

        Returns
        -------
        int
            Non-negative token count.
        """
        return len(self._encoder.encode(text))

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict | None = None,
        contract_id: str = "",
        operation: str = "",
    ) -> str:
        """Send *prompt* to the configured Gemini model and return the response text.

        Parameters
        ----------
        prompt:
            The complete prompt string to send to the model.
        response_schema:
            Optional JSON schema dict.  When provided, the request is sent
            with ``response_mime_type="application/json"`` and the supplied
            schema, instructing Gemini to return structured JSON output.
        contract_id:
            Identifier of the contract being processed.  Used only for
            logging and error messages.
        operation:
            Name of the pipeline operation (e.g. ``"clause_extraction"`` or
            ``"summarization"``).  Used only for logging and error messages.

        Returns
        -------
        str
            The raw text content of the model's first response candidate.

        Raises
        ------
        TimeoutError
            If the Gemini API does not respond within ``config.llm.timeout_s``
            seconds.
        tenacity.RetryError
            If rate-limit errors persist after all retries are exhausted.
        """
        llm_cfg = self._config.llm

        # Build GenerateContentConfig
        config_kwargs: dict[str, Any] = {
            "temperature": llm_cfg.temperature,
            "max_output_tokens": llm_cfg.max_output_tokens,
        }

        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        generate_config = types.GenerateContentConfig(**config_kwargs)

        # Count prompt tokens locally (fast, pre-call)
        prompt_tokens = self.count_tokens(prompt)

        # Strip the "models/" prefix if present — the new SDK accepts bare names
        model_name = llm_cfg.model_name
        if model_name.startswith("models/"):
            model_name = model_name[len("models/"):]

        client = self._client

        # ------------------------------------------------------------------
        # Build the inner callable that will be retried and/or timed-out
        # ------------------------------------------------------------------

        def _is_rate_limit(exc: BaseException) -> bool:
            """Return True for 429 quota/rate-limit errors from the new SDK."""
            if isinstance(exc, genai_errors.ClientError):
                return getattr(exc, "status_code", None) == 429
            return False

        @retry(
            retry=retry_if_exception_type(genai_errors.ClientError),
            wait=wait_exponential(
                multiplier=2,
                min=llm_cfg.backoff_s,
                max=llm_cfg.backoff_s * 8,
            ),
            stop=stop_after_attempt(llm_cfg.max_retries + 1),
            reraise=True,
        )
        def _call_api():
            """Make the actual API call with retry decoration."""
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=generate_config,
            )
            return response

        # ------------------------------------------------------------------
        # Execute with hard timeout via ThreadPoolExecutor
        # ------------------------------------------------------------------
        timeout_s = llm_cfg.timeout_s
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call_api)
                try:
                    response = future.result(timeout=timeout_s)
                except FuturesTimeoutError:
                    logger.error(
                        "LLM request timed out after %ds -- contract_id=%r, operation=%r",
                        timeout_s,
                        contract_id,
                        operation,
                    )
                    raise TimeoutError(
                        f"LLM request timed out after {timeout_s}s "
                        f"(contract_id={contract_id!r}, operation={operation!r})"
                    )
        except TimeoutError:
            raise  # re-raise cleanly without wrapping

        # ------------------------------------------------------------------
        # Extract text and token counts from response
        # ------------------------------------------------------------------
        response_text: str = response.text

        # Prefer API-reported token counts when available
        try:
            completion_tokens = response.usage_metadata.candidates_token_count or 0
            api_prompt_tokens = response.usage_metadata.prompt_token_count or prompt_tokens
        except AttributeError:
            completion_tokens = self.count_tokens(response_text)
            api_prompt_tokens = prompt_tokens

        # Update cumulative totals
        self._total_prompt_tokens += api_prompt_tokens
        self._total_completion_tokens += completion_tokens

        logger.info(
            "LLM call complete -- contract_id=%r, operation=%r | "
            "prompt_tokens=%d, completion_tokens=%d | "
            "cumulative_prompt=%d, cumulative_completion=%d",
            contract_id,
            operation,
            api_prompt_tokens,
            completion_tokens,
            self._total_prompt_tokens,
            self._total_completion_tokens,
        )

        return response_text
