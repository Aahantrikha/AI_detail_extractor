"""Summarization prompt templates for the legal contract pipeline.

This module provides functions to build prompts used by the Summarizer component
when requesting 100–150 word summaries from the LLM, and utility helpers for
validating summary length.

Requirements addressed: 4.1, 4.2, 4.4
"""

# ---------------------------------------------------------------------------
# Prompt constants
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a legal document analyst. Summarize the following contract in\n"
    "100 to 150 words. Your summary must include:\n"
    "1. The purpose of the agreement.\n"
    "2. The key obligations of each party.\n"
    "3. Notable risks or penalties.\n"
    "\n"
    "Write in clear, plain English suitable for a non-lawyer."
)

_USER_PROMPT_TEMPLATE = (
    "[CONTRACT TEXT]\n"
    "{contract_text}\n"
    "[END CONTRACT TEXT]"
)

_RETRY_SUFFIX_TEMPLATE = (
    "\n\nIMPORTANT: Your previous response contained {word_count} words. The summary\n"
    "MUST be between 100 and 150 words. Please rewrite it now within that range."
)

# ---------------------------------------------------------------------------
# Word count bounds
# ---------------------------------------------------------------------------

_MIN_WORDS: int = 100
_MAX_WORDS: int = 150


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def count_words(text: str) -> int:
    """Count the number of whitespace-delimited tokens in *text*.

    Splitting on whitespace matches the definition used throughout the pipeline
    for validating summary word counts (Requirement 4.3).

    Args:
        text: Any string.  Leading/trailing whitespace is ignored.

    Returns:
        The number of whitespace-delimited tokens found in *text*.  Returns 0
        for the empty string or a string containing only whitespace.

    Examples:
        >>> count_words("Hello world")
        2
        >>> count_words("  ")
        0
        >>> count_words("")
        0
    """
    return len(text.split())


def is_valid_summary(text: str) -> bool:
    """Return ``True`` iff *text* has between 100 and 150 words (inclusive).

    The word count is computed by :func:`count_words` (whitespace splitting).
    This function is used by the :class:`~src.summarizer.Summarizer` to decide
    whether to issue a retry request (Requirement 4.3, 4.4).

    Args:
        text: The candidate summary text returned by the LLM.

    Returns:
        ``True`` when ``100 <= count_words(text) <= 150``, ``False`` otherwise.

    Examples:
        >>> is_valid_summary("word " * 100)   # exactly 100 words
        True
        >>> is_valid_summary("word " * 150)   # exactly 150 words
        True
        >>> is_valid_summary("word " * 99)    # one too few
        False
        >>> is_valid_summary("word " * 151)   # one too many
        False
    """
    wc = count_words(text)
    return _MIN_WORDS <= wc <= _MAX_WORDS


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def build_summarization_prompt(contract_text: str) -> str:
    """Build the initial summarization prompt sent to the LLM.

    The prompt is composed of two parts joined by a blank line:

    1. **System prompt** – instructs the model to act as a legal document
       analyst and produce a 100–150 word plain-English summary that covers
       the purpose of the agreement, party obligations, and notable risks or
       penalties (Requirements 4.1, 4.2).

    2. **User prompt** – wraps the raw *contract_text* between
       ``[CONTRACT TEXT]`` / ``[END CONTRACT TEXT]`` markers so the model
       knows exactly which text to summarise.

    Args:
        contract_text: The (possibly pre-chunked) contract text to summarise.
            The caller is responsible for ensuring the text fits within the
            model's context window.

    Returns:
        A single string containing the full prompt ready to be submitted to
        :meth:`~src.llm_client.LLMClient.generate`.

    Example::

        prompt = build_summarization_prompt("This agreement is entered into…")
        response = llm_client.generate(prompt)
    """
    user_prompt = _USER_PROMPT_TEMPLATE.format(contract_text=contract_text)
    return f"{_SYSTEM_PROMPT}\n\n{user_prompt}"


def build_retry_summarization_prompt(contract_text: str, word_count: int) -> str:
    """Build a retry summarization prompt that embeds the actual word count.

    When the LLM returns a summary whose word count falls outside the 100–150
    word range, the :class:`~src.summarizer.Summarizer` calls this function to
    construct a follow-up prompt.  The full initial prompt is preserved so the
    model retains full context; the retry suffix is appended afterwards,
    explicitly stating the actual *word_count* and the required range
    (Requirement 4.4).

    Args:
        contract_text: The same contract text that was used in the initial
            request.  Must be identical to the text passed to
            :func:`build_summarization_prompt` so the model operates on the
            same input.
        word_count: The actual word count of the LLM's previous response, as
            returned by :func:`count_words`.  This value is embedded verbatim
            in the retry suffix so the model knows how far off it was.

    Returns:
        A single string containing the full initial prompt followed by the
        word-count-constraint suffix.  The suffix explicitly mentions:

        * The actual word count of the previous response (*word_count*).
        * The required range (100 to 150 words).

    Example::

        summary = llm_client.generate(build_summarization_prompt(text))
        wc = count_words(summary)
        if not is_valid_summary(summary):
            retry_prompt = build_retry_summarization_prompt(text, wc)
            summary = llm_client.generate(retry_prompt)
    """
    base_prompt = build_summarization_prompt(contract_text)
    retry_suffix = _RETRY_SUFFIX_TEMPLATE.format(word_count=word_count)
    return f"{base_prompt}{retry_suffix}"
