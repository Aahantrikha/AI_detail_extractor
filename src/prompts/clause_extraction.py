"""
Clause extraction prompt templates, few-shot helpers, and the Gemini response schema.

This module is the single source of truth for everything the ``Clause_Extractor``
needs to communicate with the LLM:

* :data:`SYSTEM_PROMPT` — the static instruction block that defines the task and
  the three clause types the model must extract.
* :func:`build_clause_extraction_prompt` — assembles the full prompt string from
  the system prompt, an optional few-shot block, and the per-chunk user prompt.
* :data:`CLAUSE_RESPONSE_SCHEMA` — the JSON Schema dict passed to the Gemini
  ``response_schema`` parameter to enforce structured JSON output.

Requirements covered: 3.1, 3.5, 3.6
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = (
    "You are a legal document analyst. Your task is to extract specific clauses\n"
    "from the provided contract text. For each clause type, return the most\n"
    "relevant verbatim excerpt from the contract. If a clause type is not present\n"
    "in the text, return an empty string for that field.\n"
    "\n"
    "Extract the following clause types:\n"
    "- termination_clause: Conditions under which the agreement may be ended.\n"
    "- confidentiality_clause: Obligations around non-disclosure of information.\n"
    "- liability_clause: Each party's legal exposure and financial responsibility.\n"
    "\n"
    "Return a JSON object with keys: termination_clause, confidentiality_clause,\n"
    "liability_clause."
)

# ---------------------------------------------------------------------------
# Response schema (Gemini structured-output / JSON mode)
# ---------------------------------------------------------------------------

CLAUSE_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "termination_clause": {"type": "string"},
        "confidentiality_clause": {"type": "string"},
        "liability_clause": {"type": "string"},
    },
    "required": [
        "termination_clause",
        "confidentiality_clause",
        "liability_clause",
    ],
}
"""JSON Schema dict for Gemini ``response_schema`` structured-output mode.

Passing this to the Gemini SDK enforces a valid JSON envelope on every
response, eliminating fragile regex parsing of free-form text (Requirement 3.5).

Schema shape::

    {
        "type": "object",
        "properties": {
            "termination_clause":     {"type": "string"},
            "confidentiality_clause": {"type": "string"},
            "liability_clause":       {"type": "string"}
        },
        "required": [
            "termination_clause",
            "confidentiality_clause",
            "liability_clause"
        ]
    }
"""

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_clause_extraction_prompt(
    chunk_text: str,
    few_shot_examples: list[dict],
) -> str:
    """Assemble the full clause-extraction prompt for one contract chunk.

    The prompt is built in three sequential sections:

    1. **System prompt** — static instructions that define the analyst role,
       the three target clause types, and the required JSON output format.
       This section is always present (Requirement 3.1, 3.5).

    2. **Few-shot block** (optional) — one formatted example per entry in
       *few_shot_examples*.  Each example is rendered as::

           [EXAMPLE CONTRACT TEXT]
           {example["input"]}
           [EXAMPLE EXTRACTION]
           {example["output"]}

           ---

       The block is preceded by "Examples:\\n\\n" and is only emitted when
       *few_shot_examples* is non-empty (Requirement 3.6).

    3. **User prompt** — the contract chunk to be analysed, wrapped in
       ``[CONTRACT TEXT]`` / ``[END CONTRACT TEXT]`` markers::

           [CONTRACT TEXT]
           {chunk_text}
           [END CONTRACT TEXT]

    Parameters
    ----------
    chunk_text:
        The normalized contract text segment (one chunk) that the LLM should
        analyse.  May be an entire contract or one of several overlapping
        windows produced by ``Text_Normalizer``.
    few_shot_examples:
        A list of example dicts, each containing at minimum the keys
        ``"input"`` (sample contract text) and ``"output"`` (expected JSON
        extraction).  Pass an empty list to omit the few-shot block entirely.

    Returns
    -------
    str
        The complete prompt string, ready to be passed to
        ``LLMClient.generate()``.

    Examples
    --------
    >>> prompt = build_clause_extraction_prompt(
    ...     chunk_text="Either party may terminate upon 30 days notice.",
    ...     few_shot_examples=[],
    ... )
    >>> prompt.startswith("You are a legal document analyst.")
    True
    >>> "[CONTRACT TEXT]" in prompt
    True

    >>> examples = [
    ...     {
    ...         "input": "Termination on 30 days notice.",
    ...         "output": '{"termination_clause": "Termination on 30 days notice.", '
    ...                   '"confidentiality_clause": "", "liability_clause": ""}',
    ...     }
    ... ]
    >>> prompt_with_shots = build_clause_extraction_prompt(
    ...     chunk_text="Some contract text.",
    ...     few_shot_examples=examples,
    ... )
    >>> "Examples:" in prompt_with_shots
    True
    >>> "Termination on 30 days notice." in prompt_with_shots
    True
    """
    parts: list[str] = []

    # --- Section 1: system prompt -------------------------------------------
    parts.append(SYSTEM_PROMPT)

    # --- Section 2: few-shot block (conditional) ----------------------------
    if few_shot_examples:
        few_shot_lines: list[str] = ["Examples:\n"]
        for example in few_shot_examples:
            few_shot_lines.append("[EXAMPLE CONTRACT TEXT]")
            few_shot_lines.append(str(example.get("input", "")))
            few_shot_lines.append("[EXAMPLE EXTRACTION]")
            few_shot_lines.append(str(example.get("output", "")))
            few_shot_lines.append("\n---")
        parts.append("\n".join(few_shot_lines))

    # --- Section 3: user prompt ---------------------------------------------
    user_prompt_lines: list[str] = [
        "[CONTRACT TEXT]",
        chunk_text,
        "[END CONTRACT TEXT]",
    ]
    parts.append("\n".join(user_prompt_lines))

    return "\n\n".join(parts)
