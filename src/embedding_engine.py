"""
embedding_engine.py
===================
Generates L2-normalised vector embeddings for extracted contract clauses
using a ``sentence-transformers`` model.

The engine is designed for the optional semantic-search layer.  It is only
instantiated when ``config.embedding.enabled`` is ``True``.

Public API
----------
- ``ClauseEmbedding``   – dataclass holding one clause embedding.
- ``EmbeddingEngine``   – loads the model and produces embeddings.

Requirements satisfied: 8.1, 8.5
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from src.clause_extractor import ExtractedClauses
from src.config_loader import PipelineConfig

logger = logging.getLogger("legal_pipeline")

# Ordered tuple of clause field names that may be embedded.
_CLAUSE_FIELDS: tuple[str, ...] = (
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
)

# Expected embedding dimensionality for all-MiniLM-L6-v2.
_EMBEDDING_DIM: int = 384


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ClauseEmbedding:
    """A single L2-normalised embedding for one clause field.

    Attributes
    ----------
    contract_id:
        The contract this clause belongs to.
    clause_type:
        The field name, e.g. ``"termination_clause"``.
    clause_text:
        The original clause text that was embedded.
    vector:
        A shape ``(384,)`` float32 NumPy array, L2-normalised so that
        cosine similarity equals the inner product.
    """

    contract_id: str
    clause_type: str
    clause_text: str
    vector: np.ndarray  # shape (384,), dtype float32, L2-normalised


# ---------------------------------------------------------------------------
# EmbeddingEngine
# ---------------------------------------------------------------------------


class EmbeddingEngine:
    """Loads a sentence-transformers model and embeds clause text.

    The model is loaded **once** at construction time and reused for all
    subsequent :meth:`embed` and :meth:`embed_clauses` calls.

    Parameters
    ----------
    config:
        Validated :class:`~src.config_loader.PipelineConfig`.
        Uses ``config.embedding.model_name``.
    """

    def __init__(self, config: PipelineConfig) -> None:
        model_name = config.embedding.model_name
        logger.info("Loading embedding model '%s' …", model_name)
        t0 = time.time()
        self._model = SentenceTransformer(model_name)
        elapsed = time.time() - t0
        logger.info("Embedding model loaded in %.2f s.", elapsed)
        self._config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray | None:
        """Return an L2-normalised (384,) float32 embedding for *text*.

        Returns ``None`` when *text* is empty or whitespace-only (Requirement
        8.5 — empty clause fields must be skipped).

        Parameters
        ----------
        text:
            The clause text to embed.

        Returns
        -------
        np.ndarray or None
            Shape ``(384,)`` float32 array, or ``None`` if *text* is empty.
        """
        if not text or not text.strip():
            return None

        # encode() returns shape (1, dim) when given a list; use single string
        # to get shape (dim,) directly.
        vector: np.ndarray = self._model.encode(
            text,
            normalize_embeddings=True,  # L2 normalise
            show_progress_bar=False,
        )
        return vector.astype(np.float32)

    def embed_clauses(self, clauses: ExtractedClauses) -> list[ClauseEmbedding]:
        """Embed each non-empty clause field of *clauses*.

        Empty clause fields are silently skipped (Requirement 8.5).

        Parameters
        ----------
        clauses:
            The :class:`~src.clause_extractor.ExtractedClauses` produced for
            one contract.

        Returns
        -------
        list[ClauseEmbedding]
            One :class:`ClauseEmbedding` per non-empty clause field, in the
            order: termination → confidentiality → liability.
        """
        results: list[ClauseEmbedding] = []

        for field in _CLAUSE_FIELDS:
            text: str = getattr(clauses, field, "")
            if not text or not text.strip():
                logger.debug(
                    "Skipping embedding for empty field '%s' (contract '%s').",
                    field,
                    clauses.contract_id,
                )
                continue

            vector = self.embed(text)
            if vector is None:
                continue

            results.append(
                ClauseEmbedding(
                    contract_id=clauses.contract_id,
                    clause_type=field,
                    clause_text=text,
                    vector=vector,
                )
            )
            logger.debug(
                "Embedded field '%s' for contract '%s' (dim=%d).",
                field,
                clauses.contract_id,
                vector.shape[0],
            )

        return results
