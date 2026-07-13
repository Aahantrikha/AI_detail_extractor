"""
semantic_search.py
==================
Builds, queries, saves, and loads a FAISS-based semantic search index over
extracted contract clause embeddings.

Only active when ``config.embedding.enabled`` is ``True``.

Public API
----------
- ``SearchResult``          – dataclass for one search hit.
- ``SemanticSearchIndex``   – manages the FAISS index lifecycle.

Requirements satisfied: 8.2, 8.3, 8.4
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from src.config_loader import PipelineConfig
from src.embedding_engine import ClauseEmbedding, EmbeddingEngine

logger = logging.getLogger("legal_pipeline")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """One result returned by a semantic-similarity search.

    Attributes
    ----------
    contract_id:
        The contract this clause belongs to.
    clause_type:
        The field name, e.g. ``"termination_clause"``.
    clause_text:
        The original clause text.
    score:
        Cosine similarity in [0, 1] (higher is more similar).
    """

    contract_id: str
    clause_type: str
    clause_text: str
    score: float


# ---------------------------------------------------------------------------
# SemanticSearchIndex
# ---------------------------------------------------------------------------


class SemanticSearchIndex:
    """FAISS IndexFlatIP-based semantic search over clause embeddings.

    Cosine similarity is computed as the inner product after L2 normalisation
    (which :class:`~src.embedding_engine.EmbeddingEngine` applies at encode
    time), so ``IndexFlatIP`` gives exact cosine search.

    Parameters
    ----------
    config:
        Validated pipeline configuration.  Uses:

        - ``config.embedding.index_path`` – base path for persisted index files.
        - ``config.embedding.top_k``      – default number of results.
        - ``config.embedding.min_similarity_threshold`` – score floor.
    embedding_engine:
        An initialised :class:`~src.embedding_engine.EmbeddingEngine` used to
        embed query strings at search time.
    """

    def __init__(self, config: PipelineConfig, embedding_engine: EmbeddingEngine) -> None:
        self._config = config
        self._engine = embedding_engine
        self._index: faiss.Index | None = None
        self._metadata: list[dict] = []   # parallel list to FAISS vectors

        self._index_path = Path(config.embedding.index_path)
        self._faiss_file = Path(str(self._index_path) + ".faiss")
        self._meta_file = Path(str(self._index_path) + "_meta.json")

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, embeddings: list[ClauseEmbedding]) -> None:
        """Build the FAISS index from *embeddings* (Requirement 8.2).

        Parameters
        ----------
        embeddings:
            List of :class:`~src.embedding_engine.ClauseEmbedding` objects
            produced by :meth:`~src.embedding_engine.EmbeddingEngine.embed_clauses`.
        """
        if not embeddings:
            logger.warning("No embeddings provided to SemanticSearchIndex.build(); index will be empty.")
            self._index = faiss.IndexFlatIP(384)
            self._metadata = []
            return

        vectors = np.stack([e.vector for e in embeddings]).astype(np.float32)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._metadata = [
            {
                "contract_id": e.contract_id,
                "clause_type": e.clause_type,
                "clause_text": e.clause_text,
            }
            for e in embeddings
        ]
        logger.info("Built FAISS index with %d clause vector(s).", len(embeddings))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, k: int | None = None) -> list[SearchResult]:
        """Return up to *k* most similar clauses for *query* (Requirement 8.3).

        Results whose cosine similarity is below
        ``config.embedding.min_similarity_threshold`` are excluded.

        Parameters
        ----------
        query:
            Natural-language search string.
        k:
            Maximum number of results.  Defaults to ``config.embedding.top_k``.

        Returns
        -------
        list[SearchResult]
            At most ``min(k, qualifying_count)`` results, ordered by
            descending similarity score.
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("Search called on empty or uninitialised index.")
            return []

        effective_k = k if k is not None else self._config.embedding.top_k
        threshold = self._config.embedding.min_similarity_threshold

        # Embed the query (already L2-normalised by the engine)
        query_vec = self._engine.embed(query)
        if query_vec is None:
            logger.warning("Could not embed query '%s'; returning empty results.", query)
            return []

        query_matrix = query_vec.reshape(1, -1).astype(np.float32)

        # Search with k = min(effective_k, total vectors) to avoid FAISS errors
        search_k = min(effective_k, self._index.ntotal)
        scores, indices = self._index.search(query_matrix, search_k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue  # FAISS padding for short indexes
            if float(score) < threshold:
                continue
            meta = self._metadata[idx]
            results.append(
                SearchResult(
                    contract_id=meta["contract_id"],
                    clause_type=meta["clause_type"],
                    clause_text=meta["clause_text"],
                    score=float(score),
                )
            )
            if len(results) >= effective_k:
                break

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist the FAISS index and metadata to disk (Requirement 8.4).

        Writes:
        - ``{index_path}.faiss`` — the FAISS binary index.
        - ``{index_path}_meta.json`` — JSON array of metadata dicts.
        """
        if self._index is None:
            raise RuntimeError("Cannot save: index has not been built yet.")

        self._faiss_file.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._faiss_file))
        self._meta_file.write_text(
            json.dumps(self._metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "Saved FAISS index to '%s' and metadata to '%s'.",
            self._faiss_file,
            self._meta_file,
        )

    def load(self) -> None:
        """Load a previously saved FAISS index and metadata from disk (Requirement 8.4).

        Raises
        ------
        FileNotFoundError
            If either the ``.faiss`` or ``_meta.json`` file does not exist.
        """
        if not self._faiss_file.exists():
            raise FileNotFoundError(
                f"FAISS index file not found: '{self._faiss_file}'"
            )
        if not self._meta_file.exists():
            raise FileNotFoundError(
                f"Metadata file not found: '{self._meta_file}'"
            )

        self._index = faiss.read_index(str(self._faiss_file))
        self._metadata = json.loads(self._meta_file.read_text(encoding="utf-8"))
        logger.info(
            "Loaded FAISS index (%d vectors) from '%s'.",
            self._index.ntotal,
            self._faiss_file,
        )
