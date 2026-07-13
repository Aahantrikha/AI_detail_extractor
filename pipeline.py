"""
pipeline.py
===========
CLI entry point for the Legal Contract Pipeline.

Orchestrates the end-to-end workflow:
  1. Load config from config.yaml (or a custom path via --config).
  2. Configure logging.
  3. Iterate over CUAD PDF contracts:
       PDF_Loader -> TextNormalizer -> ClauseExtractor + Summarizer -> ContractRecord
  4. Write all records to CSV or JSON via OutputWriter.
  5. (Optional) Build and save a semantic search index over extracted clauses.

Resume support: if a partial output file already exists, already-processed
contract_ids are skipped so the run continues from where it left off.

Usage
-----
    python pipeline.py
    python pipeline.py --config config.yaml
    python pipeline.py --output-format json
    python pipeline.py --max-contracts 10 --log-level DEBUG

Environment variables
---------------------
    GEMINI_API_KEY   Required when llm.provider == "gemini".
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from src.clause_extractor import ClauseExtractor, ExtractedClauses
from src.config_loader import ConfigurationError, PipelineConfig, load_config
from src.llm_client import LLMClient
from src.output_writer import ContractRecord, OutputWriter
from src.pdf_loader import PDFLoader
from src.summarizer import Summarizer
from src.text_normalizer import TextNormalizer


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def _setup_logging(level: str) -> None:
    """Configure the shared ``legal_pipeline`` logger and root handler."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.addHandler(handler)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Legal Contract Pipeline - extract clauses and summarize CUAD contracts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        metavar="PATH",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--output-format",
        choices=["csv", "json"],
        default=None,
        metavar="FORMAT",
        help="Override output_format from config (csv or json).",
    )
    parser.add_argument(
        "--max-contracts",
        type=int,
        default=None,
        metavar="N",
        help="Override max_contracts from config.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        metavar="LEVEL",
        help="Override log_level from config (DEBUG, INFO, WARNING, ERROR).",
    )
    parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=3.0,
        metavar="SECONDS",
        help="Seconds to wait between API calls (default: 3.0). "
             "Increase if hitting per-minute quota limits.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------


def _load_existing_records(config: PipelineConfig) -> tuple[list[ContractRecord], set[str]]:
    """Load already-processed records from a partial output file, if it exists.

    Returns a (records, done_ids) tuple so the pipeline can skip contracts
    that were completed in a previous interrupted run.
    """
    output_dir = Path(config.output_dir)
    ext = config.output_format
    output_path = output_dir / f"results.{ext}"

    if not output_path.exists():
        return [], set()

    try:
        if ext == "csv":
            df = pd.read_csv(output_path)
        else:
            df = pd.read_json(output_path)

        required = {"contract_id", "summary", "termination_clause",
                    "confidentiality_clause", "liability_clause"}
        if not required.issubset(df.columns):
            return [], set()

        records = [
            ContractRecord(
                contract_id=str(row["contract_id"]),
                summary=str(row["summary"]),
                termination_clause=str(row["termination_clause"]),
                confidentiality_clause=str(row["confidentiality_clause"]),
                liability_clause=str(row["liability_clause"]),
            )
            for _, row in df.iterrows()
        ]
        done_ids = {r.contract_id for r in records}
        return records, done_ids
    except Exception:
        return [], set()


def run_pipeline(config: PipelineConfig, rate_limit_delay: float = 3.0) -> Path:
    """Execute the full pipeline and return the path of the written output file.

    Supports resuming from a partial output file — already-processed contracts
    are skipped. Use ``rate_limit_delay`` to pace API calls and avoid hitting
    per-minute quota limits.

    Parameters
    ----------
    config:
        A fully validated :class:`~src.config_loader.PipelineConfig`.
    rate_limit_delay:
        Seconds to sleep between API calls. Defaults to 3s which stays well
        under the typical 20 RPM free-tier limit.

    Returns
    -------
    Path
        Path to the CSV or JSON output file written by OutputWriter.
    """
    logger = logging.getLogger("legal_pipeline")

    # ------------------------------------------------------------------
    # Resume: load any already-processed records
    # ------------------------------------------------------------------
    records, done_ids = _load_existing_records(config)
    if done_ids:
        logger.info(
            "Resume mode: found %d already-processed contract(s). Skipping them.",
            len(done_ids),
        )

    # ------------------------------------------------------------------
    # Initialise shared components
    # ------------------------------------------------------------------
    llm = LLMClient(config)
    loader = PDFLoader(config)
    normalizer = TextNormalizer(config)
    extractor = ClauseExtractor(config, llm)
    summarizer = Summarizer(config, llm)
    writer = OutputWriter(config)

    all_clauses: list[ExtractedClauses] = []

    # ------------------------------------------------------------------
    # Per-contract processing loop
    # ------------------------------------------------------------------
    try:
        for loaded in loader.load_all():
            cid = loaded.contract_id

            # Skip already-done contracts (resume support)
            if cid in done_ids:
                logger.info("Skipping already-processed contract: %s", cid)
                continue

            logger.info("Processing contract: %s", cid)

            normalized = normalizer.normalize(loaded)

            # Clause extraction and summarization with rate-limit pacing
            clauses = extractor.extract(normalized)
            if rate_limit_delay > 0:
                time.sleep(rate_limit_delay)

            summary = summarizer.summarize(normalized)
            if rate_limit_delay > 0:
                time.sleep(rate_limit_delay)

            record = ContractRecord(
                contract_id=cid,
                summary=summary,
                termination_clause=clauses.termination_clause,
                confidentiality_clause=clauses.confidentiality_clause,
                liability_clause=clauses.liability_clause,
            )
            records.append(record)
            all_clauses.append(clauses)

            # Write after every contract so progress is never lost
            writer.write(records)

            logger.info(
                "Finished contract '%s' [%d/%d] - summary=%d words, "
                "termination=%d chars, confidentiality=%d chars, liability=%d chars.",
                cid,
                len(records),
                config.max_contracts,
                len(summary.split()),
                len(clauses.termination_clause),
                len(clauses.confidentiality_clause),
                len(clauses.liability_clause),
            )

    except Exception:
        # Flush current progress before re-raising
        if records:
            logger.warning(
                "Pipeline interrupted — writing %d record(s) before exit.",
                len(records),
            )
            writer.write(records)
        raise

    # ------------------------------------------------------------------
    # Final write (no-op if already written per-contract above)
    # ------------------------------------------------------------------
    output_path = writer.write(records)

    # ------------------------------------------------------------------
    # Optional semantic search index
    # ------------------------------------------------------------------
    if config.embedding.enabled:
        _build_semantic_index(config, all_clauses)

    # ------------------------------------------------------------------
    # Summary line
    # ------------------------------------------------------------------
    print(
        f"\nPipeline complete - {len(records)} contract(s) processed.\n"
        f"  Output: {output_path}\n"
        f"  Tokens used - prompt: {llm._total_prompt_tokens:,}, "
        f"completion: {llm._total_completion_tokens:,}"
    )

    return output_path


def _build_semantic_index(
    config: PipelineConfig, all_clauses: list[ExtractedClauses]
) -> None:
    """Build and save the FAISS semantic search index (optional feature)."""
    logger = logging.getLogger("legal_pipeline")
    logger.info("Building semantic search index ...")

    from src.embedding_engine import EmbeddingEngine
    from src.semantic_search import SemanticSearchIndex

    engine = EmbeddingEngine(config)
    index = SemanticSearchIndex(config, engine)

    all_embeddings = []
    for clauses in all_clauses:
        all_embeddings.extend(engine.embed_clauses(clauses))

    index.build(all_embeddings)
    index.save()
    logger.info("Semantic search index saved to '%s'.", config.embedding.index_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # Load and validate config
    try:
        config = load_config(args.config)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as exc:
        print(f"Config file not found: {exc}", file=sys.stderr)
        sys.exit(1)

    # Apply CLI overrides
    if args.output_format is not None:
        config = config.model_copy(update={"output_format": args.output_format})
    if args.max_contracts is not None:
        config = config.model_copy(update={"max_contracts": args.max_contracts})

    log_level = args.log_level or config.log_level
    _setup_logging(log_level)

    try:
        run_pipeline(config, rate_limit_delay=args.rate_limit_delay)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        logging.getLogger("legal_pipeline").exception("Pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
