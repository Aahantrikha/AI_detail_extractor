"""
pdf_loader.py
=============
PDF loading component for the Legal Contract Pipeline.

Responsibilities
----------------
- Open PDF files using PyMuPDF (``fitz``) and concatenate per-page text into
  a single ``raw_text`` string.
- Wrap the extracted content in a :class:`LoadedContract` dataclass carrying
  the derived ``contract_id`` (filename stem), the raw text, and the original
  file path.
- Expose :class:`PDFLoader` with two public methods:

  * :meth:`PDFLoader.load_one` — load a single PDF; raises
    :class:`PDFReadError` if the file is corrupted or PyMuPDF signals an
    error.
  * :meth:`PDFLoader.load_all` — generator that discovers all ``.pdf`` files
    (case-sensitive) in the configured dataset directory, yields up to
    ``config.max_contracts`` :class:`LoadedContract` objects, logs an
    ``ERROR`` and skips any file that raises :class:`PDFReadError`, and
    immediately re-raises any other exception.

Requirements satisfied: 1.1, 1.2, 1.3, 1.4, 1.5
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import fitz  # PyMuPDF

from src.config_loader import PipelineConfig

# ---------------------------------------------------------------------------
# Module-level logger (shared across the whole pipeline)
# ---------------------------------------------------------------------------

logger = logging.getLogger("legal_pipeline")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PDFReadError(Exception):
    """Raised when a PDF file cannot be read or parsed by PyMuPDF.

    This covers:

    * ``fitz.FitzError`` — internal PyMuPDF error (corrupted or encrypted
      file, damaged cross-reference table, etc.).
    * Any other exception originating *inside* the PyMuPDF ``fitz.open`` /
      page-iteration code path that indicates the file is unreadable.

    Non-PDF-corruption errors (e.g., :class:`PermissionError`,
    :class:`FileNotFoundError`) are **not** caught as ``PDFReadError`` — they
    propagate to the caller so the pipeline can halt immediately.
    """


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class LoadedContract:
    """Holds the raw extraction result for a single PDF contract.

    Attributes
    ----------
    contract_id:
        Unique identifier derived from the PDF filename stem, e.g.
        ``"acme_service_agreement"`` for the file
        ``acme_service_agreement.pdf``.
    raw_text:
        Full concatenated plain text extracted from all pages of the PDF,
        in page order.  May contain page-break artefacts and redundant
        whitespace — downstream normalisation is handled by
        :class:`~src.text_normalizer.TextNormalizer`.
    source_path:
        Absolute (or relative) :class:`pathlib.Path` to the source PDF file.
    """

    contract_id: str
    raw_text: str
    source_path: Path


# ---------------------------------------------------------------------------
# PDFLoader
# ---------------------------------------------------------------------------


class PDFLoader:
    """Loads PDF contracts from disk using PyMuPDF (``fitz``).

    Parameters
    ----------
    config:
        The validated pipeline configuration.  Two fields are used:

        * ``config.dataset_path`` — directory containing ``.pdf`` files.
        * ``config.max_contracts`` — maximum number of contracts to yield
          from :meth:`load_all`.

    Examples
    --------
    >>> from src.config_loader import PipelineConfig
    >>> config = PipelineConfig(dataset_path="data/cuad_contracts", max_contracts=10)
    >>> loader = PDFLoader(config)
    >>> for contract in loader.load_all():
    ...     print(contract.contract_id, len(contract.raw_text))
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialise the loader with the given pipeline configuration.

        Parameters
        ----------
        config:
            Validated :class:`~src.config_loader.PipelineConfig` instance.
        """
        self._config = config
        self._dataset_path = Path(config.dataset_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_one(self, pdf_path: Path) -> LoadedContract:
        """Extract text from a single PDF file and return a :class:`LoadedContract`.

        Text from all pages is concatenated in page order, separated by a
        newline character, producing the ``raw_text`` field.  The
        ``contract_id`` is derived from ``pdf_path.stem``.

        Parameters
        ----------
        pdf_path:
            Path to the PDF file to load.

        Returns
        -------
        LoadedContract
            The loaded contract with ``contract_id``, ``raw_text``, and
            ``source_path`` populated.

        Raises
        ------
        PDFReadError
            If PyMuPDF raises any exception while opening or reading the PDF
            (covers both :class:`fitz.FitzError` and any unexpected internal
            errors from the PDF-parsing code path).  Callers that need to
            handle corruption gracefully should catch this exception.
        PermissionError, FileNotFoundError, OSError
            Re-raised directly (not wrapped in :class:`PDFReadError`) so that
            non-corruption failures cause the pipeline to halt immediately.

        Notes
        -----
        ``PermissionError``, ``FileNotFoundError``, and other OS-level
        exceptions raised *before* PyMuPDF takes control of the file are
        **not** caught here — they propagate as-is to the caller.
        """
        contract_id = pdf_path.stem

        try:
            doc = fitz.open(str(pdf_path))
            try:
                pages_text = [page.get_text() for page in doc]
            finally:
                doc.close()
        except (PermissionError, FileNotFoundError, OSError):
            # Non-corruption I/O errors — let them propagate immediately so
            # the pipeline can halt, as required by requirement 1.3.
            raise
        except Exception as exc:
            # Catches fitz.FitzError and any other exception raised inside
            # PyMuPDF's open/iterate path, which signals a corrupted or
            # otherwise unreadable PDF.
            raise PDFReadError(
                f"Failed to read PDF '{pdf_path}': {exc}"
            ) from exc

        raw_text = "\n".join(pages_text)

        return LoadedContract(
            contract_id=contract_id,
            raw_text=raw_text,
            source_path=pdf_path,
        )

    def load_all(self) -> Iterator[LoadedContract]:
        """Yield :class:`LoadedContract` objects for every ``.pdf`` in the dataset directory.

        Discovery and iteration rules:

        1. Lists all entries in ``config.dataset_path``.
        2. Includes only files whose extension is *exactly* ``.pdf``
           (case-sensitive — ``.PDF`` is excluded).
        3. Files are processed in the order returned by the filesystem.
        4. Yields at most ``config.max_contracts`` contracts; stops early once
           that limit is reached.
        5. If :meth:`load_one` raises a :class:`PDFReadError`, logs an
           ``ERROR`` message containing the filename and skips that file;
           the pipeline continues with the next file.
        6. Any other exception (e.g., :class:`PermissionError`) is re-raised
           immediately, halting the pipeline.

        Yields
        ------
        LoadedContract
            One object per successfully loaded PDF file.

        Raises
        ------
        Any exception that is **not** a :class:`PDFReadError`
            Re-raised after any non-corruption error, causing the pipeline to
            halt.  Per requirement 1.3, only corruption errors are silently
            skipped.

        Notes
        -----
        The generator respects the ``max_contracts`` limit by tracking a
        counter and breaking out of the iteration loop once the limit is
        reached.  This means that corrupted files that are *skipped* do not
        count toward the limit.
        """
        dataset_dir = self._dataset_path
        max_contracts = self._config.max_contracts

        # Collect and sort PDF paths for deterministic ordering.
        try:
            all_entries = sorted(dataset_dir.iterdir())
        except FileNotFoundError:
            logger.error(
                "Dataset directory not found: '%s'. No contracts will be loaded.",
                dataset_dir,
            )
            return
        except PermissionError:
            logger.error(
                "Permission denied reading dataset directory: '%s'.", dataset_dir
            )
            raise

        # Filter to case-sensitive .pdf extension only (requirement 1.5).
        pdf_files = [p for p in all_entries if p.is_file() and p.suffix == ".pdf"]

        logger.info(
            "Found %d .pdf file(s) in '%s'; max_contracts=%d.",
            len(pdf_files),
            dataset_dir,
            max_contracts,
        )

        yielded = 0
        for pdf_path in pdf_files:
            if yielded >= max_contracts:
                logger.debug(
                    "Reached max_contracts limit (%d). Stopping early.", max_contracts
                )
                break

            try:
                contract = self.load_one(pdf_path)
            except PDFReadError as exc:
                # Requirement 1.3: log and skip corrupted files.
                logger.error(
                    "Skipping corrupted or unreadable PDF '%s': %s",
                    pdf_path.name,
                    exc,
                )
                continue
            except Exception:
                # Requirement 1.3: all other errors halt the pipeline.
                logger.exception(
                    "Unexpected error while loading '%s'. Halting pipeline.",
                    pdf_path.name,
                )
                raise

            logger.debug(
                "Loaded contract '%s' from '%s' (%d chars).",
                contract.contract_id,
                pdf_path.name,
                len(contract.raw_text),
            )
            yielded += 1
            yield contract

        logger.info("PDF loading complete. Yielded %d contract(s).", yielded)
