"""
output_writer.py
================
Serializes pipeline results to a structured CSV or JSON file.

Public API
----------
- ``ContractRecord``  – dataclass holding the five per-contract fields.
- ``OutputWriter``    – writes a list of ``ContractRecord`` objects to disk.

Requirements satisfied: 5.1, 5.2, 5.3, 5.4, 5.5
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config_loader import PipelineConfig

# Shared logger used by all pipeline components.
logger = logging.getLogger("legal_pipeline")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ContractRecord:
    """A single processed contract's extracted data ready for export.

    Fields are defined in the canonical column order required by the output
    schema (Requirement 5.1).

    Attributes
    ----------
    contract_id:
        Unique identifier derived from the source PDF filename stem.
    summary:
        100–150 word plain-English summary of the contract.
    termination_clause:
        Verbatim excerpt describing termination conditions, or ``""`` if
        not found.
    confidentiality_clause:
        Verbatim excerpt describing non-disclosure obligations, or ``""`` if
        not found.
    liability_clause:
        Verbatim excerpt describing each party's legal exposure, or ``""`` if
        not found.
    """

    contract_id: str
    summary: str
    termination_clause: str
    confidentiality_clause: str
    liability_clause: str


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


class OutputWriter:
    """Writes a list of :class:`ContractRecord` objects to a CSV or JSON file.

    The output format and destination directory are both read from the
    pipeline configuration at construction time; no arguments are needed
    when calling :meth:`write`.

    Parameters
    ----------
    config:
        Fully validated :class:`~src.config_loader.PipelineConfig` instance.
        Relevant fields:

        - ``config.output_dir``    – parent directory for the output file.
        - ``config.output_format`` – either ``"csv"`` or ``"json"``.

    Examples
    --------
    >>> writer = OutputWriter(config)
    >>> path = writer.write(records)
    >>> print(path)  # e.g. Path("output/results.csv")
    """

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def write(self, records: list[ContractRecord]) -> Path:
        """Serialize *records* to the configured output file.

        Behaviour summary:

        1. Determines the output path: ``{config.output_dir}/results.csv`` or
           ``results.json`` depending on ``config.output_format``.
        2. Creates the output directory (and any missing parents) if it does
           not already exist.
        3. If a file already exists at the target path, logs a ``WARNING``
           before overwriting it (Requirement 5.4).
        4. Converts the records to a :class:`pandas.DataFrame` and writes it:

           - **CSV** – :meth:`pandas.DataFrame.to_csv` with
             ``index=False, encoding="utf-8"`` (Requirement 5.2, 5.5).
           - **JSON** – :meth:`pandas.DataFrame.to_json` with
             ``orient="records", force_ascii=False``; the resulting string is
             written as UTF-8 bytes explicitly (Requirement 5.2, 5.5).

        5. Returns the :class:`~pathlib.Path` of the written file
           (Requirement 5.3).

        Parameters
        ----------
        records:
            List of :class:`ContractRecord` instances to serialize.  An empty
            list produces a valid but empty output file (header row for CSV,
            empty JSON array for JSON).

        Returns
        -------
        Path
            Absolute-or-relative path to the file that was written.

        Raises
        ------
        ValueError
            If ``config.output_format`` is not ``"csv"`` or ``"json"``.
        OSError
            If the output directory cannot be created or the file cannot be
            written (e.g. permission error).
        """
        output_format: str = self._config.output_format
        output_dir = Path(self._config.output_dir)

        # Determine file extension and full output path.
        if output_format == "csv":
            filename = "results.csv"
        elif output_format == "json":
            filename = "results.json"
        else:
            raise ValueError(
                f"Unsupported output_format '{output_format}'. "
                "Must be 'csv' or 'json'."
            )

        output_path = output_dir / filename

        # Create the output directory (parents included) if it does not exist.
        output_dir.mkdir(parents=True, exist_ok=True)

        # Warn before overwriting an existing file (Requirement 5.4).
        if output_path.exists():
            logger.warning(
                "Output file already exists and will be overwritten: '%s'",
                output_path,
            )

        # Build a DataFrame from the list of records.
        df = pd.DataFrame([self._record_to_dict(r) for r in records])

        # Write in the selected format.
        if output_format == "csv":
            self._write_csv(df, output_path)
        else:
            self._write_json(df, output_path)

        logger.info(
            "Wrote %d record(s) to '%s' (format: %s).",
            len(records),
            output_path,
            output_format,
        )

        return output_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _record_to_dict(record: ContractRecord) -> dict:
        """Convert a :class:`ContractRecord` to a plain dict.

        The key order matches the canonical column order specified in
        Requirement 5.1: ``contract_id``, ``summary``, ``termination_clause``,
        ``confidentiality_clause``, ``liability_clause``.

        Parameters
        ----------
        record:
            The :class:`ContractRecord` to convert.

        Returns
        -------
        dict
            Ordered dictionary representation of the record.
        """
        return {
            "contract_id": record.contract_id,
            "summary": record.summary,
            "termination_clause": record.termination_clause,
            "confidentiality_clause": record.confidentiality_clause,
            "liability_clause": record.liability_clause,
        }

    @staticmethod
    def _write_csv(df: pd.DataFrame, path: Path) -> None:
        """Write *df* to *path* as a UTF-8 CSV without the row index.

        Parameters
        ----------
        df:
            DataFrame to serialize.
        path:
            Destination file path.
        """
        df.to_csv(path, index=False, encoding="utf-8")

    @staticmethod
    def _write_json(df: pd.DataFrame, path: Path) -> None:
        """Write *df* to *path* as a UTF-8 JSON array (``orient="records"``).

        The JSON string is obtained from :meth:`pandas.DataFrame.to_json` with
        ``force_ascii=False`` so that non-ASCII characters (e.g. accented
        letters in contract text) are preserved.  The string is then encoded
        and written as raw UTF-8 bytes to guarantee the encoding at the file
        level (Requirement 5.5).

        Parameters
        ----------
        df:
            DataFrame to serialize.
        path:
            Destination file path.
        """
        json_str: str = df.to_json(orient="records", force_ascii=False)
        path.write_bytes(json_str.encode("utf-8"))
