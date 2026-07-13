"""
download_cuad.py
================
Downloads a subset (default 50) of CUAD contracts from the Atticus Project
GitHub repository and places them into ``data/cuad_contracts/``.

The CUAD dataset stores contract text as ``.txt`` files and annotated data as
JSON.  This script downloads the raw full-text contracts from the official
GitHub repository and converts them to minimal PDF files using PyMuPDF so that
the main pipeline can process them with ``PDFLoader``.

Usage
-----
    python download_cuad.py
    python download_cuad.py --max 20
    python download_cuad.py --format txt   # keep as .txt (skip PDF conversion)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The CUAD Hugging Face dataset provides contract texts via the dataset viewer
# API.  We'll use the GitHub raw files from the official repo.
CUAD_GITHUB_BASE = (
    "https://raw.githubusercontent.com/TheAtticusProject/cuad/main/"
)

# List of contract file paths in CUAD v1 (relative to repo root).
# We fetch the master JSON to discover available contracts.
CUAD_JSON_URL = (
    "https://huggingface.co/datasets/theatticusproject/cuad/resolve/main/"
    "CUAD_v1/CUAD_v1.json"
)

DEFAULT_OUTPUT_DIR = Path("data/cuad_contracts")
DEFAULT_MAX = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fetch_json(url: str) -> dict:
    """Fetch and parse a JSON URL."""
    print(f"Fetching CUAD metadata from:\n  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "cuad-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_contract_texts(cuad_data: dict, max_contracts: int) -> list[dict]:
    """
    Extract unique contract titles and their full text from the SQuAD-format
    CUAD JSON.

    Each entry in ``cuad_data["data"]`` is one contract with a ``title`` and
    a list of ``paragraphs``, where each paragraph has a ``context`` field
    containing a portion of the contract text.

    Returns a list of dicts: [{"title": ..., "text": ...}, ...]
    """
    contracts = []
    seen_titles: set[str] = set()

    for entry in cuad_data.get("data", []):
        title = entry.get("title", "").strip()
        if not title or title in seen_titles:
            continue

        # Concatenate all paragraph contexts for the full contract text
        paragraphs = entry.get("paragraphs", [])
        full_text = "\n\n".join(
            p.get("context", "") for p in paragraphs if p.get("context")
        )

        if not full_text.strip():
            continue

        seen_titles.add(title)
        contracts.append({"title": title, "text": full_text})

        if len(contracts) >= max_contracts:
            break

    return contracts


def sanitise_filename(title: str) -> str:
    """Convert a contract title to a safe filename stem."""
    # Replace problematic characters
    safe = title.replace("/", "_").replace("\\", "_").replace(":", "_")
    safe = safe.replace('"', "").replace("'", "").replace("?", "")
    safe = safe.replace("<", "").replace(">", "").replace("|", "")
    safe = safe.replace("*", "").replace("\n", " ").strip()
    # Collapse whitespace and limit length
    safe = "_".join(safe.split())
    return safe[:120] if safe else "unknown_contract"


def save_as_txt(text: str, path: Path) -> None:
    """Save contract text as a plain UTF-8 .txt file."""
    path.write_text(text, encoding="utf-8")


def save_as_pdf(text: str, path: Path) -> None:
    """
    Create a minimal single-column PDF from plain text using PyMuPDF.

    This produces a machine-readable PDF that ``PDFLoader.load_one()`` can
    extract text from via ``page.get_text()``.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print(
            "ERROR: PyMuPDF is not installed.  Run: pip install PyMuPDF\n"
            "       Or use --format txt to save as plain text instead."
        )
        sys.exit(1)

    doc = fitz.open()  # new empty document

    # Page dimensions: A4 (595 × 842 points)
    width, height = 595, 842
    margin = 50
    usable_width = width - 2 * margin
    font_size = 9
    line_height = font_size * 1.35
    max_lines_per_page = int((height - 2 * margin) / line_height)

    # Split text into lines, wrapping long lines
    raw_lines = text.split("\n")
    wrapped_lines: list[str] = []
    chars_per_line = int(usable_width / (font_size * 0.5))  # rough estimate

    for line in raw_lines:
        if len(line) <= chars_per_line:
            wrapped_lines.append(line)
        else:
            # Simple word-wrapping
            words = line.split()
            current = ""
            for word in words:
                if len(current) + len(word) + 1 <= chars_per_line:
                    current = f"{current} {word}" if current else word
                else:
                    wrapped_lines.append(current)
                    current = word
            if current:
                wrapped_lines.append(current)

    # Write lines to pages
    line_idx = 0
    while line_idx < len(wrapped_lines):
        page = doc.new_page(width=width, height=height)
        y = margin
        for _ in range(max_lines_per_page):
            if line_idx >= len(wrapped_lines):
                break
            page.insert_text(
                (margin, y),
                wrapped_lines[line_idx],
                fontsize=font_size,
                fontname="helv",
            )
            y += line_height
            line_idx += 1

    doc.save(str(path))
    doc.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a subset of CUAD contracts for the pipeline."
    )
    parser.add_argument(
        "--max",
        type=int,
        default=DEFAULT_MAX,
        help=f"Maximum number of contracts to download (default: {DEFAULT_MAX}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--format",
        choices=["pdf", "txt"],
        default="pdf",
        help="Output file format (default: pdf).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Fetch the CUAD SQuAD-format JSON
    try:
        cuad_data = fetch_json(CUAD_JSON_URL)
    except Exception as exc:
        print(f"ERROR: Failed to fetch CUAD data: {exc}")
        sys.exit(1)

    # Step 2: Extract contract texts
    contracts = extract_contract_texts(cuad_data, args.max)
    print(f"\nExtracted {len(contracts)} unique contracts from CUAD dataset.")

    if not contracts:
        print("No contracts found.  Check the CUAD JSON URL.")
        sys.exit(1)

    # Step 3: Save each contract
    ext = f".{args.format}"
    save_fn = save_as_pdf if args.format == "pdf" else save_as_txt

    for i, contract in enumerate(contracts, start=1):
        filename = sanitise_filename(contract["title"]) + ext
        filepath = output_dir / filename

        if filepath.exists():
            print(f"  [{i}/{len(contracts)}] SKIP (exists): {filename}")
            continue

        try:
            save_fn(contract["text"], filepath)
            print(f"  [{i}/{len(contracts)}] Saved: {filename}")
        except Exception as exc:
            print(f"  [{i}/{len(contracts)}] ERROR saving {filename}: {exc}")

    print(f"\n✓ Done. {len(contracts)} contract(s) saved to: {output_dir}/")


if __name__ == "__main__":
    main()
