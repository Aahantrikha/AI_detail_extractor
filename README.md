# Legal Contract Clause Extraction Pipeline

A Python research pipeline that reads CUAD contract PDFs, extracts termination, confidentiality, and liability clauses with a Google Gemini model, creates short summaries, and writes CSV or JSON output. It can also build a FAISS index over extracted clauses for semantic search.

## How it works

1. Read PDFs from the configured dataset directory with PyMuPDF.
2. Normalize the extracted text and split long contracts into overlapping token chunks.
3. Send each chunk to Gemini for structured clause extraction; summarize the normalized contract separately.
4. Save the result after each processed contract so an interrupted run can resume.
5. When enabled, embed extracted clauses with Sentence Transformers and persist a FAISS index.

The default configuration processes up to 50 PDFs from `data/cuad_contracts/`. The pipeline consumes PDF files only; the downloader's optional `--format txt` output is not read by the current PDF loader.

## Requirements

- Python 3.10 or later.
- A Google Gemini API key.
- The project dependencies in `requirements.txt`.
- CUAD contract PDFs. The project includes a downloader for a subset of the public [CUAD dataset](https://www.atticusprojectai.org/cuad/), which contains commercial contracts annotated for legal NLP research.

The dependency file uses minimum version bounds rather than exact pinned versions.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Set the API key in the current shell. Keep it private and do not commit it.

PowerShell:

```powershell
$Env:GEMINI_API_KEY = "your-key"
```

macOS/Linux:

```bash
export GEMINI_API_KEY="your-key"
```

## Download CUAD PDFs

From the repository root:

```bash
python download_cuad.py
```

By default, the script downloads and converts up to 50 CUAD contracts to PDFs under `data/cuad_contracts/`. Use `--max N` to change the number. The downloader also has `--format txt`, but the pipeline loader currently filters for `.pdf` files only.

You can also place machine-readable PDF contracts in the directory set by `dataset_path` in `config.yaml`.

## Run the pipeline

```bash
python pipeline.py
```

The default run uses `config.yaml`, requires `GEMINI_API_KEY`, and writes `output/results.csv`. Example overrides:

```bash
python pipeline.py --config config.yaml --output-format json --max-contracts 10 --log-level DEBUG
```

CLI options:

| Option | Purpose |
|---|---|
| `--config PATH` | Select a YAML config file |
| `--output-format csv|json` | Override the configured output format |
| `--max-contracts N` | Limit the number of input PDFs |
| `--log-level LEVEL` | Set `DEBUG`, `INFO`, `WARNING`, or `ERROR` |
| `--rate-limit-delay SECONDS` | Pause between extraction and summary calls; defaults to 3 seconds |

The notebook `pipeline.ipynb` is also included.

## Configuration

Key settings in `config.yaml`:

| Setting | Current default | Description |
|---|---|---|
| `dataset_path` | `data/cuad_contracts` | Input directory; loader reads `.pdf` files |
| `max_contracts` | `50` | Maximum PDFs in one run |
| `output_dir` | `output` | Output directory |
| `output_format` | `csv` | `csv` or `json` |
| `chunking.chunk_size_tokens` | `3000` | Chunk size |
| `chunking.overlap_tokens` | `200` | Overlap between chunks |
| `llm.model_name` | `gemini-flash-lite-latest` | Model sent to the Gemini API |
| `llm.temperature` | `0.0` | Sampling temperature |
| `embedding.enabled` | `true` | Build the optional clause index |
| `embedding.model_name` | `all-MiniLM-L6-v2` | Sentence Transformers embedding model |

The config schema accepts provider and fallback fields for Gemini, Ollama, and Hugging Face, but the current `LLMClient` implementation always initializes and calls Google Gemini. Alternate-provider and fallback settings are not implemented in the active client. Use Gemini with `GEMINI_API_KEY`.

## Outputs and semantic search

The output writer creates one file according to `output_format`:

- `output/results.csv`
- `output/results.json`

When `embedding.enabled` is true, the pipeline also builds a local FAISS index and metadata files under `output/semantic_index`. The index is for the extracted termination, confidentiality, and liability clauses; it is separate from the CSV/JSON export.

Generated clause selections and summaries are model output. Review them against the source contract; this project is not legal advice and does not replace attorney review.

## Data handling

Contract text is included in prompts sent to Google Gemini. Do not process confidential or sensitive agreements unless your organization has approved that data transfer and the applicable provider settings. The optional embedding model runs locally after installation.

## Tests

Tests are in `tests/` and use pytest:

```bash
pytest tests/ -v
```

They were not run as part of this documentation-only review.

## Repository layout

```text
.
├── config.yaml
├── pipeline.py
├── pipeline.ipynb
├── download_cuad.py
├── requirements.txt
├── src/                 # Loader, normalization, extraction, summary, output, embeddings
├── src/prompts/         # Extraction and summary prompts
├── tests/
├── data/cuad_contracts/ # Downloaded input PDFs (ignored by Git)
└── output/              # Generated results/index (ignored by Git)
```

## Licensing

The CUAD dataset has its own license and terms; see the [CUAD project page](https://www.atticusprojectai.org/cuad/). No separate repository-level `LICENSE` file was found, so the license for this pipeline code is not specified in the checkout.
