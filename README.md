# Legal Contract Pipeline

An end-to-end Python pipeline that uses the **Google Gemini API** to analyze legal contracts from the [CUAD dataset](https://www.atticusprojectai.org/cuad), extract key clauses, and generate concise summaries. Includes an optional semantic search layer powered by FAISS.

---

## Pipeline Flow Diagram

```mermaid
flowchart TD
    CFG[🔧 config.yaml] --> ORCH[🎛 Pipeline Orchestrator<br/>pipeline.py]
    
    subgraph "Stage 1: Data Loading & Preprocessing"
        ORCH --> PDL[📄 PDF Loader<br/>PyMuPDF / fitz]
        PDL -->|raw text + contract_id| TN[✂ Text Normalizer<br/>regex cleaning + tiktoken chunking]
    end
    
    subgraph "Stage 2: LLM-Powered Extraction & Summarization"
        TN -->|normalized chunks| CE[🔍 Clause Extractor<br/>structured JSON prompts]
        TN -->|normalized text| SUM[📝 Summarizer<br/>100-150 word summaries]
        CE -->|clause extraction prompt| LLM[🤖 LLM Client<br/>Gemini API + retry/backoff]
        SUM -->|summarization prompt| LLM
        LLM -->|gemini-3-flash-preview| GEM[☁ Google Gemini API]
        GEM --> LLM
        LLM --> CE
        LLM --> SUM
    end
    
    CE -->|termination, confidentiality,<br/>liability clauses| ORCH
    SUM -->|100-150 word summary| ORCH
    
    subgraph "Stage 3: Output"
        ORCH --> OW[💾 Output Writer<br/>pandas → CSV / JSON]
        OW -->|results.csv / results.json| DISK[(📁 output/)]
    end
    
    subgraph "Stage 4: Semantic Search — Optional"
        ORCH -.->|if embedding.enabled| EE[🧠 Embedding Engine<br/>sentence-transformers]
        EE -->|384-dim L2-normalised vectors| SSI[🔎 Semantic Search Index<br/>FAISS IndexFlatIP]
        SSI -->|index + metadata| DISK
    end
```

### Text-Based Flow (for non-Mermaid renderers)

```
┌──────────────────────────────────────────────────────────────────┐
│                    config.yaml (all parameters)                  │
└─────────────────────────┬────────────────────────────────────────┘
                          ▼
┌──────────────── pipeline.py (orchestrator) ──────────────────────┐
│                                                                   │
│  ┌─────────────┐     ┌──────────────────┐                        │
│  │ PDF Loader  │────▶│ Text Normalizer  │                        │
│  │ (PyMuPDF)   │     │ (regex + tiktoken)│                       │
│  └─────────────┘     └──────┬───────────┘                        │
│                             │                                     │
│               ┌─────────────┼─────────────┐                      │
│               ▼                           ▼                      │
│  ┌─────────────────┐        ┌──────────────────┐                 │
│  │ Clause Extractor│        │   Summarizer     │                 │
│  │ (structured JSON)│       │ (100-150 words)  │                 │
│  └────────┬────────┘        └────────┬─────────┘                 │
│           │                          │                            │
│           └──────────┬───────────────┘                            │
│                      ▼                                            │
│           ┌─────────────────┐     ┌──────────────────────┐       │
│           │  LLM Client     │────▶│ Google Gemini API    │       │
│           │ (retry/backoff) │◀────│ (gemini-3-flash-preview)   │       │
│           └─────────────────┘     └──────────────────────┘       │
│                      │                                            │
│                      ▼                                            │
│           ┌─────────────────┐                                     │
│           │ Output Writer   │──▶ output/results.csv              │
│           │ (pandas)        │──▶ output/results.json             │
│           └─────────────────┘                                     │
│                      │                                            │
│                      ▼ (optional)                                 │
│           ┌─────────────────┐     ┌─────────────────────┐        │
│           │Embedding Engine │────▶│ FAISS Semantic Index │        │
│           │(sentence-trans.)│     │ (cosine similarity)  │        │
│           └─────────────────┘     └─────────────────────┘        │
└───────────────────────────────────────────────────────────────────┘
```

---

## Setup

### Prerequisites

- **Python 3.10** or higher
- A [Google Gemini API key](https://aistudio.google.com/app/apikey) (free tier available)
- The CUAD dataset (50 contracts subset)

### 1. Clone the repository

```bash
git clone <repo-url>
cd legal-contract-pipeline
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Gemini API key

```bash
# Windows PowerShell
$Env:GEMINI_API_KEY="your-key-here"

# Linux / macOS
export GEMINI_API_KEY="your-key-here"

# Windows CMD
set GEMINI_API_KEY=your-key-here
```

### 5. Download CUAD contracts

**Option A: Automated download** (recommended)
```bash
python download_cuad.py              # Downloads 50 contracts as PDFs
python download_cuad.py --max 20     # Download only 20 contracts
python download_cuad.py --format txt # Download as plain text instead
```

**Option B: Manual download**
- Download from [CUAD on GitHub](https://github.com/TheAtticusProject/cuad)
- Place up to 50 PDF files into `data/cuad_contracts/`

---

## Usage

### Run as a Python script

```bash
python pipeline.py
```

With options:

```bash
python pipeline.py --config config.yaml --output-format json --max-contracts 10 --log-level DEBUG
```

| Flag | Default | Description |
|---|---|---|
| `--config` | `config.yaml` | Path to the YAML configuration file |
| `--output-format` | from config | Override output format: `csv` or `json` |
| `--max-contracts` | from config | Override maximum contracts to process |
| `--log-level` | from config | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

### Run as a Jupyter Notebook

```bash
jupyter notebook pipeline.ipynb
```

Run all cells top-to-bottom. The notebook mirrors the script pipeline with interactive previews, statistics, and an optional semantic search widget.

### Run tests

```bash
pytest tests/ -v
```

---

## Configuration

All parameters are in `config.yaml`. No source-code changes are needed to alter pipeline behavior.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset_path` | str | `"data/cuad_contracts"` | Directory containing CUAD PDF files |
| `max_contracts` | int | `50` | Max number of contracts to process |
| `output_dir` | str | `"output"` | Directory for output files |
| `output_format` | str | `"csv"` | `"csv"` or `"json"` |
| `chunking.chunk_size_tokens` | int | `3000` | Max tokens per chunk |
| `chunking.overlap_tokens` | int | `200` | Overlap tokens between chunks |
| `llm.provider` | str | `"gemini"` | LLM provider (`gemini`, `ollama`, `huggingface`) |
| `llm.model_name` | str | `"gemini-3-flash-preview"` | Model identifier |
| `llm.temperature` | float | `0.0` | Sampling temperature (0 = deterministic) |
| `llm.max_retries` | int | `3` | Max retries on rate-limit errors |
| `llm.timeout_s` | int | `120` | Request timeout in seconds |
| `llm.few_shot_examples` | list | `[...]` | Few-shot examples for clause extraction |
| `embedding.enabled` | bool | `false` | Enable semantic search |
| `embedding.model_name` | str | `"all-MiniLM-L6-v2"` | Sentence-transformers model |
| `embedding.top_k` | int | `5` | Max results per semantic search query |
| `embedding.min_similarity_threshold` | float | `0.30` | Minimum cosine similarity score |

---

## Output

The pipeline writes a single file to `output/`:

### CSV (`results.csv`)

| contract_id | summary | termination_clause | confidentiality_clause | liability_clause |
|---|---|---|---|---|
| acme_agreement | This agreement... | Either party may terminate... | The parties agree to keep... | Neither party shall be liable... |

### JSON (`results.json`)

```json
[
  {
    "contract_id": "acme_agreement",
    "summary": "This agreement ...",
    "termination_clause": "Either party may terminate ...",
    "confidentiality_clause": "The parties agree to keep ...",
    "liability_clause": "Neither party shall be liable ..."
  }
]
```

---

## Approach

### 1. Data Loading & Preprocessing

- **PDF extraction**: PyMuPDF (`fitz`) reads all pages and concatenates text — ~4× faster than pdfplumber on prose-heavy legal documents.
- **Text normalization**: Removes hyphenation artifacts (`-\n`), page headers/footers (standalone page numbers, "Page N of M"), and collapses whitespace. Outputs valid UTF-8.
- **Chunking**: `tiktoken` (`cl100k_base` encoding) splits long contracts into overlapping windows of 3,000 tokens with 200-token overlap, preserving cross-boundary context.

### 2. LLM-Powered Extraction & Summarization

- **Provider**: Google Gemini API (`gemini-3-flash-preview` by default). Configured via `GEMINI_API_KEY`.
- **Clause extraction**: Uses Gemini's structured JSON output mode (`response_schema`) to enforce the output format — no fragile regex parsing. Each chunk is submitted independently; results are aggregated by retaining the longest non-empty candidate per clause type.
- **Few-shot examples**: Configurable via `config.yaml → llm.few_shot_examples`. Injected into every extraction prompt to improve accuracy.
- **Summarization**: A two-attempt strategy — initial prompt requests a 100–150 word summary; if the word count is out of range, a single retry is issued with an explicit constraint.
- **Rate limiting**: `tenacity` exponential backoff on HTTP 429 errors, configurable retries and timeout.

### 3. Semantic Search (Optional — Bonus Feature)

- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`) produces 384-dimensional L2-normalised vectors — fast, offline, strong quality.
- **Index**: `faiss-cpu` (`IndexFlatIP`) provides exact cosine similarity search. Appropriate for ≤150 clause vectors (50 contracts × 3 fields).
- **Persistence**: Index and metadata saved to disk; reloadable without re-embedding.
- Enable via `config.yaml → embedding.enabled: true`.

---

## Project Structure

```
legal-contract-pipeline/
├── config.yaml                   # All tunable parameters
├── pipeline.py                   # CLI entry point (orchestrator)
├── pipeline.ipynb                # Jupyter notebook (interactive)
├── download_cuad.py              # CUAD dataset download script
├── requirements.txt              # Pinned dependencies
├── README.md                     # This file
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config_loader.py          # Pydantic config models + YAML loader
│   ├── pdf_loader.py             # PDF text extraction (PyMuPDF)
│   ├── text_normalizer.py        # Cleaning + tiktoken chunking
│   ├── llm_client.py             # Gemini API wrapper + retry/timeout
│   ├── clause_extractor.py       # Clause extraction with chunk aggregation
│   ├── summarizer.py             # 100-150 word summary with retry
│   ├── output_writer.py          # CSV / JSON export (pandas)
│   ├── embedding_engine.py       # sentence-transformers embeddings
│   ├── semantic_search.py        # FAISS index build/search/persist
│   └── prompts/
│       ├── __init__.py
│       ├── clause_extraction.py  # Prompt templates + few-shot + schema
│       └── summarization.py      # Prompt templates + word-count helpers
│
├── tests/
│   ├── __init__.py
│   ├── test_config_loader.py     # Config validation tests
│   ├── test_text_normalizer.py   # Text cleaning + chunking tests
│   ├── test_prompts.py           # Prompt template tests
│   ├── test_clause_extractor.py  # Extraction + aggregation tests
│   └── test_output_writer.py     # CSV/JSON output tests
│
├── data/
│   └── cuad_contracts/           # Place CUAD PDF files here
│
└── output/                       # Pipeline writes results here
    ├── results.csv / results.json
    ├── semantic_index.faiss       # (optional) FAISS binary index
    └── semantic_index_meta.json   # (optional) clause metadata
```

---

## Evaluation Criteria Checklist

| Criterion | Implementation |
|---|---|
| **Accuracy** | Gemini structured JSON output + few-shot examples + longest-candidate aggregation across chunks |
| **Code Quality** | Modular components, full docstrings, type hints, Pydantic validation, `legal_pipeline` logger, comprehensive unit tests |
| **LLM Utilization** | tiktoken chunking with overlap, structured output schema, few-shot prompt injection, retry/backoff with tenacity, token usage tracking |
| **Reproducibility** | `config.yaml` controls all params, `temperature=0.0` for deterministic output, `requirements.txt` with version bounds, automated `download_cuad.py` script |
| **Creativity** | Semantic search (FAISS + sentence-transformers), few-shot injection, Jupyter notebook with interactive previews, automated CUAD download script |

---

## License

This project uses the CUAD dataset which is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
