# Medical Report Intelligence Platform


A production-quality medical report analysis platform that extracts structured clinical data from uploaded PDFs and images, explains findings in plain language, and answers follow-up questions with grounded, cited responses. It combines information from your personal report data with trusted medical references (like MedlinePlus and WHO).

It exists to help patients quickly understand their medical reports, translating complex medical jargon into easy-to-understand explanations while highlighting critical or abnormal values, without relying on LLMs to make medical decisions.

## Screenshots

![Platform Overview](frontend-web/src/assets/hero.png)
*(A quick look at the MedIntel platform)*

![Upload Screen](frontend-web/src/assets/upload-screen.png)
*(Upload your medical reports for analysis)*

![Q&A Interface](frontend-web/src/assets/qa-screen.png)
*(Ask questions and see the exact sources retrieved by the system)*
## Table of Contents
- [Evaluation & Metrics](#evaluation--metrics)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Tests](#tests)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Evaluation & Metrics

Four defensible, interview-ready numbers — each derived from code you can run:

| # | Metric | Result | How to reproduce |
|---|--------|--------|-----------------|
| 1 | **Clinical flagging accuracy** | **100%** (90/90 test cases) | `pytest tests/test_flagging.py -v` |
| 2 | **OCR field-extraction accuracy** | **100%** (24/24 field checks across 3 reports, measured) | `python scripts/eval_extraction.py` |
| 3 | **Retrieval Precision@5** | **76%** on 15 realistic clinical Q&A queries (measured) | `python scripts/eval_retrieval.py` |
| 4 | **Vector-search latency (p50 / p95)** | **p50=16ms / p95=18ms** per store (measured, 20 queries) | `python scripts/eval_latency.py` |

### Resume Bullets

```
• 100% rule-based flagging accuracy across 90 test cases covering 8 biomarkers
  (Hemoglobin, HbA1c, Glucose, Potassium, Sodium, Creatinine, Platelets, WBC)
  -- verified: pytest tests/test_flagging.py → 90/90 passed

• 100% field-extraction accuracy across 3 synthetic lab reports (24/24 checks),
  fields: patient, date, report type, lab name, doctor + 3 key test values each
  -- verified: python scripts/eval_extraction.py -> 24/24 correct

• 76% Precision@5 on 15 realistic clinical Q&A queries across a hybrid RAG
  system (personal report store + MedlinePlus/WHO reference corpus)
  -- verified: python scripts/eval_retrieval.py → 76.0% measured

• Median vector-search latency 16ms (p95 18ms) per store across 20 queries,
  instrumented via @timed decorator on all hot paths
  -- verified: python scripts/eval_latency.py → p50=16ms, p95=18ms
```

### Running the Evals

```bash
# Metric 1 — Flagging accuracy (pure Python, no API key needed)
pytest tests/test_flagging.py -v

# Metric 2 — OCR field-extraction accuracy (requires LLM API key + synthetic PDFs)
python scripts/generate_sample_reports.py   # one-time setup
python scripts/eval_extraction.py

# Metric 3 — Retrieval Precision@5 (requires indexed ChromaDB stores)
python scripts/index_reference_corpus.py    # one-time setup
python scripts/eval_retrieval.py

# Metric 4 — Latency benchmark (offline, no LLM calls)
python scripts/eval_latency.py
```

## Features

- **OCR + Extraction:** Uses Tesseract OCR and LangChain to reliably extract structured data (JSON) from medical reports.
- **Rule-based Flagging:** Uses pure Python logic (not LLMs) to accurately flag results as NORMAL, BORDERLINE, ABNORMAL, or CRITICAL.
- **Plain-language Summary:** An LLM narrates and explains pre-computed flagged findings in easy-to-understand language.
- **Hybrid RAG Q&A:** Retrieves context from a personal report store and a medical reference store (MedlinePlus/WHO) to answer questions.
- **Longitudinal Trend Analysis:** Track changes in your biomarker levels (like HbA1c, Cholesterol, etc.) across multiple reports over time using interactive visualizations.
- **Retrieval Inspector:** See the exact chunks retrieved from both vector stores before the LLM generates an answer.
- **Citation Grounding:** Every generated answer cites its sources inline.
- **Guardrails:** Refuses to answer if no context is found, ensuring it doesn't hallucinate medical advice.

## Architecture
The platform is split into a robust FastAPI Python backend and a modern React Vite frontend. 
Data is extracted using OCR, parsed via LangChain, and queried using ChromaDB for Retrieval-Augmented Generation (RAG).

## Installation

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** & **npm**
- **Tesseract OCR:** 
  - Windows: [Download installer](https://github.com/UB-Mannheim/tesseract/wiki)
  - Linux: `sudo apt install tesseract-ocr`
  - macOS: `brew install tesseract`
- **Poppler** (for PDF support):
  - Windows: [Download binaries](https://github.com/oschwartz10612/poppler-windows/releases) and add `bin/` to PATH.
  - Linux: `sudo apt install poppler-utils`
  - macOS: `brew install poppler`

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/BLAZEERT123/medical-report-platform.git
   cd medical-report-platform
   ```

2. **Setup the Backend:**
   ```bash
   # Create and activate virtual environment (optional but recommended)
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   
   # Install dependencies
   pip install -r requirements.txt
   ```

3. **Setup the Frontend:**
   ```bash
   cd frontend-web
   npm install
   ```

## Configuration

1. Copy the example environment file in the root directory:
   ```bash
   cp .env.example .env
   ```

2. Edit the `.env` file with your configuration:
   ```env
   # Required for LLM usage
   OPENAI_API_KEY=sk-your-openai-api-key
   
   # Or use 'local' to avoid OpenAI costs for embeddings
   EMBEDDING_PROVIDER=local
   
   # Model selection (e.g. gpt-4o-mini)
   LLM_MODEL=gpt-4o-mini
   
   # OCR threshold below which a warning is displayed
   OCR_CONFIDENCE_THRESHOLD=70
   ```

## Usage

You can easily get both the backend and frontend running using the available tools, or manually via the terminal.

### 1. Initialize reference data (First time only)
Generate synthetic reports and index reference corpora so the RAG has data to search against.
```bash
# From project root
python scripts/generate_sample_reports.py
python scripts/index_reference_corpus.py
```

### 2. Start the Backend
```bash
# From project root
python -m backend.main
# The API will be available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

### 3. Start the Frontend
In a new terminal window:
```bash
cd frontend-web
npm run dev
# The React UI will be available at http://localhost:5173
```

Open the frontend URL in your browser, upload a PDF/Image of a medical report, and explore the extracted data, summary, and Q&A features.

## Tests

The rule-based flagging suite covers **90 parametrised test cases** across 8 biomarkers and prints a live accuracy summary at the end of every run:

```bash
# From project root (venv active)
pytest tests/test_flagging.py -v
# ====================== Flagging accuracy: 90/90 = 100.0% ======================
```

For the full evaluation suite (OCR extraction, retrieval precision, latency), see the [Evaluation & Metrics](#evaluation--metrics) section above.

## Contributing
We welcome contributions! Feel free to open issues or submit pull requests for enhancements, bug fixes, or new features.

## License
This project is licensed under the MIT License.

## Acknowledgments
- Tesseract OCR for text extraction
- Streamlit (previous UI iteration) and React (current UI)
- LangChain for RAG workflows
