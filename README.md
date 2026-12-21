# MedIntel: ask questions about your lab reports

[![tests](https://github.com/BLAZEERT123/medical-report-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/BLAZEERT123/medical-report-platform/actions/workflows/tests.yml)

Upload a lab report as a PDF or phone photo. MedIntel reads the values, flags what is out of range, tracks changes across reports, and answers questions with a citation for every fact. When the evidence isn't there, it says so.

**The main design rule: the LLM reads and explains, Python decides.** Every number the LLM extracts is checked against the report text, and flags, unit conversions and trends are computed in code.

![A grounded answer with its evidence](docs/screenshots/qa-grounded.png)

## Results

Measured on 30 synthetic lab reports (6 fictional patients, 3 lab layouts, 197 values) with `gemini-3.1-flash-lite`. The blind questions were written without access to the retrieval code or the development questions.

| What | Result |
|---|---|
| Lab values read correctly, digital PDFs | **197 / 197** |
| Lab values read correctly, noisy photos not used for tuning | **194 / 197 (98.5%)** |
| Right evidence in the top 3, 60 blind questions | **93.3%** |
| Unanswerable questions refused, 20 blind questions, two runs | **19 and 20 of 20** |
| Correct value quoted, 60 blind questions | **86.7%** |
| Citations to evidence that was never retrieved | **0** |

**Why hybrid search?** Recall@3 on the same 60 blind questions:

| Vector only | BM25 only | Hybrid | Hybrid + query intent |
|---|---|---|---|
| 68.3% | 76.7% | 86.7% | **93.3%** |

## How it works

```mermaid
flowchart TD
    A[PDF or photo] --> B{Has its own text?}
    B -- yes --> C[pypdf]
    B -- no --> D[Straighten, remove table lines, Tesseract OCR]
    C --> E[LLM extracts values as JSON]
    D --> E
    E --> F[Python verifies each value, unit and range against the text]
    F --> G[Standard names and units, flags, trends]
    G --> H[(SQLite)]
    G --> I[(Chroma: one chunk per test result)]
    M[MedlinePlus pages] --> R[(Chroma: medical references)]

    Q[Question] --> S[Hybrid search: vectors + BM25, merged by rank]
    I --> S
    R --> S
    S --> T{Relevant evidence?}
    T -- no --> U[Refuse]
    T -- yes --> V[LLM answers from numbered evidence only]
    V --> W[Python checks citations and numbers]
```

- **Verification.** A value counts only if it appears after that test's name in the source text and isn't just a copy of the reference range. Unverified values are shown with a warning and left out of search and trends.
- **Units.** `Hb 64 g/L` and `Hb 6.4 g/dL` become the same measurement, so trends work across labs. Indian formats such as `lakhs/cumm` and `1,50,000` are supported.
- **Hybrid retrieval.** Embeddings match meaning ("sugar levels"), BM25 matches exact terms ("HbA1c"). [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) merges the two lists by rank. Simple rules handle time, such as "latest", "in March 2026" or "over time".
- **Grounding.** Weak evidence means no LLM call. Otherwise the model must cite evidence ids, and an answer is marked grounded only if its citations exist and its numbers appear in the cited text.
- **Patient isolation.** Search, trends and the visit brief are filtered by patient profile.

## Screenshots

| | |
|---|---|
| ![Critical value detected](docs/screenshots/upload.png) | ![Extracted tests](docs/screenshots/results-table.png) |
| ![Refusing to guess](docs/screenshots/qa-refused.png) | ![Trends](docs/screenshots/trends.png) |

## Run it

You need a [Gemini API key](https://aistudio.google.com). Embeddings run locally.

```bash
git clone https://github.com/BLAZEERT123/medical-report-platform.git
cd medical-report-platform
cp .env.example .env          # add your GEMINI_API_KEY
docker compose up --build     # then open http://localhost:5173
```

The first start takes a few minutes: it downloads the reference pages and builds the index. To try it without a real report, run `python scripts/generate_eval_dataset.py` and upload a file from `eval/dataset/files/`.

<details>
<summary>Run without Docker</summary>

Needs Python 3.13, Node 24, [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and [Poppler](https://github.com/oschwartz10612/poppler-windows/releases). If those two aren't on your PATH, set `TESSERACT_CMD` and `POPPLER_PATH` in `.env`.

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/index_reference_corpus.py
python -m uvicorn backend.main:app --port 8000

# in a second terminal
cd frontend-web && npm install && npm run dev
```
</details>

## Reproduce the numbers

```bash
python -m pytest -q
python scripts/generate_eval_dataset.py
python scripts/index_reference_corpus.py
python scripts/eval_retrieval.py --questions qa_heldout_v2.json     # no LLM calls
python scripts/eval_extraction.py --fresh-photos                    # ~30 LLM calls
python scripts/eval_qa.py --questions qa_heldout_v2.json            # ~80 LLM calls
```

Saved results are in [eval/results](eval/results), and the dataset is described in [eval/dataset](eval/dataset/README.md).

## Limitations

- The reports are synthetic. Accuracy on real reports has not been measured.
- "2 months back" can return a real result from the wrong date. "Last month" and "March 2026" work.
- Very short or Hinglish questions are sometimes refused.
- The same report uploaded as both a PDF and a photo counts twice, because duplicates are detected by file.
- If OCR itself misreads a digit, verification can't catch it, because it compares against the OCR text.
- This is a local demo with no login. Report text is sent to the LLM provider, so don't upload real medical data unless you're comfortable with that.
- It explains reports and does not give medical advice.

## Stack

FastAPI, LangChain, Gemini, ChromaDB, BM25, sentence-transformers, SQLite, Pandas, Tesseract, React, Docker.

## Credits

Reference content comes from [MedlinePlus](https://medlineplus.gov), U.S. National Library of Medicine. The follow-up question rewriting was inspired by [Medical-RAG-Chatbot](https://github.com/Ratnesh-181998/Medical-RAG-Chatbot).

[MIT License](LICENSE)
