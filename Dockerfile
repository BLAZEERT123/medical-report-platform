# Backend: FastAPI + Tesseract OCR + local embeddings
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch first: the default Linux build pulls in gigabytes of GPU libraries
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the first question is fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY backend ./backend
COPY scripts ./scripts

EXPOSE 8000
# First start downloads the MedlinePlus pages and builds the reference index
CMD ["sh", "-c", "[ -d data/reference_cache ] || python scripts/index_reference_corpus.py; exec uvicorn backend.main:app --host 0.0.0.0 --port 8000"]
