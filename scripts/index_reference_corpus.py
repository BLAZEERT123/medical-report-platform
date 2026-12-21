"""
Build the reference corpus (Store B) from MedlinePlus.

MedlinePlus is the U.S. National Library of Medicine's patient-education site.
We use one page per lab test the app understands, plus a few condition pages.
Every chunk keeps its real page URL, so every [S#] citation can be checked.

Pages are cached in data/reference_cache/ the first time they are fetched, so
re-indexing and evaluations are reproducible. Use --refresh to re-download.

Run from the project root:
    python scripts/index_reference_corpus.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.services import chroma_service  # noqa: E402

CACHE_DIR = ROOT / "data" / "reference_cache"
BASE = "https://medlineplus.gov/"

# (id, path) — lab-test pages cover the tests in backend/services/normalize.py
PAGES = [
    ("hemoglobin", "lab-tests/hemoglobin-test/"),
    ("cbc", "lab-tests/complete-blood-count-cbc/"),
    ("wbc", "lab-tests/white-blood-count-wbc/"),
    ("platelets", "lab-tests/platelet-tests/"),
    ("rbc", "lab-tests/red-blood-cell-rbc-count/"),
    ("hematocrit", "lab-tests/hematocrit-test/"),
    ("glucose", "lab-tests/blood-glucose-test/"),
    ("hba1c", "lab-tests/hemoglobin-a1c-hba1c-test/"),
    ("creatinine", "lab-tests/creatinine-test/"),
    ("bun", "lab-tests/bun-blood-urea-nitrogen/"),
    ("electrolytes", "lab-tests/electrolyte-panel/"),
    ("potassium", "lab-tests/potassium-blood-test/"),
    ("sodium", "lab-tests/sodium-blood-test/"),
    ("chloride", "lab-tests/chloride-blood-test/"),
    ("uric_acid", "lab-tests/uric-acid-test/"),
    ("cholesterol_levels", "lab-tests/cholesterol-levels/"),
    ("triglycerides", "lab-tests/triglycerides-test/"),
    ("liver_function", "lab-tests/liver-function-tests/"),
    ("alt", "lab-tests/alt-blood-test/"),
    ("ast", "lab-tests/ast-test/"),
    ("bilirubin", "lab-tests/bilirubin-blood-test/"),
    ("tsh", "lab-tests/tsh-thyroid-stimulating-hormone-test/"),
    ("vitamin_d", "lab-tests/vitamin-d-test/"),
    ("vitamin_b", "lab-tests/vitamin-b-test/"),
    ("pt_inr", "lab-tests/prothrombin-time-test-and-inr-ptinr/"),
    ("anemia", "anemia.html"),
    ("diabetes", "diabetes.html"),
    ("prediabetes", "prediabetes.html"),
    ("cholesterol", "cholesterol.html"),
    ("ldl", "ldlthebadcholesterol.html"),
    ("hdl", "hdlthegoodcholesterol.html"),
    ("kidney_diseases", "kidneydiseases.html"),
    ("thyroid_diseases", "thyroiddiseases.html"),
    ("liver_diseases", "liverdiseases.html"),
    ("platelet_disorders", "plateletdisorders.html"),
    ("vitamin_d_topic", "vitamind.html"),
]

# Sections after these headings are link lists / citations, not content
_STOP_HEADINGS = ("references", "related health topics", "related medical tests",
                  "learn more", "start here", "find an expert", "clinical trials",
                  "journal articles", "patient handouts", "related issues")


def extract_text(html: str) -> tuple[str, str]:
    """Return (title, text) built from headings, paragraphs and list items.
    Walking block elements keeps sentences whole (MedlinePlus wraps many words
    in links, which plain get_text() would break into separate lines)."""
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else "MedlinePlus")
    # Lab-test pages keep content in <article>; condition pages in #topic-summary
    root = soup.find(id="topic-summary") or soup.find("article") or soup.find("main") or soup.body
    for tag in root.find_all(["script", "style", "nav", "aside", "footer"]):
        tag.decompose()

    blocks: list[str] = []
    for el in root.find_all(["h2", "h3", "p", "li"]):
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        text = re.sub(r"\s+([,.;:)])", r"\1", text)
        if not text or "enable JavaScript" in text:
            continue
        if el.name in ("h2", "h3"):
            if text.lower().startswith(_STOP_HEADINGS):
                break
            blocks.append(f"\n{text}")          # heading starts a new paragraph
        elif el.name == "li":
            if el.find_parent(["li"]) is None:   # skip nested duplicates
                blocks.append(f"- {text}")
        else:
            blocks.append(text)

    body = "\n".join(blocks)
    body = re.sub(r"\n(?=[^\n-])", "\n\n", body)   # every heading/paragraph = its own paragraph
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return title, body


def fetch(page_id: str, path: str, refresh: bool) -> dict | None:
    cache = CACHE_DIR / f"{page_id}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    url = BASE + path
    try:
        resp = httpx.get(url, timeout=20.0, follow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0 (educational lab-report project)"})
        resp.raise_for_status()
    except Exception as exc:
        print(f"  ! could not fetch {url}: {exc}")
        return None
    title, text = extract_text(resp.text)
    doc = {"id": page_id, "title": title, "url": url, "text": text,
           "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    time.sleep(0.5)  # be polite to the server
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download cached pages")
    args = parser.parse_args()

    # Rebuild from scratch so removed pages never linger in the index
    client = chroma_service._get_client()
    name = get_settings().reference_collection
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    total = 0
    for page_id, path in PAGES:
        doc = fetch(page_id, path, args.refresh)
        if not doc or len(doc["text"]) < 200:
            print(f"  - skipped {page_id} (no content)")
            continue
        n = chroma_service.index_reference_article(doc["text"], doc["title"], doc["url"], page_id)
        total += n
        print(f"  + {doc['title']:<55} {n:>3} chunks")
    print(f"\nReference corpus: {total} chunks from MedlinePlus")


if __name__ == "__main__":
    main()
