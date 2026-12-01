#!/usr/bin/env python3
"""
Fetch verified math & physics training data for Agan using direct HTTP.

Sources:
- Project Gutenberg public domain books (math/physics classics)
- Wikipedia math/physics articles (CC BY-SA)
- arXiv abstracts (open access)

Cleans to ASCII, writes one document per file in ./data_feeds/math_physics/.
Deterministic 2% validation split by document hash.

Usage:
    python3 data_feeds/fetch_math_physics.py [--wiki-articles 1000] [--arxiv-abstracts 500] [--gutenberg-books 5]
"""

import argparse
import hashlib
import re
import sys
import time
import urllib.request
import urllib.parse
import json
from pathlib import Path

try:
    import requests
except ImportError:
    print("Installing requests...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests", "--quiet"])
    import requests

MATH_PHYSICS_DIR = Path(__file__).parent / "math_physics"

# Public domain Project Gutenberg book IDs (math/physics/science, pre-1929)
GUTENBERG_BOOKS = {
    "28513": "Euclid_Elements",           # Euclid - Elements (geometry)
    "33283": "Newton_Opticks",            # Newton - Opticks
    "34769": "Faraday_Chemical_History",  # Faraday - Chemical History of a Candle
    "13221": "Darwin_Origin",             # Darwin - Origin of Species
    "38022": "Poincare_Science_Hypothesis",  # Poincare - Science and Hypothesis
    "30159": "Planck_Origin_Quantum_Theory", # Planck - Origin of Quantum Theory
    "35478": "Fermi_Thermodynamics",      # Fermi - Thermodynamics
}

# Wikipedia math/physics article titles
WIKIPEDIA_TOPICS = [
    "Mathematics", "Physics", "Algebra", "Geometry", "Calculus",
    "Trigonometry", "Statistics", "Probability", "Number theory",
    "Classical mechanics", "Quantum mechanics", "Thermodynamics",
    "Electromagnetism", "Optics", "Relativity", "Astronomy",
    "Chemistry", "Biology", "Computer science", "Logic",
    "Set theory", "Topology", "Differential equations",
    "Linear algebra", "Complex analysis", "Real analysis",
    "Newton's laws of motion", "Einstein field equations",
    "Schrödinger equation", "Maxwell's equations",
    "Fourier transform", "Laplace transform",
    "Pythagorean theorem", "Fermat's Last Theorem",
    "Prime number theorem", "Riemann hypothesis",
    "Euler's formula", "Gaussian integral",
    "Navier-Stokes equations", "Black hole", "Big Bang",
    "Quantum entanglement", "General relativity",
    "Special relativity", "Atomic theory", "Molecule",
    "Cell biology", "Genetics", "Evolution",
]

def clean_to_ascii(text: str) -> str:
    """Strip non-ASCII characters and normalize whitespace."""
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...",
        "\u00a0": " ", "\u200b": "", "\ufeff": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = "".join(c if ord(c) < 128 and (c.isprintable() or c in "\n\t") else " " for c in text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def save_docs(docs: list[str], out_dir: Path, val_frac: float = 0.02):
    out_dir.mkdir(parents=True, exist_ok=True)
    train_count = 0
    val_count = 0
    for doc in docs:
        if len(doc) < 50:
            continue
        h = doc_hash(doc)
        suffix = "_val.txt" if int(h[:8], 16) % 100 < int(val_frac * 100) else "_train.txt"
        path = out_dir / f"{h}{suffix}"
        path.write_text(doc, encoding="ascii")
        if suffix == "_val.txt":
            val_count += 1
        else:
            train_count += 1
    print(f"  Saved {train_count} train + {val_count} val documents to {out_dir}")
    return train_count + val_count

def fetch_wikipedia(n_articles: int = 1000) -> list[str]:
    """Fetch math/physics articles from Wikipedia API."""
    print(f"Fetching {n_articles} Wikipedia math/physics articles...")
    docs = []
    session = requests.Session()
    session.headers.update({"User-Agent": "Agan-MathPhysicsTrainer/1.0 (educational)"})
    for topic in WIKIPEDIA_TOPICS[:n_articles]:
        try:
            url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(topic)
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                continue
            data = resp.json()
            extract = data.get("extract", "")
            title = data.get("title", topic)
            if len(extract) < 100:
                continue
            text = clean_to_ascii(f"Title: {title}\n\n{extract}")
            docs.append(text)
            if len(docs) >= n_articles:
                break
            time.sleep(0.1)  # be polite
        except Exception as e:
            continue
    print(f"  Got {len(docs)} Wikipedia articles")
    return docs

def fetch_arxiv_abstracts(n_abstracts: int = 500) -> list[str]:
    """Fetch arXiv math/physics abstracts via API."""
    print(f"Fetching {n_abstracts} arXiv math/physics abstracts...")
    docs = []
    categories = ["math", "physics", "stat", "astro-ph", "gr-qc", "hep-th", "hep-ph", "nucl-th", "quant-ph", "nlin"]
    for cat in categories:
        try:
            url = f"https://export.arxiv.org/api/query?search_query=cat:{cat}.*&start=0&max_results={n_abstracts//len(categories)+10}&sortBy=submittedDate&sortOrder=descending"
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            # Parse XML simply
            text = resp.text
            # Extract abstracts
            entries = re.findall(r'<entry>.*?</entry>', text, re.DOTALL)
            for entry in entries:
                abs_match = re.search(r'<summary>(.*?)</summary>', entry, re.DOTALL)
                title_match = re.search(r'<title>(.*?)</title>', entry, re.DOTALL)
                if abs_match and title_match:
                    abstract = re.sub(r'\s+', ' ', abs_match.group(1)).strip()
                    title = re.sub(r'\s+', ' ', title_match.group(1)).strip()
                    full = f"Title: {title}\n\nAbstract: {abstract}"
                    full = clean_to_ascii(full)
                    if len(full) > 50:
                        docs.append(full)
                        if len(docs) >= n_abstracts:
                            break
            if len(docs) >= n_abstracts:
                break
            time.sleep(0.5)
        except Exception as e:
            continue
    print(f"  Got {len(docs)} arXiv abstracts")
    return docs

def fetch_gutenberg(num_books: int = 5) -> list[str]:
    """Fetch public domain Project Gutenberg books by ID."""
    print(f"Fetching {num_books} Project Gutenberg math/physics books...")
    docs = []
    session = requests.Session()
    session.headers.update({"User-Agent": "Agan-MathPhysicsTrainer/1.0 (educational)"})
    for book_id, name in list(GUTENBERG_BOOKS.items())[:num_books]:
        try:
            # Try multiple Gutenberg mirrors
            for url in [
                f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
                f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
            ]:
                try:
                    resp = session.get(url, timeout=15)
                    if resp.status_code == 200 and len(resp.text) > 1000:
                        text = resp.text
                        # Strip Gutenberg header/footer
                        start = text.find("*** START OF")
                        end = text.find("*** END OF")
                        if start != -1 and end != -1:
                            text = text[start:end]
                        text = clean_to_ascii(text)
                        if len(text) > 1000:
                            docs.append(text)
                            print(f"  Got {name} (Gutenberg ID {book_id})")
                            break
                except Exception:
                    continue
            time.sleep(0.5)
        except Exception as e:
            print(f"  ERROR fetching Gutenberg book {book_id} ({name}): {e}")
    print(f"  Got {len(docs)} Gutenberg documents")
    return docs

def main():
    parser = argparse.ArgumentParser(description="Fetch verified math & physics data for Agan")
    parser.add_argument("--wiki-articles", type=int, default=1000, help="Wikipedia articles")
    parser.add_argument("--arxiv-abstracts", type=int, default=500, help="arXiv abstracts")
    parser.add_argument("--gutenberg-books", type=int, default=5, help="Gutenberg books")
    parser.add_argument("--val-frac", type=float, default=0.02, help="Validation split fraction")
    args = parser.parse_args()

    MATH_PHYSICS_DIR.mkdir(parents=True, exist_ok=True)

    all_docs = []
    all_docs.extend(fetch_wikipedia(args.wiki_articles))
    all_docs.extend(fetch_arxiv_abstracts(args.arxiv_abstracts))
    all_docs.extend(fetch_gutenberg(args.gutenberg_books))

    import random
    random.seed(42)
    random.shuffle(all_docs)

    total = save_docs(all_docs, MATH_PHYSICS_DIR, args.val_frac)
    print(f"\nTotal: {total} documents saved to {MATH_PHYSICS_DIR}")
    print("\nNext: run pre-training on math/physics data:")
    print("  source env.sh")
    print("  ./target/release/baby-moe train --phase pretrain --data-dir ./data_feeds --checkpoint-dir ./checkpoints_math_physics")

if __name__ == "__main__":
    main()
