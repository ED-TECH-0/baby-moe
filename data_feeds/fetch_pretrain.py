#!/usr/bin/env python3
"""
Fetch verified pre-training data for Agan's Phase 1 (PRE-TRAINING).

Downloads:
- TinyStories (small, configurable subset) - children's stories, clean English
- Project Gutenberg public-domain books (physics, math, classic literature)

Cleans all text to ASCII, writes one document per file in ./data_feeds/pretrain/.
Never ships copyrighted text - all sources are public domain or openly licensed.

Usage:
    python3 data_feeds/fetch_pretrain.py [--tinystories-mb 50] [--gutenberg-books 5]
"""

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: `datasets` library not installed. Run: pip install datasets")
    sys.exit(1)

PRETRAIN_DIR = Path(__file__).parent / "pretrain"
GUTENBERG_DIR = Path(__file__).parent / "gutenberg"

# Public domain Project Gutenberg book IDs (physics, math, science classics)
# These are all public domain (published before 1929 in the US)
GUTENBERG_BOOKS = {
    # Mathematics / Physics / Science
    "28513": "Euclid_Elements",           # Euclid's Elements (geometry)
    "33283": "Newton_Opticks",            # Newton's Opticks
    "34769": "Faraday_Chemical_History",  # Faraday's Chemical History of a Candle
    "14623": "Darwin_Origin",             # Darwin's Origin of Species
    "38022": "Poincare_Science_Hypothesis",  # Poincare - Science and Hypothesis
    "13221": "Einstein_Relativity",       # Einstein - Relativity (1920 translation)
    "30159": "Planck_Origin_Quantum_Theory", # Planck - Origin of Quantum Theory
    "35478": "Fermi_Thermodynamics",      # Fermi - Thermodynamics
}

# TinyStories dataset on Hugging Face
TINYSTORIES_DATASET = "roneneldan/TinyStories"
TINYSTORIES_CONFIG = "default"


def clean_to_ascii(text: str) -> str:
    """Strip non-ASCII characters and normalize whitespace."""
    # Replace common non-ASCII punctuation with ASCII equivalents
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...",
        "\u00a0": " ", "\u200b": "", "\ufeff": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    # Keep only ASCII printable + newline + tab
    text = "".join(c if ord(c) < 128 and (c.isprintable() or c in "\n\t") else " " for c in text)
    # Collapse multiple spaces but preserve newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def doc_hash(text: str) -> str:
    """Deterministic hash for document-level validation split."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fetch_tinystories(max_mb: int = 50) -> list[str]:
    """Download TinyStories stories, return list of cleaned documents."""
    print(f"Fetching TinyStories (up to {max_mb} MB)...")
    docs = []
    try:
        ds = load_dataset(TINYSTORIES_DATASET, split="train", streaming=True)
        total_bytes = 0
        max_bytes = max_mb * 1024 * 1024
        for item in ds:
            text = item.get("text", "")
            text = clean_to_ascii(text)
            if len(text) < 50:
                continue
            docs.append(text)
            total_bytes += len(text.encode("utf-8"))
            if total_bytes >= max_bytes:
                break
        print(f"  Got {len(docs)} TinyStories documents (~{total_bytes/1e6:.1f} MB)")
    except Exception as e:
        print(f"  ERROR fetching TinyStories: {e}")
    return docs


def fetch_gutenberg(num_books: int = 5) -> list[str]:
    """Download public-domain Project Gutenberg books by ID."""
    print(f"Fetching {num_books} Project Gutenberg books...")
    docs = []
    selected = list(GUTENBERG_BOOKS.items())[:num_books]
    for book_id, name in selected:
        try:
            # Try loading from HF gutenberg dataset
            ds = load_dataset("project_eugenius/segregated_gutenberg", split="train", streaming=True)
            found = False
            for item in ds:
                if str(item.get("gutenberg_id", "")) == book_id:
                    text = item.get("text", "")
                    text = clean_to_ascii(text)
                    if len(text) > 1000:
                        docs.append(text)
                        print(f"  Got {name} (Gutenberg ID {book_id})")
                        found = True
                    break
            if not found:
                print(f"  WARNING: Could not find Gutenberg book {book_id} ({name})")
        except Exception as e:
            print(f"  ERROR fetching Gutenberg book {book_id} ({name}): {e}")
    print(f"  Got {len(docs)} Gutenberg documents")
    return docs


def save_docs(docs: list[str], out_dir: Path, val_frac: float = 0.02):
    """Save documents to out_dir, one file per document.
    
    Documents are named: <hash>_train.txt or <hash>_val.txt based on deterministic
    document hash so the train/val split is stable across runs.
    """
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


def main():
    parser = argparse.ArgumentParser(description="Fetch verified pre-training data for Agan")
    parser.add_argument("--tinystories-mb", type=int, default=50, help="Max MB of TinyStories")
    parser.add_argument("--gutenberg-books", type=int, default=5, help="Number of Gutenberg books")
    parser.add_argument("--val-frac", type=float, default=0.02, help="Validation split fraction")
    args = parser.parse_args()

    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    GUTENBERG_DIR.mkdir(parents=True, exist_ok=True)

    all_docs = []
    all_docs.extend(fetch_tinystories(args.tinystories_mb))
    all_docs.extend(fetch_gutenberg(args.gutenberg_books))

    # Shuffle with deterministic seed
    import random
    random.seed(42)
    random.shuffle(all_docs)

    save_docs(all_docs, PRETRAIN_DIR, args.val_frac)
    print(f"\nTotal: {len(all_docs)} documents saved to {PRETRAIN_DIR}")
    print("\nNext: run pre-training with:")
    print("  source env.sh")
    print("  ./target/release/baby-moe train --phase pretrain --data-dir ./data_feeds --checkpoint-dir ./checkpoints_pretrain")


if __name__ == "__main__":
    main()
