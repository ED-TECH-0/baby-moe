#!/usr/bin/env python3
"""
Fetch verified training data from the internet for Agan's curriculum.

Downloads from high-quality, verified sources and formats as
`User: ...\nAI: ...` pairs separated by blank lines.

Sources:
- FineWeb-Edu: filtered educational web content
- OpenHermes 2.5: verified instruction-tuning completions
- MetaMathQA: verified mathematical reasoning
- Wikipedia: verified factual content

Only samples that pass basic quality filters are saved.
"""

import json
import os
import random
import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: `datasets` library not installed. Run: pip install datasets")
    sys.exit(1)

DATA_DIR = Path(__file__).parent
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# --- Quality filters ---

def is_valid_instruction(text: str) -> bool:
    """Check if a text sample is suitable for training."""
    if not text or len(text.strip()) < 10:
        return False
    if len(text) > 2000:
        return False
    # Must contain some alphabetic content
    if not any(c.isalpha() for c in text):
        return False
    # No excessive repetition
    words = text.split()
    if len(words) > 5 and len(set(words)) < len(words) * 0.3:
        return False
    return True


def format_sample(user: str, ai: str) -> str:
    """Format a single training sample in Agan's format."""
    user = user.strip().replace("\n", " ")
    ai = ai.strip().replace("\n", " ")
    return f"User: {user}\nAI: {ai}"


def save_samples(samples: list[str], filepath: Path):
    """Save samples to a file, appending if it exists."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if filepath.exists() else "w"
    with open(filepath, mode, encoding="utf-8") as f:
        if mode == "a":
            f.write("\n")
        for s in samples:
            f.write(s + "\n\n")


# --- Stage 1: Chat / conversation ---

def fetch_stage1_chat(n_samples: int = 500) -> list[str]:
    """Fetch conversational samples from OpenHermes 2.5."""
    print(f"Fetching {n_samples} stage-1 chat samples from OpenHermes 2.5...")
    try:
        ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
        samples = []
        for item in ds:
            conv = item.get("conversations", [])
            if len(conv) >= 2:
                user = conv[0].get("value", "")
                ai = conv[1].get("value", "")
                if is_valid_instruction(user) and is_valid_instruction(ai):
                    samples.append(format_sample(user, ai))
                    if len(samples) >= n_samples:
                        break
        print(f"  Got {len(samples)} stage-1 samples")
        return samples
    except Exception as e:
        print(f"  Error fetching OpenHermes: {e}")
        return []


# --- Stage 2: Logic / reasoning ---

def fetch_stage2_logic(n_samples: int = 200) -> list[str]:
    """Fetch logic/reasoning samples from multiple sources."""
    print(f"Fetching {n_samples} stage-2 logic samples...")
    samples = []

    # From MetaMathQA (verified math reasoning)
    try:
        ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        for item in ds:
            query = item.get("query", "")
            response = item.get("response", "")
            if is_valid_instruction(query) and is_valid_instruction(response):
                samples.append(format_sample(query, response))
                if len(samples) >= n_samples // 2:
                    break
        print(f"  Got {len(samples)} from MetaMathQA")
    except Exception as e:
        print(f"  Error fetching MetaMathQA: {e}")

    # From OpenHermes for general reasoning
    remaining = n_samples - len(samples)
    if remaining > 0:
        try:
            ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
            for item in ds:
                conv = item.get("conversations", [])
                if len(conv) >= 2:
                    user = conv[0].get("value", "")
                    ai = conv[1].get("value", "")
                    # Look for reasoning/math keywords
                    if any(k in user.lower() for k in ["solve", "calculate", "logic", "reason", "if", "then"]):
                        if is_valid_instruction(user) and is_valid_instruction(ai):
                            samples.append(format_sample(user, ai))
                            if len(samples) >= n_samples:
                                break
            print(f"  Got {len(samples)} total stage-2 samples")
        except Exception as e:
            print(f"  Error fetching OpenHermes for stage 2: {e}")

    return samples[:n_samples]


# --- Stage 3: Arithmetic / math ---

def fetch_stage3_math(n_samples: int = 2000) -> list[str]:
    """Fetch verified arithmetic and math samples."""
    print(f"Fetching {n_samples} stage-3 math samples from MetaMathQA...")
    samples = []
    try:
        ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        for item in ds:
            query = item.get("query", "")
            response = item.get("response", "")
            if is_valid_instruction(query) and is_valid_instruction(response):
                samples.append(format_sample(query, response))
                if len(samples) >= n_samples:
                    break
        print(f"  Got {len(samples)} stage-3 samples")
    except Exception as e:
        print(f"  Error fetching MetaMathQA: {e}")
    return samples


# --- Wikipedia factual (for stage 1 general knowledge) ---

def fetch_wikipedia(n_samples: int = 300) -> list[str]:
    """Fetch verified factual content from Wikipedia."""
    print(f"Fetching {n_samples} Wikipedia samples...")
    samples = []
    try:
        ds = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)
        for item in ds:
            text = item.get("text", "")
            title = item.get("title", "")
            if is_valid_instruction(text):
                # Create Q&A pairs from Wikipedia content
                user = f"What is {title}?"
                # Take first 2-3 sentences as answer
                sentences = text.split(". ")[:3]
                ai = ". ".join(sentences) + "."
                if is_valid_instruction(ai):
                    samples.append(format_sample(user, ai))
                    if len(samples) >= n_samples:
                        break
        print(f"  Got {len(samples)} Wikipedia samples")
    except Exception as e:
        print(f"  Error fetching Wikipedia: {e}")
    return samples


# --- Main ---

def main():
    # Parse arguments
    import argparse
    parser = argparse.ArgumentParser(description="Fetch verified training data for Agan")
    parser.add_argument("--stage1", type=int, default=500, help="Stage 1 chat samples")
    parser.add_argument("--stage2", type=int, default=200, help="Stage 2 logic samples")
    parser.add_argument("--stage3", type=int, default=2000, help="Stage 3 math samples")
    parser.add_argument("--wiki", type=int, default=300, help="Wikipedia factual samples")
    parser.add_argument("--all", action="store_true", help="Fetch all stages")
    args = parser.parse_args()

    if args.all or not any([args.stage1, args.stage2, args.stage3, args.wiki]):
        args.stage1 = 500
        args.stage2 = 200
        args.stage3 = 2000
        args.wiki = 300

    all_samples = []

    if args.stage1 > 0:
        samples = fetch_stage1_chat(args.stage1)
        save_samples(samples, DATA_DIR / "stage1_basic.txt")
        all_samples.extend(samples)

    if args.stage2 > 0:
        samples = fetch_stage2_logic(args.stage2)
        save_samples(samples, DATA_DIR / "stage2_context.txt")
        all_samples.extend(samples)

    if args.stage3 > 0:
        samples = fetch_stage3_math(args.stage3)
        save_samples(samples, DATA_DIR / "stage3_logic.txt")
        all_samples.extend(samples)

    if args.wiki > 0:
        samples = fetch_wikipedia(args.wiki)
        # Wikipedia goes to stage 1 (general knowledge)
        save_samples(samples, DATA_DIR / "stage1_basic.txt")
        all_samples.extend(samples)

    print(f"\nTotal samples fetched: {len(all_samples)}")
    print(f"Data saved to: {DATA_DIR}")
    print("\nNext steps:")
    print("  source env.sh")
    print("  ./target/release/baby-moe train --stage all --stage-epochs 3 --steps-per-epoch 500")


if __name__ == "__main__":
    main()
