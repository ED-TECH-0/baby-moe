#!/usr/bin/env python3
"""Distill an open-weight teacher model into Agan's byte-level training format.

Agan keeps its own (randomly initialised) weights; this script only copies the
teacher's *text output*, never its tensors. That is the only kind of transfer
that works across different architectures and tokenizers.

Teacher is any OpenAI-compatible chat endpoint (llama-server, Unsloth Studio,
vLLM, Ollama). Example:

    # start a teacher (Unsloth's bundled llama.cpp build, CUDA 13 runtime)
    BIN=$HOME/.unsloth/llama.cpp/build/bin
    NVLIB=$HOME/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/nvidia/cu13/lib
    LD_LIBRARY_PATH=$BIN:$NVLIB \
      $BIN/llama-server -m "$HOME/Documents/models LLM/Qwen_Qwen3.5-4B-Q4_K_M.gguf" \
      --alias teacher -c 8192 -ngl 99 -np 2 --host 127.0.0.1 --port 8090 \
      --api-key sk-agan-teacher

    # generate, then compile into data_feeds/
    python3 data_feeds/fetch_distill.py generate --target 1000
    python3 data_feeds/fetch_distill.py compile

Outputs (consumed by the existing training pipeline):
    data_feeds/pretrain/distill_prose_*_train.txt -> pretrain documents
    data_feeds/stage2_distill.txt             -> SFT multi-turn/chat blocks

Resumable: every finished sample is appended to data_feeds/distill/raw.jsonl
and skipped on the next run.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "distill"
RAW = OUT_DIR / "raw.jsonl"
PRETRAIN_DIR = ROOT / "pretrain"
STAGE2 = ROOT / "stage2_distill.txt"

DEFAULT_ENDPOINT = os.environ.get("TEACHER_ENDPOINT", "http://127.0.0.1:8090/v1")
DEFAULT_MODEL = os.environ.get("TEACHER_MODEL", "teacher")
DEFAULT_KEY = os.environ.get("TEACHER_KEY", "sk-agan-teacher")

SYSTEM = (
    "You are a concise, accurate tutor writing training data for a small "
    "language model. Answer in plain ASCII sentences. Never use markdown, "
    "bullet points, code blocks, emoji, or LaTeX. Never mention that you are "
    "an AI or that you are generating data."
)

DIALOGUE_SYSTEM = (
    "You write short, friendly study dialogues. Use exactly the format\n"
    "User: <question>\n"
    "AI: <answer>\n"
    "with no other labels, no markdown and no blank line inside the dialogue. "
    "Each AI answer is at most two sentences of plain ASCII."
)

# --------------------------------------------------------------------------
# Prompt bank
# --------------------------------------------------------------------------

MATH_TOPICS = [
    "addition", "subtraction", "multiplication", "division", "fractions",
    "decimals", "percentages", "ratios and proportions", "negative numbers",
    "order of operations", "variables", "linear equations", "slope",
    "quadratic equations", "the quadratic formula", "polynomials",
    "exponents", "scientific notation", "square roots", "logarithms",
    "sequences", "arithmetic series", "limits", "derivatives", "the chain rule",
    "the product rule", "maxima and minima", "integrals", "the area under a curve",
    "vectors", "the dot product", "matrices", "determinants", "eigenvalues",
    "probability", "conditional probability", "Bayes theorem", "expected value",
    "variance", "the normal distribution", "permutations", "combinations",
    "sets and subsets", "mathematical induction", "proof by contradiction",
    "prime numbers", "modular arithmetic", "the greatest common divisor",
    "the Euclidean algorithm", "triangles", "circles", "the Pythagorean theorem",
    "sine and cosine", "radians", "the unit circle", "coordinate geometry",
    "conic sections", "complex numbers", "Euler's formula", "differential equations",
    "Fourier series", "standard deviation", "correlation", "linear regression",
    "hypothesis testing", "big-O notation", "recursion", "sorting algorithms",
    "graphs and networks", "dynamic programming",
]

PHYSICS_TOPICS = [
    "Newton's first law", "Newton's second law", "Newton's third law",
    "momentum", "impulse", "kinetic energy", "potential energy",
    "conservation of energy", "work in physics", "power", "friction",
    "gravity", "circular motion", "centripetal force", "torque",
    "angular momentum", "oscillations", "springs and Hooke's law", "waves",
    "wavelength and frequency", "sound waves", "the Doppler effect", "light",
    "reflection", "refraction", "lenses", "interference", "diffraction",
    "electric charge", "Coulomb's law", "the electric field", "electric potential",
    "capacitance", "electric current", "resistance", "Ohm's law",
    "series and parallel circuits", "the magnetic field", "electromagnetic induction",
    "Faraday's law", "Maxwell's equations", "electromagnetic waves",
    "temperature and heat", "entropy", "the first law of thermodynamics",
    "the second law of thermodynamics", "the ideal gas law", "pressure",
    "buoyancy", "fluid dynamics", "Bernoulli's principle", "quantum mechanics",
    "the wavefunction", "the uncertainty principle", "the photoelectric effect",
    "atomic structure", "nuclear decay", "half-life", "special relativity",
    "time dilation", "mass-energy equivalence", "black holes", "dark matter",
    "the standard model", "semiconductors", "superconductors",
]

ENGLISH_TOPICS = [
    "nouns", "verbs", "adjectives", "adverbs", "prepositions", "conjunctions",
    "sentence structure", "subject-verb agreement", "verb tenses",
    "active and passive voice", "punctuation", "commas", "apostrophes",
    "capitalization", "paragraphs", "topic sentences", "essay structure",
    "building an argument", "using evidence", "writing a summary",
    "paraphrasing", "synonyms", "antonyms", "common idioms", "prefixes",
    "suffixes", "word roots", "spelling rules", "reading comprehension",
    "making inferences", "finding the main idea", "figurative language",
    "metaphors", "similes", "personification", "tone", "audience",
    "formal and informal writing",
]

CS_TOPICS = [
    "what an algorithm is", "binary numbers", "variables in programming",
    "loops", "conditionals", "functions", "recursion", "arrays", "linked lists",
    "stacks and queues", "hash tables", "binary search", "merge sort",
    "time complexity", "memory addresses", "pointers", "the call stack",
    "compilers and interpreters", "what an operating system does",
    "how the internet works", "IP addresses", "TCP versus UDP", "HTTP requests",
    "public key cryptography", "hashing passwords", "databases and indexes",
    "what a neural network is", "gradient descent", "overfitting",
    "the difference between AI and machine learning",
]

PROSE_TEMPLATES = [
    "Explain {topic} in three short sentences for a complete beginner.",
    "Describe {topic} in plain words, with one everyday example.",
    "What is {topic}? Answer in two or three short sentences.",
    "Give a beginner a short, correct explanation of {topic}.",
]

CHAT_SEEDS = [
    "Hello!", "Hi there.", "Good morning.", "Good night.", "How are you?",
    "What is your name?", "Who made you?", "What can you do?",
    "Can you help me study?", "I am feeling sad today.",
    "I am nervous about my exam.", "I failed a test and feel bad.",
    "I do not understand my homework.", "I keep forgetting what I study.",
    "How can I focus better?", "How much should I sleep before an exam?",
    "Should I study at night or in the morning?", "How do I stop procrastinating?",
    "I want to learn programming.", "I want to get better at math.",
    "Which is better, reading or watching videos?", "How do I take good notes?",
    "How can I remember formulas?", "What should I do when I feel stuck?",
    "Can you give me a study plan for one week?", "I am bored.",
    "Tell me something interesting about space.", "Why is the sky blue?",
    "Why does ice float?", "How do airplanes fly?", "What is electricity?",
    "Why do we dream?", "How do computers store data?", "What is the internet?",
    "Is it okay to make mistakes?", "How do I ask a good question?",
    "Thank you!", "That was helpful.", "I am confused.", "Can you explain that again?",
    "What is the best way to practice?", "How long should I study each day?",
    "I feel like giving up.", "How do I deal with stress?",
    "What is a good hobby?", "How do I make friends?",
    "What should I eat before studying?", "Does music help studying?",
    "How do I prepare for an interview?", "What is a good daily routine?",
]

DIALOGUE_TOPICS = [
    "solving a linear equation", "adding fractions", "understanding percentages",
    "Newton's second law", "why objects fall", "how a battery works",
    "what entropy means", "how waves carry energy", "why the sky is blue",
    "how to write a clear paragraph", "the difference between its and it's",
    "how to use commas", "what a variable is in programming",
    "how a loop works", "what recursion means", "how binary search works",
    "what a function is in math", "how probability works",
    "the difference between speed and velocity", "what density means",
    "how to convert units", "how to check an answer", "how to study effectively",
    "how to take notes from a textbook", "how to prepare for a math test",
    "what a derivative measures", "what an integral measures",
    "how to read a graph", "what a matrix is", "how to solve a word problem",
]


def build_jobs(target: int, seed: int) -> list[dict]:
    """Deterministic, de-duplicated list of generation jobs."""
    rng = random.Random(seed)
    jobs: list[dict] = []

    # 1. Prose explanations (math / physics / english / cs) -> pretrain docs.
    topics = (
        [(t, "math") for t in MATH_TOPICS]
        + [(t, "physics") for t in PHYSICS_TOPICS]
        + [(t, "english") for t in ENGLISH_TOPICS]
        + [(t, "cs") for t in CS_TOPICS]
    )
    for topic, area in topics:
        for template in PROSE_TEMPLATES[:2]:
            jobs.append({
                "kind": "prose",
                "area": area,
                "topic": topic,
                "prompt": template.format(topic=topic),
                "system": SYSTEM,
                "max_tokens": 120,
            })

    # 2. Topic questions in chat form -> SFT blocks with real subject content.
    for topic, area in topics:
        question = f"Explain {topic}."
        jobs.append({
            "kind": "chat",
            "area": area,
            "topic": question,
            "prompt": (
                f"A student asks: \"{question}\" Answer accurately in two short "
                "sentences, without repeating the question."
            ),
            "system": SYSTEM,
            "max_tokens": 100,
        })

    # 3. Single-turn everyday chat -> SFT chat blocks.
    for seed_prompt in CHAT_SEEDS:
        jobs.append({
            "kind": "chat",
            "area": "chat",
            "topic": seed_prompt,
            "prompt": seed_prompt,
            "system": SYSTEM,
            "max_tokens": 80,
        })

    # 3. Multi-turn study dialogues -> SFT context blocks.
    for topic in DIALOGUE_TOPICS:
        for angle in (
            f"Write a three-turn dialogue where a student asks about {topic} "
            "and the tutor answers clearly, then the student asks one follow-up.",
            f"Write a three-turn dialogue where a student is confused about {topic}. "
            "The tutor asks what they tried, then explains simply.",
        ):
            jobs.append({
                "kind": "dialogue",
                "area": "dialogue",
                "topic": topic,
                "prompt": angle,
                "system": DIALOGUE_SYSTEM,
                "max_tokens": 220,
            })

    # 4. Extra paraphrases so the corpus can grow past the seed bank.
    extra = max(0, target - len(jobs))
    if extra:
        pool = [(t, "math") for t in MATH_TOPICS] + [(t, "physics") for t in PHYSICS_TOPICS]
        for i in range(extra):
            topic, area = pool[i % len(pool)]
            style = rng.choice([
                "Explain {t} to a curious twelve year old in two sentences.",
                "State the most important fact about {t} in one sentence.",
                "Why does {t} matter? Answer in two short sentences.",
                "Give a one paragraph explanation of {t} with one example.",
            ])
            jobs.append({
                "kind": "prose",
                "area": area,
                "topic": topic,
                "prompt": style.format(t=topic),
                "system": SYSTEM,
                "max_tokens": 120,
            })

    # Stable order, stable ids.
    for j in jobs:
        j["id"] = hashlib.sha1(
            (j["kind"] + "|" + j["prompt"] + "|" + j.get("system", "")).encode()
        ).hexdigest()[:16]
    seen: set[str] = set()
    unique = []
    for j in jobs:
        if j["id"] not in seen:
            seen.add(j["id"])
            unique.append(j)
    return unique


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def post_chat(endpoint: str, key: str, model: str, system: str, prompt: str,
              max_tokens: int, retries: int = 4) -> str:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
        "stop": ["\n\n\n", "User:", "<|im_end|>"],
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.load(resp)
            return data["choices"][0]["message"].get("content") or ""
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"teacher request failed: {last}")


# --------------------------------------------------------------------------
# Cleaning / validation
# --------------------------------------------------------------------------

_THINK = re.compile(r"<\|[^>]*\|>.*?(<\|end\|>|$)", re.S)
_TAGS = re.compile(r"<[^>]{0,40}>")


def ascii_fix(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    for bad, good in {
        "`": "", "*": "", "#": "", "_": " ", "|": " ",
    }.items():
        text = text.replace(bad, good)
    return text


def clean(text: str) -> str:
    text = _THINK.sub("", text)
    text = _TAGS.sub("", text)
    text = ascii_fix(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(AI|Assistant|Tutor)\s*:\s*", "", text, flags=re.I)
    # Drop leading list markers like "1." / "- ".
    text = re.sub(r"^(\d+[.)]|[-*])\s+", "", text)
    return text


REFUSALS = (
    "as an ai", "i cannot", "i can't help", "i'm sorry, but i can",
    "i am unable", "language model", "training data",
)


def good_prose(text: str) -> bool:
    if not (40 <= len(text) <= 420):
        return False
    if any(r in text.lower() for r in REFUSALS):
        return False
    if text.count(".") < 1:
        return False
    letters = sum(c.isalpha() for c in text)
    return letters / max(1, len(text)) > 0.6


def good_chat(text: str) -> bool:
    if not (10 <= len(text) <= 240):
        return False
    if any(r in text.lower() for r in REFUSALS):
        return False
    return sum(c.isalpha() for c in text) >= 6


_DLG = re.compile(r"^User:\s*(.+?)\s*$|^AI:\s*(.+?)\s*$", re.M)


def parse_dialogue(text: str) -> list[tuple[str, str]]:
    """Parse a `User:`/`AI:` transcript into (user, ai) turns."""
    turns: list[tuple[str, str]] = []
    pending: str | None = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("User:"):
            pending = clean(line[5:])
        elif line.startswith("AI:") and pending is not None:
            answer = clean(line[3:])
            if 8 <= len(answer) <= 240 and pending:
                turns.append((pending, answer))
            pending = None
    return turns


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def load_done() -> set[str]:
    done: set[str] = set()
    if RAW.exists():
        with RAW.open() as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def cmd_generate(args: argparse.Namespace) -> int:
    jobs = build_jobs(args.target, args.seed)
    done = set() if args.restart else load_done()
    todo = [j for j in jobs if j["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        print(f"nothing to do ({len(jobs)} jobs, {len(done)} already done)")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"generating {len(todo)} samples from {args.endpoint} ({args.parallel} parallel)")
    started = time.time()
    ok = 0

    def work(job: dict) -> dict | None:
        try:
            raw = post_chat(
                args.endpoint, args.key, args.model,
                job["system"], job["prompt"], job["max_tokens"],
            )
        except RuntimeError as exc:
            print(f"  ! {job['id']}: {exc}", file=sys.stderr)
            return None
        job = dict(job)
        job["raw"] = raw
        return job

    with RAW.open("a") as out:
        with futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for i, job in enumerate(pool.map(work, todo), 1):
                if job is None:
                    continue
                out.write(json.dumps(job) + "\n")
                out.flush()
                ok += 1
                if i % 25 == 0 or i == len(todo):
                    rate = ok / max(1e-6, time.time() - started)
                    print(f"  {i}/{len(todo)} ok={ok} {rate:.1f}/s")
    print(f"done: {ok} samples in {(time.time() - started) / 60:.1f} min")
    return 0 if ok else 1


def compile_outputs() -> tuple[int, int]:
    prose: list[str] = []
    chat: list[str] = []
    dialogues: list[str] = []

    if not RAW.exists():
        return 0, 0
    with RAW.open() as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("kind")
            if kind == "prose":
                text = clean(rec.get("raw", ""))
                if good_prose(text):
                    prose.append(text)
            elif kind == "chat":
                text = clean(rec.get("raw", ""))
                if good_chat(text):
                    chat.append(f"User: {clean(rec['topic'])}\nAI: {text}")
            elif kind == "dialogue":
                turns = parse_dialogue(rec.get("raw", ""))
                if len(turns) >= 2:
                    block = "\n".join(f"User: {u}\nAI: {a}" for u, a in turns)
                    if len(block) <= 700:
                        dialogues.append(block)

    # Prose -> many small documents so the pretrain mixer sees variety.
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    for old in PRETRAIN_DIR.glob("distill_prose_*"):
        old.unlink()
    chunk, chunk_bytes, idx = [], 0, 0
    for text in prose:
        chunk.append(text)
        chunk_bytes += len(text) + 2
        if chunk_bytes >= 1900:
            (PRETRAIN_DIR / f"distill_prose_{idx:04d}_train.txt").write_text("\n\n".join(chunk) + "\n")
            idx += 1
            chunk, chunk_bytes = [], 0
    if chunk:
        (PRETRAIN_DIR / f"distill_prose_{idx:04d}_train.txt").write_text("\n\n".join(chunk) + "\n")
        idx += 1

    blocks = dialogues + chat
    tmp = STAGE2.with_suffix(".txt.tmp")
    tmp.write_text("\n\n".join(blocks) + "\n")
    tmp.replace(STAGE2)

    return len(prose), len(blocks)


def cmd_compile(_: argparse.Namespace) -> int:
    n_prose, n_blocks = compile_outputs()
    docs = len(list(PRETRAIN_DIR.glob("distill_prose_*")))
    print(f"pretrain: {n_prose} explanations in {docs} documents")
    print(f"sft:      {n_blocks} chat blocks -> {STAGE2}")
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    counts: dict[str, int] = {}
    if RAW.exists():
        with RAW.open() as fh:
            for line in fh:
                try:
                    kind = json.loads(line).get("kind", "?")
                except json.JSONDecodeError:
                    continue
                counts[kind] = counts.get(kind, 0) + 1
    for kind, n in sorted(counts.items()):
        print(f"{kind:10s} {n}")
    print(f"{'total':10s} {sum(counts.values())}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="query the teacher and append to raw.jsonl")
    g.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--key", default=DEFAULT_KEY)
    g.add_argument("--target", type=int, default=1000,
                   help="total jobs to build (default 1000)")
    g.add_argument("--limit", type=int, default=0, help="cap this run (0 = all)")
    g.add_argument("--parallel", type=int, default=2)
    g.add_argument("--seed", type=int, default=1234)
    g.add_argument("--restart", action="store_true", help="ignore existing raw.jsonl")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("compile", help="write data_feeds/ files from raw.jsonl")
    c.set_defaults(func=cmd_compile)

    s = sub.add_parser("stats", help="count samples by kind")
    s.set_defaults(func=cmd_stats)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
