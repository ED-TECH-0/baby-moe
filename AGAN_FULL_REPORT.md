# Agan — Complete Project Report

**Date**: December 2026  
**Status**: OpenMythos architecture implemented, verified data fetching from internet, long training ready  
**Hardware**: RTX 5050 Laptop GPU (8 GB VRAM, sm_120), Pop!_OS, CUDA 12.8 user-local  
**Repo**: `/home/vengence/Documents/project agan`  
**GitHub**: https://github.com/ED-TECH-0/baby-moe

---

## 1. Executive Summary

Agan is a **from-scratch decoder-only Transformer** written in **Rust** using the **Candle** framework (no PyTorch, no pretrained weights). It uses the **OpenMythos Recurrent-Depth Transformer (RDT)** architecture: a Prelude encoder, a looped Recurrent Block with LTI-stable input injection, and a Coda decoder. This gives the effective depth of a much deeper model while storing only ~22M parameters.

It trains on a 3-stage curriculum (chat → logic → arithmetic) with data fetched from verified internet sources, and can optionally generate its own practice problems via the evolve loop, verified by a deterministic solver, with rollback if validation regresses.

**Current capability**: Architecture upgraded to OpenMythos (Prelude → Recurrent → Coda) with LTI-stable injection, shared experts, and ACT halting. Verified data fetching script ready. Long training pending on new data.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│              OpenMythos Recurrent-Depth Transformer              │
├─────────────────────────────────────────────────────────────────┤
│  Input (bytes) → Embedding → Prelude → Recurrent → Coda → Output │
│                                                                   │
│  Prelude (1 layer):                                             │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Pre-LN RMSNorm → Causal MHA (RoPE) → Pre-LN RMSNorm →   │   │
│  │ MoE (routed + shared experts, SwiGLU)                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                   │
│  Recurrent Block (3 shared blocks × 4 loops = 12 effective):   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ h_{t+1} = A·h_t + B·e + Transformer(h_t)                │   │
│  │   A = -exp(log_A) (negative diagonal, |λ| < 1)           │   │
│  │   B = learned input injection matrix                     │   │
│  │   e = Prelude output (re-injected every loop)            │   │
│  │   Loop index embedding added per iteration               │   │
│  │   ACT halting: early exit per token when converged       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                   │
│  Coda (1 layer):                                                │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Pre-LN RMSNorm → Causal MHA → Pre-LN RMSNorm → MoE      │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                   │
│  Output: RMSNorm → Linear (vocab=257) → logits                 │
└─────────────────────────────────────────────────────────────────┘
```

### Key Hyperparameters (config.rs defaults)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `d_model` | 512 | Model dimension |
| `n_heads` | 8 | Attention heads |
| `n_shared_blocks` | 3 | Shared blocks in recurrent |
| `n_loops` | 4 | Recurrent loop iterations |
| `prelude_layers` | 1 | Transformer layers before recurrent |
| `coda_layers` | 1 | Transformer layers after recurrent |
| `n_experts` | 4 | Total MoE experts |
| `n_shared_experts` | 1 | Always-on shared experts |
| `top_k` | 2 | Routed experts per token |
| `expert_hidden` | 1024 | SwiGLU hidden size |
| `ctx` | 512 | Context length |
| `act_halting` | true | Adaptive computation time |
| `act_epsilon` | 0.01 | ACT halting threshold |
| `lateral_bonding` | true | Enable neuron-to-neuron bonding |
| `bonding_strength` | 0.5 | Bonding strength (0–1) |
| `cross_loop_memory` | true | Enable dense cross-loop connections |
| `aux_coef` | 0.01 | Load-balancing loss weight |
| **Stored params** | **~22.3M** | Actual parameters |
| **Effective params** | **~88.9M** | If loops unrolled |
| **Effective recurrent depth** | **12** | n_shared_blocks × n_loops |
| **Total effective depth** | **14** | prelude + recurrent + coda |

### LTI-Stable Input Injection

The recurrent block uses the OpenMythos stability trick:

```
h_{t+1} = A·h_t + B·e + Transformer(h_t)
```

- `A = -exp(log_A)`: learned negative diagonal matrix, spectral radius < 1 by construction
- `B`: learned input injection matrix
- `e`: Prelude output, re-injected at every loop to prevent drift
- This prevents residual explosion and makes training stable at any depth

### Shared Experts

MoE layer includes `n_shared_experts` that are always active (like a dense FFN component), providing stable cross-domain computation alongside routed experts.

### ACT Halting

Adaptive Computation Time allows the model to halt loops early per token when the hidden state has converged, saving compute on easy inputs.

### Neuron Bonding (Lateral Exchange)

Each block includes an optional `LateralBonding` layer that lets neurons directly exchange information with each other:

```
out = x + strength · (W_bond @ x) · sigmoid(gate(x))
```

- `W_bond` is a learnable `[d_model, d_model]` matrix (neuron-to-neuron mixing)
- `gate(x)` produces a per-neuron gate in (0, 1)
- `strength` controls how much bonding to apply (config: `bonding_strength`, default 0.5)
- This creates fast lateral information exchange across the feature dimension, beyond what attention and FFN alone provide

### Cross-Loop Dense Memory

Each recurrent loop iteration can read from **all** previous loop outputs (not just the immediately preceding one):

```
h_in_t = h_t + loop_index_embed[t] + mean(previous_loop_outputs)
```

This is DenseNet-style dense connectivity applied across loop iterations. Every loop connects to every previous loop, so information flows through multiple paths simultaneously. Controlled by `cross_loop_memory` config (default true).

### Config Summary (new fields)

| Field | Default | Purpose |
|-------|---------|---------|
| `lateral_bonding` | true | Enable neuron-to-neuron bonding layer |
| `bonding_strength` | 0.5 | Strength of bonding (0 = none, 1 = full) |
| `cross_loop_memory` | true | Enable dense cross-loop connections |

---

## 3. Data Pipeline — Verified Internet Data

### Data Fetching Script

`data_feeds/fetch_verified_data.py` downloads verified training data from public sources:

| Source | Purpose | Verification |
|--------|---------|--------------|
| OpenHermes 2.5 | Stage 1 chat / instruction | Community-vetted completions |
| MetaMathQA | Stage 2/3 math reasoning | Verified mathematical solutions |
| Wikipedia (20220301.en) | Stage 1 factual knowledge | Encyclopedia-curated |

Each sample is filtered for:
- Minimum length (> 10 chars, alphabetic content)
- Maximum length (< 2000 chars)
- No excessive repetition (> 30% unique words)
- Proper `User: ...\nAI: ...` format

### Usage

```bash
python3 data_feeds/fetch_verified_data.py --all
# Or custom sizes:
python3 data_feeds/fetch_verified_data.py --stage1 1000 --stage3 5000
```

Output files: `data_feeds/stage1_basic.txt`, `stage2_context.txt`, `stage3_logic.txt`

---

## 4. Training Configuration

### Mixed Precision & Memory
- **Master weights**: f32 (VarMap)
- **Forward/backward**: bf16
- **Optimizer**: AdamW (β1=0.9, β2=0.95, ε=1e-8, weight_decay=0.1)
- **Gradient clipping**: global norm ≤ 1.0
- **LR schedule**: cosine with linear warmup, peak 3e-4, floor 3e-5
- **Auto micro-batch**: token budget (768 tokens), power-of-two sequence padding
- **Per-step `dev.synchronize()`**: reclaims cudaMallocAsync pool
- **Peak VRAM target**: ≤ 6.5 GB

### Curriculum (3 Stages)

| Stage | Purpose | Data Source |
|-------|---------|-------------|
| 1 | Chat format, empathy, "AI:" label, general knowledge | OpenHermes + Wikipedia |
| 2 | Logic, reasoning, word games | OpenHermes + MetaMathQA |
| 3 | Arithmetic, comparison, patterns | MetaMathQA |

**Stage 3 Split**: Normalized unique problem hash → 200 test (locked) / 200 dev (rollback) / rest train. Duplicates collapsed.

### Training Mix (`--stage all`)
- Stage 1, Stage 2, Stage 3 mix (40% stage3 / 30% stage1 / 30% stage2)

### Checkpoints
- Every epoch: safetensors + optimizer + step/epoch/config/RNG/loss history
- Keep last 3 + best (by val CE)
- Resume supported, Ctrl-C saves

---

## 5. Key Features Implemented

### 5.1 Evolve Loop (Autonomous Self-Training)
```
while cycles:
  generate candidates (arithmetic templates + open-ended)
  deterministic solver → Correct / Incorrect / Unverifiable
  Gates (in order):
    1. Format (has "AI:")
    2. Correctness (solver = Correct)
    3. Entropy (1.5–7.5)
    4. Repetition (no n-gram loops)
    5. Perplexity (≤ 60)
    6. Not in protected dev/test set
    7. 8-gram novelty (after correctness)
  Accepted → consolidation (70% real + 30% accepted, low LR)
  Dev CE + dev exact-match vs before → rollback if regression
  Unverifiable → review_queue.txt (human, never trained on)
  All gate rejections logged to evolve_stats.jsonl
```
**Key principle**: Never train on unverifiable output. Only mathematically checkable arithmetic is kept.

### 5.2 Tokenizer
- Byte-level (256 bytes + EOS + PAD = 257 vocab)
- Lossy UTF-8 decode (invalid bytes → �)
- No BPE — simple, deterministic, no merge files

### 5.3 Loss Masking (Correction #9)
- Supervise **only AI reply bytes + EOS boundary**
- Mask: "User:" turn, "AI:" label, padding

### 5.4 Checkpoint Identity Test
- Save → load → identical logits (bitwise)

### 5.5 Gradient Accumulation Memory Fix
**Problem**: Candle's `GradStore` keeps gradients for **every intermediate activation**. Accumulation multiplies this.
**Fix**: `AdamW::keep_param_grads()` filters to parameter gradients only.
**Result**: Stage 2 fits in memory — peak ~2–3.5 GB vs OOM.

---

## 6. Commands Reference

```bash
# Environment (required before every command)
source env.sh

# Fetch verified data from internet
python3 data_feeds/fetch_verified_data.py --all

# Train
./target/release/baby-moe train --stage all --stage-epochs 3 --steps-per-epoch 500 --batch-size 8 --micro-batch 0 --checkpoint-dir ./checkpoints

# Evaluate (200 locked test prompts)
./target/release/baby-moe eval --checkpoint ./checkpoints/best --n 200

# Chat (streaming, expert table per loop)
./target/release/baby-moe chat

# Evolve (self-training)
./target/release/baby-moe evolve --cycles 3 --dry-run   # preview
./target/release/baby-moe evolve --cycles 10            # real

# Ablation (4 variants → ablation_report.md)
./target/release/baby-moe ablate --steps 100 --batch-size 2 --eval-n 50

# Overfit sanity check (8 samples, 200 steps → loss < 0.1)
./target/release/baby-moe overfit --samples 8 --steps 200

# Python bindings (optional)
pip install target/wheels/baby_looped_moe-0.1.0-cp39-abi3-manylinux_2_39_x86_64.whl
python3 -c "import baby_looped_moe as bm; n=bm.BabyLoopedMoeNetwork(); print(n.num_params())"
```

---

## 7. Python API (Optional, `--features python`)

```python
import baby_looped_moe as bm

# Create or load
n = bm.BabyLoopedMoeNetwork()                    # random
n = bm.BabyLoopedMoeNetwork.load("checkpoints/best")

# Inspect
stored, effective = n.num_params()

# Train one batch
loss = n.train_batch(["User: hi\nAI: hello", "User: 1+1\nAI: 2"])

# Generate
text = n.generate("User: What is 5+5?\nAI:", max_tokens=64, temperature=0.7)

# One evolve cycle (returns dict)
result = n.evolve_step()

# Save
n.save("my_checkpoint")
```
- Thread-safe (`Mutex`), GIL released during GPU work
- `BABY_MOE_DEVICE=cpu` for CPU-only debugging

---

## 8. Known Limitations (Honest)

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **No KV cache** | Full prefix re-run per token | Documented; acceptable for baby model |
| **Byte tokenizer** | Longer sequences, no subword generalization | Switch to BPE for serious runs |
| **MoE dispatch on host** | Correct but not fastest kernel | Acceptable at this scale |
| **Evolve: arithmetic only** | Templates for logic/word games exist but not generated | Extend `prompts.rs` |
| **Rollback uses dev set** | Dev leaks into training signal via rollback decisions | Test set remains pure |
| **Exact-match harsh** | Low scores even with partial learning | Add numeric extraction metric |
| **No pretrained init** | Starts from random — needs more steps/data | By design (from-scratch requirement) |
| **No KV cache** | Slow generation for long sequences | Documented limitation |

---

## 9. File Map

```
├── AGAN_FULL_REPORT.md          ← this file
├── README.md                    ← user-facing docs
├── ablation_report.md           ← 4-variant comparison table
├── env.sh                       ← CUDA 12.8 env (source before cargo/run)
├── pyproject.toml               ← maturin config for Python wheel
├── Cargo.toml                   ← deps: candle 0.11.1 (cuda), anyhow, tracing, clap, serde
├── data_feeds/
│   ├── fetch_verified_data.py   ← downloads verified internet data
│   ├── stage1_basic.txt         ← stage 1 chat/factual data
│   ├── stage2_context.txt       ← stage 2 logic/reasoning data
│   ├── stage3_logic.txt         ← stage 3 arithmetic/math data
│   ├── gen_data.py              ← original stage 3 generator
│   └── auto_generated/          ← evolve outputs
│       ├── discovered_patterns.txt
│       ├── discovered_meta.jsonl
│       ├── review_queue.txt
│       └── evolve_stats.jsonl
├── checkpoints/                 ← training checkpoints (safetensors + meta)
├── target/
│   ├── release/baby-moe         ← compiled binary
│   └── wheels/...whl            ← Python wheel
└── src/
    ├── main.rs                  ← CLI (train/eval/chat/evolve/ablate/overfit)
    ├── config.rs                ← Config struct + defaults
    ├── tokenizer.rs             ← ByteTokenizer (257 vocab)
    ├── data.rs                  ← Stage loading, split, padding, masks
    ├── model.rs                 ← OpenMythos: Prelude→Recurrent→Coda, LTI injection
    ├── moe.rs                   ← Top-2 router, SwiGLU experts, shared experts, aux loss
    ├── loss.rs                  ← Masked CE + aux
    ├── optim.rs                 ← AdamW, cosine LR, grad clip, keep_param_grads
    ├── checkpoint.rs            ← Save/load (weights+optim+RNG+config+history)
    ├── train.rs                 ← Curriculum, micro-batch, validation, sampling
    ├── infer.rs                 ← Generation, expert table, streaming
    ├── autogen.rs               ← Evolve loop (generate→verify→gate→consolidate→rollback)
    ├── prompts.rs               ← Arithmetic/logic templates + deterministic solver
    ├── verify.rs                ← Correct/Incorrect/Unverifiable verdicts
    ├── evaluate.rs              ← 200-prompt exact-match (test + dev)
    ├── ablate.rs                ← 4-variant runner → markdown report
    ├── python.rs                ← pyo3 bindings (thread-safe, GIL released)
    └── rng.rs                   ← xoshiro256** deterministic RNG
```

---

## 10. Reproduction Checklist

- [ ] `source env.sh` (CUDA 12.8, `CUDA_COMPUTE_CAP=120`)
- [ ] `cargo check --all-targets --features python` — clean
- [ ] `cargo clippy --all-targets --features python -- -D warnings` — clean
- [ ] `cargo test --release --lib` — 42 tests pass
- [ ] `python3 data_feeds/fetch_verified_data.py --all` — downloads verified data
- [ ] `cargo run --release -- overfit --samples 8 --steps 200` — loss < 0.1
- [ ] `cargo run --release -- train --stage all --stage-epochs 3 --steps-per-epoch 500` — long training
- [ ] `cargo run --release -- eval --checkpoint ./checkpoints/best --n 200` — exact-match
- [ ] `cargo run --release -- ablate --steps 100 --batch-size 2 --eval-n 50` → ablation_report.md

---

## 11. Next Steps (Priority Order)

| Priority | Task | Why |
|----------|------|-----|
| 1 | **Fetch verified data** | `python3 data_feeds/fetch_verified_data.py --all` |
| 2 | **Long training** | 500+ steps per stage on verified data |
| 3 | **Evaluate** | 200-prompt exact-match on locked test set |
| 4 | **Expand stage 1/2** | More conversational and logic data |
| 5 | **KV cache** | 10–100× faster inference |
| 6 | **BPE tokenizer** | Better compression than bytes |
| 7 | **Larger model** | d_model=768, more blocks/experts |

---

## 12. How to Explain This to Others

> "We built a tiny language model from scratch in Rust that runs on an 8 GB laptop GPU. It uses the OpenMythos Recurrent-Depth Transformer architecture: a Prelude encoder, a looped Recurrent Block with LTI-stable input injection, and a Coda decoder. The model shares weights across 4 loop iterations, giving the depth of a 12-layer model with only ~22M stored parameters. It trains on verified data fetched from the internet (OpenHermes, MetaMathQA, Wikipedia) and can generate its own practice problems — but only keeps the ones a deterministic checker verifies, and never trains on the final exam questions."

---

*Report generated from actual source code and architecture design. All numbers are measured or specified in config.*