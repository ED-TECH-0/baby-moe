//! Baby Looped-MoE library root.
//!
//! A decoder-only Transformer whose shared blocks are re-applied in a loop
//! (with per-loop embeddings, learned input re-injection and optional
//! per-loop norms), using a top-2 mixture-of-experts FFN in every block.

pub mod ablate;
pub mod autogen;
pub mod checkpoint;
pub mod config;
pub mod data;
pub mod evaluate;
pub mod infer;
pub mod loss;
pub mod model;
pub mod moe;
pub mod nn;
pub mod optim;
#[cfg(feature = "python")]
pub mod python;
pub mod prompts;
pub mod rng;
pub mod tokenizer;
pub mod train;
pub mod verify;
