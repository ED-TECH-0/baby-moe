# Ablation report

Same data mix (40% stage 3 / 30% stage 1 / 30% stage 2), seed 42, 20 steps, batch 2, ctx 256.

| variant | blocks x loops | effective depth | stored params | effective params | train CE | dev CE | dev exact | tok/s | expert load |
|---|---|---|---|---|---|---|---|---|---|
| 1-loop MoE | 3 x 1 | 3 | 22.3M | 22.3M | 3.9965 | 3.4262 | 0.0% | 2627 | 24% / 27% / 26% / 24% |
| 4-loop MoE | 3 x 4 | 12 | 22.3M | 88.9M | 3.7956 | 3.1739 | 0.0% | 863 | 35% / 17% / 25% / 23% |
| 4-loop dense | 3 x 4 | 12 | 8.2M | 32.2M | 3.8032 | 3.3799 | 0.0% | 1510 | dense |
| 12-layer unshared | 12 x 1 | 12 | 88.5M | 88.5M | 3.7938 | 3.1308 | 0.0% | 685 | 34% / 28% / 22% / 16% |

Dense rows report no expert load. The 4-loop MoE row is the architecture used for the main run.
