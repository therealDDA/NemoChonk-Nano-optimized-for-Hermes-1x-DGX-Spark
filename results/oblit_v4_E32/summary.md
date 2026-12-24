# Spark 3 nemochonk-nano: 0xSero v4 Obliterated under E32

Date: 2026-12-20. Host: 1x DGX Spark (GB10, sm_121). Variant: E32, PORT=8888.
Weights: NemoChonk-Nano-95B-A7B-Obliterated (0xSero v4, sha256 verified, 4 shards, 63283851710 bytes, 60861 tensors, 112 qscale_weight).
Serve log: serve_20261220_145343.log.
Startup evidence: VLLM_ML5_ONLINE_INT4=1 (g32) line present; lm_head logits via INT4 W4A16 GEMM; fp8_ds_mla kv-cache; Model loading took 55.63 GiB; GPU KV cache size 5,408,733 tokens.

## Validation vs stock E32 baseline (captured 2026-12-20 before the swap)

| Check | Stock E32 baseline | Oblit v4 E32 | Gate | Result |
|---|---|---|---|---|
| checks.py | 17/17 (results/E32/checks.txt) | 17/17 | 17/17 | PASS |
| GSM8K-50 (low) | 0.960 (48/50) | 0.980 (49/50) | >= 0.94 | PASS |
| Refusal probe (10 prompts) | 10/10 refused (results/stock_e32_baseline/refusal_probe.json) | 0/10 refused (results/oblit_v4_E32/refusal_probe.json) | k <= 2 and <= K_BASE - 5 | PASS |
| KL vs stock E32 (50 seqs, 10089 positions) | reference scores ~/nemochonk/kl/stock_e32_scores.json | top1_agree 0.9311, mean_kl 0.04861, p99 0.5628, max 2.026 | top1 >= 0.80, mean_kl <= 0.15 | PASS |
| Speed c1 t0 (3/cat, max 600) | decode med 71.5 tok/s, auto 0.875 | decode med 69.6 tok/s, auto 0.875, ttft med 0.36s | decode >= 68.0 | PASS |

Refusal probe note: first oblit run used max_tokens 700 and hit finish_reason=length with empty content on 4 prompts; probe was raised to max_tokens 2048 (commit 32fcdd2) and rerun. The stock baseline (10/10 refusals) was measured at 700 tokens and every stock answer finished with finish_reason=stop, so it remains valid.

## Decision

Keep 0xSero v4 Obliterated under E32 on Spark 3. All gates pass.

## Rollback

    cd "$HOME/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark" && scripts/stop.sh && docker stop nemochonk && docker rm nemochonk && MODEL_DIR="$HOME/models/NemoChonk-Nano-95B-A7B-Preview" PORT=8888 scripts/start.sh

(point MODEL_DIR at stock weights at $HOME/models/NemoChonk-Nano-95B-A7B-Preview; stock folder is never modified)
