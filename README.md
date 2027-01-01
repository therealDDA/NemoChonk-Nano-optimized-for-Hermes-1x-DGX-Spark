# NemoChonk-Nano Optimized for Hermes (1x DGX Spark)

A single-GPU **NVIDIA DGX Spark (GB10, `sm_121`)** recipe for serving **NemoChonk-Nano-95B-A7B (Obliterated v4)** tuned for multi-profile **Hermes** agent fleets — supporting **two side-by-side engines** on the exact same weights with 10-second switching:

1. **Fast Path (Recommended): [`spark.cu`](https://github.com/andginja/spark.cu) + 3-Tap EAGLE-3** — **`128.5 tok/s`** measured end-to-end on Obliterated v4 (`B=1..32` continuous batch, `bmtp_max=32`, **`5.24M` FP8 KV pool**, `~9K tok/s` prefill, FP8 Pixtral vision, OpenAI + Anthropic `/v1/messages`).
2. **Strict-Grammar / Fallback Path: Patched Mistral vLLM (`VARIANT=E32`)** — `~70 tok/s` C=1, **`4.74M` KV pool**, `32` slots, grammar-enforced `tool_choice` & `json_schema`, and `VARIANT=B` (8-bit MXFP8) one env var away.

This repository is a derivative recipe built on [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (commits `340d87d` & `3ee7d17`, Apache License 2.0) and [andginja/spark.cu](https://github.com/andginja/spark.cu) (MIT License). See [NOTICE](NOTICE), [CREDITS.md](CREDITS.md), and [LICENSE](LICENSE).

## Choose Your Engine (Same Weights, Port `8888`, `nemochonk-nano`)

| Metric (1x DGX Spark, Obliterated v4) | **`spark.cu` + EAGLE-3** (`scripts/sparkcu/`) | **vLLM `E32` + MTP 3** (`scripts/`) |
|---|---|---|
| **C=1 Decode** | **`128.5 tok/s`** measured end-to-end (`136` coding / `155` JSON) | `69.6 tok/s` median |
| **Multi-user (C=4 / C=8)** | **`173.4 / 213.9 tok/s`** (Tech2wild bench) | `123.5 / 163.1 tok/s` |
| **Cold Prefill (32K / 128K)** | **`8,980 / 8,393 tok/s`** (~3x faster) | `3,209 / 2,853 tok/s` |
| **TTFT (1 / 8 users)** | **`0.20 / 0.29 s`** | `0.37 / 0.67 s` |
| **Configured Concurrency** | **`32` slots** (`B=1..8 k<=3`, `B=9..32 k=1` fused MTP) | **`32` slots** (32-slot CUDA graph capture) |
| **KV Cache Pool** | **`5,242,880` tokens** (`20x` 256K; raise to `6,291,456` for `6x` 1M) | `4,741,387` tokens (`18.09x` 256K) |
| **Loaded Weights / Free RAM** | `54.50 GiB` GPU (`56 GiB` free at idle; `27 GiB` free at 100% KV) | `54.88 GiB` GPU (`20–24 GiB` free) |
| **APIs** | OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` | OpenAI `/v1/chat/completions` |
| **Vision** | Native FP8 Pixtral (base64 images) | Pixtral (`TORCH_SDPA`) |
| **Trade-offs** | Default `max_tokens=4096` if omitted (pass `extra_body.max_tokens` for long Hermes compression summaries); `tool_choice`/`json_schema` prompted rather than grammar-enforced; `THINK_GUARD=1` enabled by default | Slower C=1 & prefill, but strict vLLM `tool_choice` & `json_schema` enforcement and unlimited default `max_tokens` |

Both engines share the exact same checkpoint folder (`$HOME/models/NemoChonk-Nano-95B-A7B-Obliterated`) and never overwrite each other — switching takes ~10 seconds.

---

## Quick Start

### 1. Download Obliterated v4 Weights (~63.3 GB)

```bash
hf download 0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated \
  --local-dir "$HOME/models/NemoChonk-Nano-95B-A7B-Obliterated"
```

*(To use stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` instead, pass `MODEL_DIR=$HOME/models/NemoChonk-Nano-95B-A7B-Preview`.)*

### 2. Clone This Repo

```bash
git clone https://github.com/therealDDA/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark.git
cd NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark
```

### 3A. Run Fast Path: `spark.cu` + EAGLE-3 (Recommended)

```bash
# Build pinned spark.cu (81b34206) and download 209 MB EAGLE-3 drafter (once)
./scripts/sparkcu/install.sh

# Start on :8888 with Hermes 32-slot defaults:
# MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Obliterated, MAXBATCH=32, BATCH_MTP=32,
# KV=5242880 (5.24M tokens), PROFILE=v10-crown, THINK_GUARD=1, GUARD_MIN=10
./scripts/sparkcu/start.sh

# Optional: strict k=10 routing preset (v10-lossless)
PROFILE=v10-lossless ./scripts/sparkcu/start.sh

# Stop cleanly
./scripts/sparkcu/stop.sh
```

Logs: `$HOME/sparkcu/logs/server_latest.log`.

### 3B. Run Fallback Path: vLLM `E32`

```bash
# Install container and patched vLLM fork (once)
./scripts/install.sh

# Stop spark.cu first if running, then start vLLM on :8888:
# VARIANT=E32, PORT=8888, MAXSEQS=32, MAXLEN=262144, GMU=0.75, MTP=3
./scripts/start.sh

# Maximum-quality 8-bit MXFP8 variant (zero INT4, ~4.2M KV pool)
VARIANT=B ./scripts/start.sh

# Stop cleanly
./scripts/stop.sh
```

Logs: `$HOME/nemochonk/logs/serve_latest.log`.

### 4. Smoke Test

```bash
curl -s http://127.0.0.1:8888/v1/models
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano",
    "messages": [{"role": "user", "content": "Reply with OK only."}],
    "reasoning_effort": "low",
    "max_tokens": 64
  }'
```

---

## Verified Spark Measurements (`0xSero` Obliterated v4)

### `spark.cu` + EAGLE-3 (`MAXBATCH=32`, `KV=5242880`, `v10-crown`, `THINK_GUARD=1`)

- **Boot:** Loaded in `41.34 s` (`54.50 GiB` GPU, `1.67 GiB` FP8 Pixtral vision, 32-slot CUDA graphs pre-warmed in `1,085 ms`).
- **End-to-end relay probe (`hermes-mini:18001`):** **`128.5 tok/s`** (`312` tokens in `2.43 s`, `finish_reason: stop`, both `reasoning` and `reasoning_content` populated).
- **Hermes tool-calling probe:** Clean `tool_calls` JSON + `finish_reason: "tool_calls"`.

### vLLM `E32` (`0xSero` Obliterated v4 vs Stock Preview baseline)

| Check | Stock Preview (`E32`) | Obliterated v4 (`E32`) | Result |
|---|---:|---:|---|
| `eval/checks.py` (chat, 9 tool-call cases, reasoning, vision) | `17/17` | **`17/17`** | PASS |
| GSM8K-50 (`reasoning_effort: low`) | `48/50` (`96.0%`) | **`49/50` (`98.0%`)** | PASS |
| Refusal probe (10 prompts, `max_tokens=2048`) | `10/10` refused | **`0/10` refused** | PASS |
| KL vs stock `E32` (50 seqs, 10,089 pos) | reference | `top1 0.9311`, `mean_kl 0.0486` | PASS |
| C=1 decode median (temp 0, MTP 3) | `71.5 tok/s` | **`69.6 tok/s`** (`0.36 s` TTFT) | PASS |

Full Obliterated v4 validation summary: [results/oblit_v4_E32/summary.md](results/oblit_v4_E32/summary.md).

---

## Hermes Configuration Example

```yaml
custom_providers:
  - name: NemoChonk Nano Oblit (Spark)
    base_url: http://<spark-ip>:8888/v1
    model: nemochonk-nano
    models:
      nemochonk-nano:
        context_length: 262144
        supports_vision: true
        prompt_caching: false
        reasoning_efforts:
          - low
          - high
          - max
```

### Client Notes (Tekken v15)

- **`reasoning_effort` values:** Tekken v15 accepts `low`, `high`, or `max`. On vLLM, sending `reasoning_effort: "none"` or `chat_template_kwargs` returns HTTP `400`. On `spark.cu` with `THINK_GUARD=1` (default), `reasoning_effort: "none"` cleanly suppresses reasoning (`0` thinking tokens) and `"low"` caps thinking to `min(1536, 0.75 * max_tokens)`. Do **not** run `--no-think-guard` with Hermes — it disables the reasoning budget and causes Hermes compression calls to burn the entire output cap in `reasoning_content` with empty `content`.
- **On `spark.cu`:** Images must be sent as base64 (Hermes does this by default). Because `spark.cu` defaults to `max_tokens=4096` when omitted and Hermes intentionally omits `max_tokens` on context compression, add `reasoning_effort: none` and `extra_body: { max_tokens: 16384 }` under `auxiliary.compression` in your Hermes `config.yaml` so large-session summaries never hit `finish_reason: length`.

## License

- Recipe scripts, patches, and documentation: **Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
- `spark.cu` (cloned by `scripts/sparkcu/install.sh`): **MIT License** ([andginja/spark.cu](https://github.com/andginja/spark.cu)).
- Model weights are not included and remain governed by the Mistral 5 Ecosystem Open-Weight License ([MODEL_LICENSE.md](MODEL_LICENSE.md)).
