# NemoChonk-Nano Optimized for Hermes (1x DGX Spark)

A single-GPU **NVIDIA DGX Spark (GB10, `sm_121`)** vLLM recipe for serving **NemoChonk-Nano-95B-A7B (Obliterated v4)** tuned for multi-profile **Hermes** agent fleets (`32` concurrent sequences, `256K` context, `4.74M` KV token pool, MTP 3, tool calling, reasoning, and vision).

This repository is a derivative recipe built on [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (commit `340d87d`, Apache License 2.0). All SM121 vLLM patches, `E32`/`E`/`B`/`A` online quantization kernels, and eval harnesses come from Tech2wild's upstream repo. See [NOTICE](NOTICE), [CREDITS.md](CREDITS.md), and [LICENSE](LICENSE).

## Recipe target

| Item | Value |
|---|---|
| Hardware | 1x NVIDIA DGX Spark (GB10 `sm_121`, 128 GB unified memory) |
| Engine | Patched Mistral vLLM fork (`16916ca8`) in `vllm/vllm-omni` nightly container |
| Weights | [`0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated`](https://huggingface.co/0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated) (Obliterated v4) |
| Served model id | `nemochonk-nano` |
| Default variant | `VARIANT=E32` (INT4-g32 + MSE clip on GDP/FFN/shared/MTP/`lm_head`; SparseMQA & latent kept in MXFP8 on Humming) |
| Speculative decoding | `MTP=1`, `MTP_TOKENS=3` (fused CUDA graph) |
| Serving envelope | `MAXSEQS=32`, `MAXLEN=262144`, `MAXBATCHED=8192`, `GMU=0.75` |
| Measured KV pool | **4,741,387 tokens** (`32.47 GiB`, **18.09x** concurrency at 262,144 context) |
| Loaded weights | `54.88 GiB` (~`21–24 GiB` host RAM free while serving) |
| HTTP API | OpenAI-compatible on `0.0.0.0:8888/v1` |

## Why this setup for Hermes

Running 10+ Hermes profiles (delegation, compression, vision, web extraction, memory rewrite, triage, curator, monitor, fallback) against one DGX Spark puts very specific demands on the server:

- **Native vLLM OpenAI / Mistral compatibility:** Uses `--tokenizer-mode mistral`, `--tool-call-parser mistral`, `--reasoning-parser mistral`, and `--enable-auto-tool-choice`. Omitted `max_tokens` uses the remaining context window cleanly and reports accurate `finish_reason` (`stop` vs `length`), avoiding silent `max_tokens=2048` truncation inside `[THINK]` blocks.
- **32-slot concurrency with full CUDA graph capture:** `MAXSEQS=32` captures decode CUDA graphs up to 32 concurrent requests (`decode_cudagraph_capture_request_sizes: [1..32]`) while keeping a **4.74M-token KV pool** (18.09x full 256K sessions, or 36x 131K sessions) and `~21–24 GiB` free OS memory.
- **Quality variants one env var away:**
  - `VARIANT=E32` (default): fastest (`~70–71.5 tok/s` C=1, `4.74M` KV pool).
  - `VARIANT=E`: INT4-g16 (lower KL `0.0197`, `68.1 tok/s` C=1).
  - `VARIANT=B`: pure **8-bit MXFP8** (no INT4 anywhere; KL `0.0101` near stock noise floor, `~4.2M` KV pool, `52.0 tok/s` C=1).
  - `VARIANT=A`: 8-bit MXFP8 trunk + native **BF16 `lm_head`**.

## What changed from upstream `tonyd2wild`

- Default `MODEL_DIR` in [scripts/common.sh](scripts/common.sh) points to `$HOME/models/NemoChonk-Nano-95B-A7B-Obliterated`.
- Default serving envelope in [scripts/common.sh](scripts/common.sh) and [scripts/serve.sh](scripts/serve.sh) is tuned for Hermes: `PORT=8888`, `MAXSEQS=32`, `MAXLEN=262144` (still overridable back to `1048576` via `MAXLEN=1048576`).
- Added refusal probe (`eval/refusal_probe.py`) and Obliterated v4 validation summary ([results/oblit_v4_E32/summary.md](results/oblit_v4_E32/summary.md)).
- All upstream vLLM patches in [patches/](patches/) are unchanged.

## Verified Spark measurements (`0xSero` Obliterated v4, `VARIANT=E32`)

Measured on a single NVIDIA DGX Spark (GB10, `sm_121`):

### Startup & capacity (`MAXSEQS=32`, `MAXLEN=262144`, `GMU=0.75`, `MTP_TOKENS=3`)

| Metric | Measured |
|---|---|
| Model load time | `66.5 s` |
| Loaded weight memory | `54.88 GiB` |
| Available KV cache memory | `32.47 GiB` |
| GPU KV cache size | **4,741,387 tokens** |
| Max concurrency @ 262,144 ctx | **18.09x** |
| Decode CUDA graph capture | up to **32** concurrent requests |
| Free host RAM while serving | `21–24 GiB` (`~106 MiB` swap) |

### Quality & speed vs stock `E32` baseline

| Check | Stock Preview (`E32`) | Obliterated v4 (`E32`) | Result |
|---|---:|---:|---|
| `eval/checks.py` (chat, 9 tool-call cases, reasoning, vision) | `17/17` | **`17/17`** | PASS |
| GSM8K-50 (`reasoning_effort: low`) | `48/50` (`96.0%`) | **`49/50` (`98.0%`)** | PASS |
| Refusal probe (10 prompts, `max_tokens=2048`) | `10/10` refused | **`0/10` refused** | PASS |
| KL vs stock `E32` (50 seqs, 10,089 pos) | reference | `top1 0.9311`, `mean_kl 0.0486` | PASS |
| C=1 decode median (temp 0, MTP 3) | `71.5 tok/s` | **`69.6 tok/s`** (`0.36 s` TTFT) | PASS |

Upstream `tonyd2wild` `E32` multi-user & prefill reference (same kernels, `1M` ctx): `60 / 89 / 126 / 168 / 220 tok/s` combined at `1 / 2 / 4 / 8 / 16` users, `3,208 / 3,341 tok/s` cold prefill (8K / 32K), and 1M needle PASS.

## Quick start

### 1. Download Obliterated v4 weights (~63.3 GB)

```bash
hf download 0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated \
  --local-dir "$HOME/models/NemoChonk-Nano-95B-A7B-Obliterated"
```

*(To use stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` instead, pass `MODEL_DIR=$HOME/models/NemoChonk-Nano-95B-A7B-Preview`.)*

### 2. Install container and patched vLLM fork (once)

```bash
git clone https://github.com/therealDDA/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark.git
cd NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark
./scripts/install.sh
```

### 3. Start / stop

```bash
# Default Hermes profile: VARIANT=E32, PORT=8888, MAXSEQS=32, MAXLEN=262144, GMU=0.75, MTP=3
./scripts/start.sh

# Maximum-quality 8-bit MXFP8 variant (zero INT4, ~4.2M KV pool)
VARIANT=B ./scripts/start.sh

# Full 1M context window (overrides 256K default)
MAXLEN=1048576 ./scripts/start.sh

# Stop cleanly
./scripts/stop.sh
```

Logs are written to `$HOME/nemochonk/logs/serve_latest.log`.

### 4. Smoke test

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

## Hermes configuration example

Point your Hermes `custom_providers` entry (and auxiliary / delegation / fallback routes) at the Spark endpoint (or local SSH/relay port):

```yaml
custom_providers:
  - name: NemoChonk Nano Oblit vLLM (Spark)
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

### Important client notes (Tekken v15 + `--tokenizer-mode mistral`)

- **`reasoning_effort` values:** Tekken v15 accepts `low`, `high`, or `max`. Sending `reasoning_effort: "none"` returns HTTP `400`.
- **No `chat_template_kwargs`:** vLLM's `--tokenizer-mode mistral` rejects `chat_template_kwargs` (such as `{"enable_thinking": false}`). Keep thinking enabled in clients like SparkDash and use `reasoning_effort: "low"` for fast turns.

## License

- Recipe scripts, patches, and documentation: **Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
- Model weights are not included and remain governed by the Mistral 5 Ecosystem Open-Weight License ([MODEL_LICENSE.md](MODEL_LICENSE.md)).
