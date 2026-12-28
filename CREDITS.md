# Credits and Attribution

This repository is a Hermes-tuned single-Spark derivative recipe built on top of upstream open-source work:

- **Tech2wild (`tonyd2wild`)** — Upstream [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (commits `340d87d` & `3ee7d17`, Apache License 2.0): GB10 (`sm_121`) vLLM patches, `VARIANT=E32` / `E` / `B` / `A` online quantization paths, `scripts/sparkcu/` wrapper scripts, and evaluation harnesses.
- **André Ginja (`andginja`)** — [`andginja/spark.cu`](https://github.com/andginja/spark.cu) (MIT License) bare-metal CUDA 13 engine for GB10 (`sm_121a`) and [`andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap) 3-Tap EAGLE-3 speculative drafter.
- **0xSero** — [`0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated`](https://huggingface.co/0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated) (Obliterated v4 checkpoint).
- **Mistral AI & NVIDIA** — `NemoChonk-Nano-95B-A7B-Preview`, Tekken v15 tokenizer, and the [`Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) vLLM fork (`16916ca8`).
- **vLLM** and **FlashInfer** contributors — Core serving engine, paged attention, and SM12x kernel infrastructure.
- **therealDDA** — Multi-profile Hermes 32-slot defaults for both `spark.cu + EAGLE-3` (`MAXBATCH=32`, `BATCH_MTP=32`, `KV=5242880`, `--no-think-guard`, `PORT=8888`) and vLLM `E32` (`MAXSEQS=32`, `MAXLEN=262144`, `PORT=8888`), Obliterated v4 validation on DGX Spark GB10, and Hermes integration guide.
