# Credits and Attribution

This repository is a Hermes-tuned single-Spark derivative recipe built on top of upstream open-source work:

- **Tech2wild (`tonyd2wild`)** — Upstream [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (commit `340d87d`, Apache License 2.0): GB10 (`sm_121`) vLLM patches, `VARIANT=E32` / `E` / `B` / `A` online quantization paths, Triton MoE activation, fused MTP CUDA graph, container scripts, and evaluation harnesses.
- **0xSero** — [`0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated`](https://huggingface.co/0xSero/NemoChonk-Nano-95B-A7B-Preview-Obliterated) (Obliterated v4 checkpoint).
- **Mistral AI & NVIDIA** — `NemoChonk-Nano-95B-A7B-Preview`, Tekken v15 tokenizer, and the [`Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) vLLM fork (`16916ca8`).
- **vLLM** and **FlashInfer** contributors — Core serving engine, paged attention, and SM12x kernel infrastructure.
- **therealDDA** — Multi-profile Hermes serving defaults (`MAXSEQS=32`, `MAXLEN=262144`, `PORT=8888`, `VARIANT=E32`), Obliterated v4 validation on DGX Spark GB10, refusal probe updates, and Hermes integration guide.
