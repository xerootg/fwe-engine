# Qwen3.8-27B Reference Specification

Read-only upstream model configuration and architecture reference files for `Qwen/Qwen3.8-27B` (model type `qwen3_5` / `qwen3_5_text`):

- `config.json` — model dimensions, hybrid 3:1 linear/full attention layer schedule (64 layers: 48 linear-attention GDN + 16 full-attention GQA), RoPE parameters (`partial_rotary_factor = 0.25`, `rope_theta = 10_000_000`), and MTP layer configuration (`mtp_num_hidden_layers = 1`).
- `tokenizer_config.json` — special token IDs and tokenizer settings.
- `modeling_qwen3_5.py` — upstream PyTorch architecture reference from `huggingface/transformers` (Apache-2.0).

These files are reference material only; `fwe-core` encodes the canonical validated `ModelConfig` and deterministic math directly in Rust.
