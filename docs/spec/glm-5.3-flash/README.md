# GLM-5.3-Flash reference files

Fetched Friday 2026-12-18 (US Pacific). These are the model's own files, copied byte for byte
so that fwe-engine's GLM-5.3-Flash implementation can be checked against the reference code,
in the same way `docs/spec/qwen4-35b-a3b/` holds the Qwen4 reference files.

`SPEC.md` in this directory is the architecture spec written from these files. It is the
engine's ground truth for GLM-5.3-Flash. Every claim in it cites a file and line.

## Origin

| File | Origin | Pinned revision |
|---|---|---|
| `config.json`, `generation_config.json`, `tokenizer_config.json`, `chat_template.jinja`, `processor_config.json`, `LICENSE`, `MODEL_CARD.md` (was `README.md`) | https://huggingface.co/zai-org/GLM-5.3-Flash | commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` (last modified 2026-10-15) |
| `configuration_glm5_next.py`, `modeling_glm5_next.py`, `processing_glm5_next.py`, `image_processing_glm5_next.py`, `video_processing_glm5_next.py` | https://github.com/huggingface/transformers, `src/transformers/models/glm5_next/` | commit `2905ee39688c2da7d4c65924ab4eeef69a1fb629` (2026-12-18) |

The model repository ships no `modeling_*.py` of its own: `config.json` names
`Glm5NextForConditionalGeneration` with `transformers_version` 5.16.0, so the modeling code
lives in the transformers package. `modeling_glm5_next.py` is generated from
`modular_glm5_next.py` in that repository; the modular file and `tokenizer.json` (20 MB),
`model.safetensors.index.json` (8 MB) and the supporting transformers modules
(`masking_utils.py`, `cache_utils.py`, `conversion_mapping.py`, `vision_utils.py`) are kept
outside this repository and are not copied here.

The transformers implementation does not include the MTP (NextN) layer. The checkpoint does
(`model.language_model.layers.45.*`). The only reference code for MTP is the llama.cpp fork;
`SPEC.md` marks every MTP statement accordingly.

## Licence of these files

- Model files (`config.json`, `generation_config.json`, `tokenizer_config.json`,
  `chat_template.jinja`, `processor_config.json`, `MODEL_CARD.md`): MIT, copyright 2026
  Z.AI Co., Ltd. The licence text is in `LICENSE`.
- transformers source files: Apache License 2.0, copyright 2026 the HuggingFace Team (header in
  each file).

Both licences permit redistribution in this GPL-3.0 repository with the notices kept. Nothing
here is model weights.

## Not included

- Weights (`model-*.safetensors`, 328 GB FP8) and `tokenizer.json` (the BPE vocabulary and
  merges). The tokenizer facts the engine needs (pre-tokenizer regex, special-token ids) are
  written out in `SPEC.md`.
- The Z.ai blog post for GLM-5.3-Flash. It is a JavaScript-rendered page; its text was extracted
  from the page bundle into the notes repo. It contains benchmarks and sampling footnotes, no
  architecture numbers beyond "320B total, 18B active".

## Reference build of the llama.cpp fork

The fork's CPU build is the parity target for the CPU engine (`SPEC.md` "Authority" and
`tools/glm5-ref/README.md`). Pinned:

- Repository `xerootg/llama.cpp`, commit `028082ef8` (main after the bank-invariance merge, #27).
- Built by `tools/glm5-ref/build_fork.sh`: `GGML_CUDA=OFF GGML_NATIVE=OFF GGML_CPU_REPACK=OFF
  GGML_LLAMAFILE=OFF GGML_OPENMP=ON`; on aarch64 `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`
  (no i8mm), on x86_64 AVX2, FMA, F16C, no AVX-512.
- Runtime: flash attention enabled, K cache f16, one sequence, the prompt as one batch. The fork
  resolves its fused mHC pre, comb and post ops and the fused top-k mask to enabled on the CPU.
- The golds of the tiny GGUF were made on aarch64; `golden.json` records the fork commit, the
  architecture and the build flags, and `run_fork.sh` refuses any other fork commit.

The fork's `LLAMA_LOGITS_FNV` digest is FNV-1a 64 with offset basis `1469598103934665603`, one
decimal digit short of the standard basis `14695981039346656037`. fwe's logit digests use the
fork's value so the two compare directly.

## Reference order of the quantized dot products

ggml's CPU matmul quantizes the activation to the weight type's `vec_dot_type` (Q8_0 for Q8_0, Q8_K
for every K and IQ type) and calls the type's `vec_dot`. `tools/glm5-ref/quantdump.cpp` digests,
for every quantized tensor of the tiny GGUF, the dequantized rows, the quantized activation bytes
and the `vec_dot` results. Built from the pinned fork on an x86_64 box (AVX2) and on an aarch64 box
(NEON, the flags above) it gave:

- dequantized rows: identical on both, for every type;
- Q8_0 and Q8_K activation bytes: identical on both;
- `vec_dot` results: different for every K and IQ type, and for 643 of the 645 Q8_0 tensors. The
  integer block sums agree; the `f32` folding of the block scales does not (different partial
  sums, and GCC fuses different multiplies into adds).

So the two builds do not give the same logits, and fwe can match one of them. The parity box is
aarch64, so fwe-core's reference dot for GLM (`fwe_core::ggml_dot`) is the **NEON order** of
`ggml/src/ggml-cpu/arch/arm/quants.c` at the pinned commit, read from the source and from the
fused instructions in the built library. `crates/glm5-fixture/data/ggml_dots.txt` holds the aarch64
digests and a test there checks fwe-core against them, including one long accumulation per tensor
and an activation built to land on rounding ties.

BF16 is not part of that check: neither production GGUF carries a BF16 tensor (next section), so
the tiny GGUF has none either.

## Quantisation types in the production GGUFs

Read from the GGUF headers (`tools/glm5-ref/inventory.py`).

`GLM-5.3-Flash-UD-Q4_K_XL` (1412 tensors): F32 for every norm, `hc_*_base`, `hc_*_scale`,
`ssm_a`, `ssm_dt`, the three `ssm_conv1d_*`, `exp_probs_b`, `ffn_gate_inp`, `indexer.proj`,
`indexer.k_norm` and `indexer_compressor_ape`; Q8_0 for everything else except the routed experts,
including `token_embd`, `output`, `hc_*_fn`, `attn_k_b`, `attn_v_b` and `nextn.eh_proj`; routed
experts gate and up Q4_K (42 layers) or Q5_K (1), down Q5_K (40) or Q6_K (3). No BF16 tensor.

`GLM-5.3-Flash-UD-Q2_K_XL` (type counts from the fork's load log): F32 638, Q8_0 346, Q2_K 2,
Q3_K 1, Q4_K 1, Q5_K 181, Q6_K 117, IQ2_XS 82, IQ3_XXS 41, IQ4_XS 3. No BF16 tensor.

## Chat template embedded in the GGUF

The `tokenizer.chat_template` of the production `UD-Q4_K_XL` GGUF is **not** byte-equal to
`chat_template.jinja` here (sha256 `a4fddbbf…` against `2614a3c8…`). It differs in twelve hunks:

- Syntax rewrites with the same meaning: `x[0]` written `x.0`, string `+` written `~`.
- The tool-result reordering block (matching `tool` messages to the preceding assistant's
  `tool_calls` by id) is rewritten from list building, `unique` and `sort` into nested loops.
- Two hunks that can change the output: the GGUF renders message content with `{%- else -%}
  {{- content }}` where the HF template has `{%- elif content is not none -%}{{- content -}}`,
  so the GGUF keeps whitespace after the content that the HF template trims, and renders a
  `none` content where the HF template renders nothing.

So the reference for rendering the HF template is transformers' `apply_chat_template`, not the
fork's `/apply-template` on the production GGUF.
