# GLM-5.3-Flash architecture spec (ground truth for fwe-engine)

Written Friday 2026-12-18 from primary sources. Every claim carries a tag:

- `[cfg]` `config.json` in this directory (HF commit 46a050be).
- `[hf:N]` `modeling_glm5_next.py` line N (transformers commit 2905ee39). `[hfcfg:N]` = `configuration_glm5_next.py`.
- `[mask:N]` / `[cache:N]` / `[convmap:N]` = transformers `masking_utils.py`, `cache_utils.py`, `conversion_mapping.py` (same commit, kept in fwe-notes `docs/refs/glm/transformers_support/`).
- `[idx]` `model.safetensors.index.json` (tensor names, FP8 scale presence).
- `[tok]` `tokenizer.json`; `[tpl]` `chat_template.jinja`; `[gen]` `generation_config.json`; `[proc]` `processor_config.json`.
- `[fork:N]` llama.cpp fork `src/models/glm5-next.cpp` line N (fork main 355f5aa2, 2026-12-18); `[conv:N]` fork `conversion/glm.py`; `[quant:N]` fork `src/llama-quant.cpp`.
- `[glm5 §x]` GLM-5 technical report arXiv 2602.15763; `[kimi §x]` Kimi Linear 2510.26692; `[dsv32 §x]` DeepSeek-V3.2 2512.02556; `[mhc §x]` 2512.24880; `[mtp]` 2404.19737.

Three kinds of source are kept apart: **paper** (what the authors say), **model code** (what transformers computes), **fork code** (what the fork computes). Where they disagree it is said so.

A warning first. **The GLM-5 technical report does not describe GLM-5.3-Flash.** It describes GLM-5 (744B, 80 layers, MLA with head dim 256, 256 experts) `[glm5 §2.1, Table 10]`. It never mentions KDA, hyper-connections, k-pool indexing or the 45-layer model. The Flash architecture exists in writing only in `config.json`, the transformers code, the model card's one paragraph, and three third-party papers. The report is still useful for the design rationale of pieces Flash shares (MLA-256, DSA, MTP) and that is how it is cited below.

## 1. Model identity and sizes

| Fact | Value | Source |
|---|---|---|
| Name, class | `Glm5NextForConditionalGeneration`, `model_type` `glm5_next`, text `glm5_next_text`, vision `glm5_next_vision` | `[cfg]` |
| Size | 320B total, 18B active ("320B-A18B") | model card; zai-org/GLM-5 README table; fork `LLM_TYPE_320B_A18B` `[fork:56]` |
| Parameter count check from shapes | 313.3B trunk, 320.8B with the NextN block, 17.4B active without NextN (computed from the shapes in section 3) | this spec |
| Checkpoint | FP8 e4m3, block [128,128] weight scales (`weight_scale_inv`), `activation_scheme: dynamic`, 1509 modules not converted; 76,108 tensors; 328,326,771,576 bytes | `[cfg quantization_config]`, `[idx]` |
| Context | `max_position_embeddings` 1,048,576 | `[cfg]` |
| Trunk layers | 45 (`num_hidden_layers`), plus `num_nextn_predict_layers` 1 (layer index 45 in the checkpoint) | `[cfg]`, `[idx]` |
| Hidden size | 4096 | `[cfg]` |
| Vocab | 154,880 rows; 154,856 ids in use (154,820 BPE + 36 added) | `[cfg]`, `[tok]` |
| Tied embeddings | no (`tie_word_embeddings` false, separate `lm_head.weight`) | `[cfg]`, `[idx]` |
| Compute dtype of the reference | bfloat16 activations with fp32 islands listed in section 4 | `[cfg dtype]`, `[hf:1409-1419]` |

## 2. Layer schedule

`[cfg layer_types]`: 45 entries, `linear_attention` (KDA) at every index except `i % 4 == 3`, which is `deepseek_sparse_attention` (the config's spelling; the code normalizes `full_attention` to `indexed_attention` and treats anything not `linear_attention` as the DSA block `[hfcfg:166-168]`, `[hf:1319-1323]`).

- KDA layers (34): 0,1,2, 4,5,6, 8,9,10, ... 44. `[cfg linear_attn_config.kda_layers]`
- DSA layers (11): 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43. `[cfg linear_attn_config.full_attn_layers]`
- Ratio 3:1 KDA to DSA, as Kimi Linear recommends `[kimi §3, Table 1]`.
- FFN: `mlp_layer_types` = dense for layers 0,1,2 (`first_k_dense_replace` 3), sparse MoE for 3..44. `[cfg]`
- Indexer: `indexer_types` all 45 `"full"`. No layer reuses another layer's top-k. The `"shared"` mode exists in code `[hf:1172-1176, 1220-1224]` but is unused by this checkpoint.
- NextN block (layer 45): a DSA attention block with its own indexer plus a MoE FFN, no hyper-connection tensors. `[idx]`, section 10.

Residual stream: `hc_mult` 4 streams of 4096 each (`mhc: true`). `[cfg]`

## 3. Tensors and shapes

Shapes are PyTorch `[out, in]`. Names are the checkpoint names `[idx]`; the transformers module path differs for a few (renamed at load: `indexer.weights_proj` to `indexer.selector.weights_proj`; `self_attn.{f_a_proj,f_b_proj,dt_bias,A_log}` to `self_attn.forget_gate.*`; `hc_attn_*` to `attn_hc.{fn,base,scale}`; `hc_ffn_*` to `ffn_hc.*`; the three conv1d weights are concatenated along dim 0 into one `self_attn.conv1d.weight`; per-expert `gate_proj`/`up_proj` are stacked and concatenated into `experts.gate_up_proj`, `down_proj` stacked into `experts.down_proj`) `[convmap:859-905]`.

"FP8" below means the tensor has a `weight_scale_inv` companion in the index; "bf16" means it has none and is not in the fp32 list; "fp32" means transformers forces fp32 (`_keep_in_fp32_modules_strict`: `e_score_correction_bias`, `gate.weight`, `conv1d`, `dt_bias`, `A_log`, `attn_hc.base`, `attn_hc.scale`, `ffn_hc.base`, `ffn_hc.scale`) `[hf:1409-1419]`.

### 3.1 Global

| Tensor | Shape | Dtype | Source |
|---|---|---|---|
| `model.language_model.embed_tokens.weight` | [154880, 4096] | bf16 | `[idx]`, `[hf:1474]` |
| `model.language_model.norm.weight` | [4096] | bf16 | `[hf:1478]` |
| `lm_head.weight` | [154880, 4096] | bf16 | `[hf:2179]` |

### 3.2 Every trunk layer `model.language_model.layers.{i}.` (i in 0..44)

| Tensor | Shape | Dtype | Source |
|---|---|---|---|
| `input_layernorm.weight` | [4096] | bf16 | `[hf:1329]` |
| `post_attention_layernorm.weight` | [4096] | bf16 | `[hf:1330]` |
| `hc_attn_fn` | [24, 16384] = [(2+4)*4, 4*4096] | bf16 (cast to fp32 at use) | `[hf:288-289, 301]` |
| `hc_attn_base` | [24] | fp32 | `[hf:290]` |
| `hc_attn_scale` | [3] | fp32 | `[hf:291]` |
| `hc_ffn_fn`, `hc_ffn_base`, `hc_ffn_scale` | same three shapes | same | `[hf:1333]` |

### 3.3 KDA layer (34 layers), `self_attn.`

All bf16 unless noted. `linear_attn_config`: 64 heads, head_dim 128, conv kernel 4, gate lower bound -5.0 `[cfg]`. `qkv_dim` = 64*128 = 8192 `[hf:690]`.

| Tensor | Shape | Notes | Source |
|---|---|---|---|
| `q_proj.weight`, `k_proj.weight`, `v_proj.weight` | [8192, 4096] each | no bias | `[hf:697-699]` |
| `q_conv1d.weight`, `k_conv1d.weight`, `v_conv1d.weight` | [8192, 1, 4] each | depthwise, no bias; loaded as one `conv1d.weight` [24576, 1, 4] in q,k,v order; module dtype fp32 | `[hf:702-710]`, `[convmap:897-904]` |
| `f_a_proj.weight` | [128, 4096] | forget gate low rank | `[hf:342]` |
| `f_b_proj.weight` | [8192, 128] | | `[hf:343]` |
| `dt_bias` | [8192] | fp32 | `[hf:344]` |
| `A_log` | [64] | fp32, per head | `[hf:345]` |
| `b_proj.weight` | [64, 4096] | beta logits, one per head | `[hf:713]` |
| `g_a_proj.weight` | [128, 4096] | output gate low rank | `[hf:715]` |
| `g_b_proj.weight` | [8192, 128] | | `[hf:716]` |
| `o_norm.weight` | [128] | gated RMSNorm over head_dim | `[hf:717]` |
| `o_proj.weight` | [4096, 8192] | | `[hf:718]` |

None of the KDA tensors carry `weight_scale_inv` `[idx layer 0]`: the whole KDA block is bf16 in the FP8 checkpoint.

### 3.4 DSA (MLA + indexer) layer (11 layers + NextN), `self_attn.`

MLA dims `[cfg]`: 64 heads, `q_lora_rank` 1536, `kv_lora_rank` 512, `qk_nope_head_dim` 256, `qk_rope_head_dim` 0, `v_head_dim` 256, `qk_head_dim` = 256 `[hfcfg:198]`. `attention_bias` false. Indexer dims: `index_n_heads` 32, `index_head_dim` 128, `index_topk` 2048, `index_kpool` 4, `index_kpool_always_select_tail` true.

| Tensor | Shape | Dtype | Source |
|---|---|---|---|
| `q_a_proj.weight` | [1536, 4096] | FP8 | `[hf:1197]` |
| `q_a_layernorm.weight` | [1536] | bf16 | `[hf:1198]` |
| `q_b_proj.weight` | [16384, 1536] = [64*256, 1536] | FP8 | `[hf:1199]` |
| `kv_a_proj_with_mqa.weight` | [512, 4096] (kv_lora_rank + 0 rope) | FP8 | `[hf:1201-1205]` |
| `kv_a_layernorm.weight` | [512] | bf16 | `[hf:1206]` |
| `kv_b_proj.weight` | [32768, 512] = [64*(256+256), 512] | bf16 | `[hf:1207-1211]` |
| `o_proj.weight` | [4096, 16384] | FP8 | `[hf:1213-1217]` |
| `indexer.wq_b.weight` | [4096, 1536] = [32*128, 1536] | bf16 | `[hf:1064]` |
| `indexer.wk.weight` | [128, 4096] | bf16 | `[hf:1065]` |
| `indexer.k_norm.weight`, `indexer.k_norm.bias` | [128], [128] | bf16; `nn.LayerNorm(128, eps=1e-6)` with bias | `[hf:1066]` |
| `indexer.weights_proj.weight` | [32, 4096] | bf16 | `[hf:951]` |
| `indexer.index_kpool_compress_ape` | [4, 128] = [kpool, head_dim] | bf16 (cast fp32 at use) | `[hf:1070]` |
| `indexer.index_kpool_compress_gate` | [128, 4096] | bf16 | `[hf:1071]` |

Fork split: `kv_b_proj` is split at conversion into `attn_k_b` [256, 512, 64] (k part, transposed per head) and `attn_v_b` [512, 256, 64] `[conv:527-536]`, `[fork:135-136]`.

### 3.5 Dense FFN (layers 0,1,2), `mlp.`

`gate_proj.weight`, `up_proj.weight` [12288, 4096]; `down_proj.weight` [4096, 12288]; all FP8; no bias `[hf:94-96]`, `[idx layer 0]`.

### 3.6 MoE FFN (layers 3..44 and NextN), `mlp.`

| Tensor | Shape | Dtype | Source |
|---|---|---|---|
| `gate.weight` | [288, 4096] | fp32 | `[hf:158]` |
| `gate.e_score_correction_bias` | [288] | fp32 buffer | `[hf:163]` |
| `experts.{e}.gate_proj.weight`, `experts.{e}.up_proj.weight` | [2048, 4096] each, e in 0..287 | FP8 | `[hf:118]`, `[idx]` |
| `experts.{e}.down_proj.weight` | [4096, 2048] | FP8 | `[hf:119]` |
| `shared_experts.gate_proj.weight`, `shared_experts.up_proj.weight` | [2048, 4096] (`moe_intermediate_size * n_shared_experts` = 2048*1) | FP8 | `[hf:203-205]` |
| `shared_experts.down_proj.weight` | [4096, 2048] | FP8 | |

### 3.7 NextN / MTP block `model.language_model.layers.45.`

Present in the checkpoint `[idx]`, ignored by transformers (`_keys_to_ignore_on_load_unexpected = [r"layers\.45\.", r"layers\.\d+\.shared_head\."]` `[hf:1420]`), loaded by the fork `[fork:175-182]`.

| Tensor | Shape | Source |
|---|---|---|
| `eh_proj.weight` | [4096, 8192] | `[idx]`, fork `{2*n_embd, n_embd}` `[fork:176]` |
| `enorm.weight`, `hnorm.weight` | [4096], [4096] | `[fork:177-178]` |
| `input_layernorm.weight`, `post_attention_layernorm.weight` | [4096] | `[idx]` |
| `self_attn.*` | exactly the DSA set of 3.4, indexer included | `[idx]` |
| `mlp.*` | exactly the MoE set of 3.6 | `[idx]` |
| `shared_head.norm.weight` | [4096] | `[idx]` |
| not present: `embed_tokens`, `shared_head.head`, any `hc_*` | | `[idx]`; fork falls back to `model.tok_embd` and `model.output` `[fork:637-638, 716]` |

### 3.8 Vision tower `model.visual.`

`vision_config` `[cfg]`: depth 24, hidden 1024, 16 heads (head_dim 64), intermediate 4096, patch 14, temporal patch 2, spatial merge 2, `out_hidden_size` 4096, `projection_intermediate_size` 10240, `attention_bias` true, `rms_norm_eps` 1e-5, `swiglu_limit` 10, `image_size` 448, `in_channels` 3. All bf16.

| Tensor | Shape | Source |
|---|---|---|
| `patch_embed.proj.weight`, `.bias` | Conv3d [1024, 3, 2, 14, 14], [1024] | `[hf:1757-1758]` |
| `blocks.{b}.norm1.weight`, `norm2.weight` | [1024] | `[hf:1722-1723]` |
| `blocks.{b}.attn.qkv.weight`, `.bias` | [3072, 1024], [3072] | `[hf:1638]` |
| `blocks.{b}.attn.proj.weight`, `.bias` | [1024, 1024], [1024] | `[hf:1639]` |
| `blocks.{b}.attn.q_norm.weight`, `k_norm.weight` | [64] | `[hf:1644-1645]` |
| `blocks.{b}.mlp.gate_proj`, `up_proj` (+bias) | [4096, 1024] | `[hf:1551-1552]` |
| `blocks.{b}.mlp.down_proj` (+bias) | [1024, 4096] | `[hf:1553]` |
| `post_layernorm.weight` | [1024] | `[hf:1856]` |
| `downsample.weight`, `.bias` | Conv2d [4096, 1024, 2, 2], [4096] | `[hf:1850-1855]` |
| `merger.proj.weight` | [4096, 4096] (no bias) | `[hf:1569]` |
| `merger.post_projection_norm.weight`, `.bias` | LayerNorm [4096] | `[hf:1570]` |
| `merger.gate_proj.weight`, `up_proj.weight` | [10240, 4096] | `[hf:1571-1572]` |
| `merger.down_proj.weight` | [4096, 10240] | `[hf:1573]` |

## 4. Norms, epsilons and precision islands (model code)

- `Glm5NextTextRMSNorm` `[hf:68-82]`: `x32 = x.float(); x32 *= rsqrt(mean(x32^2) + eps); return weight * x32.to(input_dtype)`. Note the cast back to bf16 **before** the weight multiply. eps = `rms_norm_eps` = 1e-5 for every text RMSNorm (`input_layernorm`, `post_attention_layernorm`, `q_a_layernorm`, `kv_a_layernorm`, final `norm`) `[hf:1198,1206,1329-1330,1478]`.
- `Glm5NextTextUnweightedRMSNorm` `[hf:217-223]` (mHC input): `x * rsqrt(mean(x.float()^2) + 1e-5)`, applied to the fp32 flattened streams.
- `Glm5NextTextRMSNormGated` `[hf:370-389]` (KDA output): all fp32, `weight.float() * normed`, then `* sigmoid(gate.float())`, cast back. eps 1e-5.
- Indexer `k_norm` = `nn.LayerNorm(128, eps=1e-6)` with bias `[hf:1066]`. The only LayerNorm in the text model. The fork writes `layer_norm_eps` 1e-6 to GGUF for it `[conv:466]`.
- L2 norm (KDA q, k): `x / sqrt(sum(x^2) + 1e-6)` in fp32 `[hf:503-511]`. Deliberately `sqrt` then divide, "to match original triton"; FLA adds eps instead of `max(.., eps)`.
- Router: logits and sigmoid in fp32 (`moe_router_dtype: float32`) `[hf:167]`.
- Vision RMSNorm `[hf:1590-1604]`: same form as the text one; eps 1e-5. Vision merger uses `nn.LayerNorm(4096)` default eps 1e-5 `[hf:1570]`.

## 5. Decoder layer and mHC residual stream (model code, paper)

### 5.1 Layer order `[hf:1336-1385]`

```
residual = streams                               # [S, 4, 4096]
post, comb, x = attn_hc(streams)                 # collapse to [S, 4096]
x = input_layernorm(x)
y = self_attn(x)                                 # KDA or DSA
streams = post[:, :, None] * y[:, None, :] + comb^T @ residual     # per token: streams[i] = post[i]*y + sum_j comb[j,i]*residual[j]
residual = streams
post, comb, x = ffn_hc(streams)
x = post_attention_layernorm(x)
y = mlp(x)                                       # dense SwiGLU or MoE
streams = post*y + comb^T @ residual
```

`post` and `comb` are cast to the hidden dtype (bf16) before the combine `[hf:1372-1374, 1381-1383]`. Entry: `streams = embed(tokens)` replicated 4 times `[hf:1526]`. Exit: `norm(mean over the 4 streams)` `[hf:328-332, 1542]`, then `lm_head`.

### 5.2 mHC coefficients `[hf:293-325]`

For one token, streams `x` [4, 4096]:

```
flat  = x.view(16384).float()
flat  = flat * rsqrt(mean(flat^2) + 1e-5)                      # unweighted RMSNorm over all 16384 values
m     = fn.float() @ flat                                       # [24]
pre_w, post_w, comb_w = m[0:4], m[4:8], m[8:24]
pre_b, post_b, comb_b = base[0:4], base[4:8], base[8:24]        # fp32
s_pre, s_post, s_comb = scale[0], scale[1], scale[2]            # fp32
pre   = sigmoid(pre_w * s_pre + pre_b) + 1e-6                   # [4]
post  = 2 * sigmoid(post_w * s_post + post_b)                   # [4]
C     = softmax(comb_w.view(4,4) * s_comb + comb_b.view(4,4), dim=-1) + 1e-6
C     = C / (C.sum(dim=-2) + 1e-6)                              # column normalization
repeat 19 times (hc_sinkhorn_iters - 1):
    C = C / (C.sum(dim=-1) + 1e-6)                              # row normalization
    C = C / (C.sum(dim=-2) + 1e-6)                              # column normalization
collapsed = sum_s pre[s] * x[s]  -> cast to bf16               # [4096]
```

`C[j, i]` with j = source stream, i = destination stream, since the combine is `C^T @ residual` `[hf:1372-1374]`. `hc_eps` 1e-6, `hc_sinkhorn_iters` 20 `[cfg]`.

Paper: `[mhc §4.2 eq.7-9]` writes `H_pre = sigma(.)`, `H_post = 2 sigma(.)`, `H_res = Sinkhorn-Knopp(.)` starting from `exp(.)` with `t_max = 20`, column then row per iteration; the RMSNorm weight is absorbed into the projection `[mhc §4.3.1]`, which is why the model has an unweighted norm. The model code's `softmax(.) + eps` start is the paper's `exp(.)` followed by one row normalization and an epsilon floor. The paper's rationale: doubly stochastic `H_res` keeps the composite residual mapping across depth non-expansive and mean-preserving `[mhc §4.1]`; training overhead 6.7 % at n = 4 `[mhc §4.3]`; the fused apply kernel reads (n+1)C and writes nC elements `[mhc §4.3.1]`. The third-party paper 2609.09793 confirms "a four-wide hyper-connection residual" on the released weights.

### 5.3 Fork `[fork:414-590]`

Same algebra, in f32 throughout: `build_hc_pre` reshapes to [16384, T], `ggml_rms_norm(eps=1e-5)`, matmul with `hc_fn`, `sigmoid(pre*scale+base)+eps`, `2*sigmoid(post*scale+base)`, `build_hc_sinkhorn` = `soft_max` over the destination axis, `+eps`, column normalization, then `(iters-1) x (row, column)` `[fork:461-496]`. `build_hc_post` forms `x*post[dst] + sum_src residual[src]*comb[dst,src]` `[fork:555-590]`. The fused CUDA path (`dsv4-hc.cu`, `GGML_CUDA_FUSE_HC`) is written to reproduce the unfused kernels' rounding (`__fmul_rn`/`__fadd_rn`, no contraction). The fork asserts `hc_mult == 4` `[fork:53, 510]`. Disagreement with the model code: the fork never rounds `post`, `comb` or `collapsed` to bf16.

The graph above is the fork's unfused form. With its default context (`fused_dsv4_hc_pre/comb/post` on) the CPU build runs the fused `dsv4_hc_pre`, `dsv4_hc_comb` and `dsv4_hc_post` ops instead (`ops.cpp:11931-12250`), compiled with GCC's contraction on: `m*s+b` for `comb` and `e*(1/Σe)+eps` are fused, every Sinkhorn sum starts at eps and divides by multiplying with its reciprocal, the collapse fuses each `x*pre` term into a sum from zero, and the rebuild starts from `y*post` and fuses each residual term. The `pre` and `post` affine stays two ggml ops (two roundings). `fwe_core::glm5` follows this CPU rounding; the CUDA path rounds differently and is a separate target.

## 6. KDA layer (Kimi Delta Attention)

### 6.1 Paper `[kimi §3 eq.1, §3 "Neural Parameterization", Fig. 3]`

```
S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T      (S in R^{d_k x d_v})
o_t = S_t^T q_t
q,k = L2Norm(Swish(ShortConv(W x)));  v = Swish(ShortConv(W x));  d_k = d_v = 128
alpha (per channel) from a low-rank projection with rank = head dim; beta_t = sigmoid(W_beta x)
o_t = W_o ( Sigmoid(W_g_up W_g_down x) * RMSNorm(KDA(...)) )
```

Kimi Linear's hybrid is 3 KDA : 1 MLA, the MLA layers use NoPE, KDA carries all position information `[kimi §3, "No Position Encoding"]`. KV cache reduction up to 75 % `[kimi §1]`. Flash follows all of this (section 2 ratio, NoPE in section 7, sigmoid output gate below).

### 6.2 Model code `[hf:335-365, 503-565, 568-666, 724-857]`

For one layer, input `x` [S, 4096] (after `input_layernorm`):

```
mixed = cat(q_proj x, k_proj x, v_proj x)                        # [S, 24576]
mixed = causal depthwise conv1d(mixed, kernel 4, no bias, computed in fp32 (weight dtype), then SiLU, cast back to bf16)   [hf:404-500]
q, k, v = split(mixed, 8192 each) -> [S, 64, 128]
g_raw = f_b_proj(f_a_proj x).float() + dt_bias                   # [S, 8192] -> [S, 64, 128]
g     = -5.0 * sigmoid(exp(A_log[h]) * g_raw)                    # per channel log-decay, in (-5, 0)   [hf:355-359]
beta  = sigmoid(b_proj x)                                        # [S, 64]  [hf:774]
# recurrent form (decode) [hf:515-565], all fp32:
q = q / sqrt(sum q^2 + 1e-6);  k = k / sqrt(sum k^2 + 1e-6)
q = q * 128^-0.5
for each token: S = S * exp(g)[:, None]              # row (k-dim) wise decay, S is [64, 128(k), 128(v)]
                kv_mem = (S * k[:, None]).sum(-2)    # = k^T S   [64, 128(v)]
                delta  = (v - kv_mem) * beta[:, None]
                S     += k[:, :, None] * delta[:, None, :]
                o      = (S * q[:, None]).sum(-2)    # = q^T S
gate = g_b_proj(g_a_proj x).view(S, 64, 128)
out  = o_proj( RMSNormGated(o, gate).view(S, 8192) )             # fp32 norm * weight[128] * sigmoid(gate), eps 1e-5
```

Prefill uses a chunked algorithm with chunk 64 `[hf:568-666]`: per-chunk cumulative `g`, decay mask `exp(g_i - g_j)`, the WY/UT-transform inversion loop `[hf:621-627]`, inter-chunk `(q * exp(g)) @ S`, state update `S * exp(g_last) + (k * exp(g_last - g))^T @ v_new`. It is mathematically the same recurrence; its rounding differs from the recurrent form. The fallback softplus branch `[hf:363-365]` is dead for this checkpoint because `linear_lower_bound` is -5.0, not None.

Padding: `apply_mask_to_padding_states` zeroes padded positions before the projections `[hf:392-401, 732]`.

State per layer per sequence: `S` 64 x 128 x 128 fp32 = 4 MiB; conv state 3 x 8192 x 3 fp32 = 288 KiB. Over 34 layers about 143 MB per sequence in fp32.

### 6.3 Fork `[fork:193-227, 953-1025]`, `conversion/glm.py`

- Conv is applied per projection with the three separate conv weights (`ssm_q_conv`, `ssm_k_conv`, `ssm_v_conv`, stored `[4, 1, 8192]`) `[fork:98-107, 963-965]`, `ggml_ssm_conv` then `ggml_silu` `[fork:222-224]`. Equivalent to the model's one concatenated conv.
- `ssm_a` holds `-exp(A_log)` (negated at conversion `[conv:551-553]`); gate: `g1 = (f_b(f_a x) + dt_b) * ssm_a; g1 = sigmoid(-g1) * lower_bound` `[fork:977-981]`. Since `-g1 = exp(A_log)*g_raw`, this equals the model's `-5 * sigmoid(exp(A_log) g_raw)`. Softplus branch `[fork:983-985]` only if no lower bound.
- `build_gdn_l2_norm(x, 1e-6)` = `rms_norm(x, eps/n) * n^-0.5` = `x / sqrt(sum x^2 + eps)` (`models.h:14-18`): same function, different rounding.
- `build_recurrent_attn` -> `ggml_gated_delta_net_ext` with per-channel `g` (`g->ne[0] == S_v` allowed, `delta-net-base.cpp:30`), state `[128, 128, 64, n_seqs]` f32. The CUDA kernel's prologue does the q/k rms scaling "with the same order of the sums" as the f32 rms_norm kernel (`gated_delta_net.cu:33`).
- Output: `RMSNorm(o) * sigmoid(g2)` then `wo` `[fork:1009-1021]`. Same as the model.
- The fork's quantizer keeps `ssm_f_a`, `ssm_f_b`, `ssm_g_a`, `ssm_g_b`, `ssm_beta` unquantized `[quant:418-430]` and `ssm_a`, `ssm_dt` f32 `[conv:567-571]`. The production GGUFs store those five projections as Q8_0 in every KDA layer; fwe follows the file.
- CPU rounding (aarch64 build, read from its disassembly; fwe's `kda.rs` follows it): `ssm_conv` rounds each of the four products and adds them from the oldest tap, unfused (`fmul` then `fadd`); `ggml_silu` runs whole groups of four through ggml's NEON polynomial `ggml_v_expf`, the rest through libm `expf`; `gated_delta_net` (`ops.cpp:11668-11870`) keeps `S` transposed (row `j` = value channel), decays it by libm `expf(g)`, takes `ggml_vec_dot_f32` (four four-lane fused accumulators, added `(a0+a2)+(a1+a3)` then lanes pairwise), `delta = (v - dot) * beta` unfused, the outer-product update fused (`ggml_vec_mad_f32`), and scales the output, not q, by `128^-0.5`. Gate, beta, L2 norm and the output norm and gate are one ggml op per step, each rounded on its own.

## 7. DSA layer: NoPE MLA with k-pool indexer

### 7.1 Paper `[dsv32 §2.1 eq.1-2]`, `[glm5 §2.1, §2.1.1]`

Lightning indexer `I_{t,s} = sum_{j=1..H_I} w_{t,j} ReLU(q^I_{t,j} . k^I_s)`, ReLU "for throughput", small head count, FP8-friendly; attention is then over `{c_s : I_{t,s} in Top-k(I_{t,:})}` with k = 2048 key-value tokens `[dsv32 §2.1.1]`; DSA is instantiated in the MQA mode of MLA so one latent is shared by all query heads `[dsv32 §2.1]`. GLM-5 report: DSA is "lossless by construction", reduces attention compute "roughly 1.5-2x for long sequences", DSA continued pre-training on sequences of 202,752 tokens, selecting 2048 tokens `[glm5 §2.1.1]`; MLA head dim raised from 192 to 256 with a third fewer heads to cut decode compute, which is the MLA-256 variant `[glm5 §2.1]`. Flash's values (256 nope dims, 64 heads, kv rank 512, q rank 1536, indexer 32 heads x 128) are GLM-5's Table 10 values except the q rank (2048 in GLM-5) and the complete absence of RoPE dims.

Flash's indexer differs from DeepSeek-V3.2's in three ways, all model-code facts: it scores pools of 4 tokens instead of single tokens, its keys are LayerNormed with a bias, and it has no RoPE at all (DSv3.2 partially rotates indexer q and k, Fig. 2).

### 7.2 Model code: attention `[hf:1170-1311]`

```
q_resid = q_a_layernorm(q_a_proj x)                              # [S, 1536]
q       = q_b_proj(q_resid).view(S, 64, 256)                     # no rope part
kv      = kv_a_proj_with_mqa x                                   # [S, 512]; qk_rope_head_dim = 0 so there is no k_rot
k_pass  = kv_a_layernorm(kv)                                     # [S, 512] -- this is what the cache stores  [hf:1264, 1267-1269]
k_nope, v = split(kv_b_proj(k_pass).view(S, 64, 512), [256, 256]) # expanded per query head  [hf:1236-1237]
scores  = q . k_nope * 256^-0.5                                  # scaling = qk_head_dim^-0.5  [hf:1218]
mask    = 0 where position in topk_indices (and >= 0), else dtype-min  [mask:1635-1657]
attn    = softmax(scores + mask, fp32).to(bf16) @ v             # eager  [hf:1158-1164]
out     = o_proj(attn.view(S, 16384))
```

No positional encoding anywhere in the DSA block: `position_embeddings=None` is passed with the comment "Key change using NoPE" `[hf:1534-1535]`; the config validator rejects `qk_rope_head_dim > 0` `[hfcfg:223-226]`. `mla_use_nope`, `indexer_rope_interleave`, `index_kpool_compress` and `index_share_for_mtp_iteration` in `config.json` are read by nothing in the transformers code (grep of configuration and modeling files); the fork asserts `mla_use_nope` and rope dim 0 at conversion `[conv:477]`.

### 7.3 Model code: indexer `[hf:860-1130]`

```
q_I   = wq_b(q_resid).view(S, 32, 128)                           # from the shared q_resid  [hf:1112]
k_I   = LayerNorm_128(wk x)                                      # [S, 128], eps 1e-6, with bias  [hf:1113]
gates = x @ compress_gate^T                                      # [S, 128]  [hf:1114]
# pooling: consecutive valid tokens in groups of 4 (prepare_compression_groups [hf:982-1046]);
# the incomplete last group is the "tail" and is carried to the next step
w_m   = softmax over the 4 members m of (gates[m] + ape[m])      # per channel, fp32  [hf:1122]
K_g   = sum_m w_m * k_I[m]                                       # pooled key [128], one per complete group  [hf:1123]
# scoring (Glm5NextTextIndexerSelector [hf:938-979]), fp32:
s[g]  = sum_h ( weights[h] * 32^-0.5 ) * ReLU( 128^-0.5 * q_I[h] . K_g ),  weights = weights_proj(x)  # [S, n_groups]
# selection (select_compression_indices [hf:872-935]):
#   candidate groups = complete groups whose last member is <= the query (complete_groups = count // 4);
#   groups outside the sequence or incomplete get -inf
#   pick top (2048 // 4 = 512) groups by s[g]  (torch.topk; "deterministic" stable sort is a non-default option [hf:860-869])
#   expand each to its 4 token positions -> 2048 positions; pad with -1 when fewer groups exist
#   if include_tail: append complete_groups*4 + {0,1,2}, masked to -1 where >= count  -> up to 2051 positions
#   convert valid-token ranks to physical KV indices through the cumulative mask (searchsorted)
```

Consequences the engine must reproduce:

- Budget counts tokens (2048) and groups (512); the tail (0 to 3 tokens) is extra `[hf:880-886]`. Maximum attended positions per query: 2051.
- A query whose count is a multiple of 4 has an empty tail and its own position sits in the last complete group, which is only attended if that group is in the top 512. A token can therefore miss itself. The fork has the same rule `[fork:1132-1135]`, `llama-memory-hybrid-idx.cpp:1082-1100`.
- With fewer than 512 complete groups (prompt shorter than 2048 tokens) every complete group is selected: attention is dense over all tokens.
- Incomplete groups are never scored `[hf:908-913]`. Pool state must be carried across decode steps (`compression_tails`, `update_compressed_states` `[cache:326-409]`).
- `-1` indices mean "unavailable" and are dropped by the mask builder `[mask:1611-1632]`.
- `attention_mask` for this layer type is the cumulative valid-token count, right aligned (`create_compression_mask` `[mask:1700-1750]`), which is how padding and packing are handled.

Cache per DSA layer per token: latent 512 bf16 (1 KiB); indexer raw key 128 + gate 128 (needed until its group completes); one pooled key 128 per 4 tokens.

### 7.4 Fork `[fork:230-395, 1027-1168, 1170-1304]`

- MLA with weight absorption: `q_absorbed = q . wk_b` per head -> [512, 64, T]; keys and values are both the cached latent (`v` is a view of `k` `[fork:1205-1206]`); `build_attn_mha(..., layer.wv_b, n_sel, kq_scale = 256^-0.5)` applies `wv_b` after the attention `[fork:1283, 1293]`. Same math as expanding `kv_b_proj`, different rounding, and the cache holds only the 512 latent (`n_embd_head_v_full = n_lora_kv` `[fork:19]`). K-only cache with f16 mask under flash attention `[fork:1063]`.
- Indexer rows cache `key | gate | pooled` (3 x 128) per token `[fork:1053-1057]`; the pooled key is written into the row of the pool's last member `[hybrid-idx:965]`. Pools are consecutive cells of a sequence; a pool is visible to a token when its last member's position is at or before the token's `[hybrid-idx:1057-1063]`; tail = the last `(pos - pos_min + 1) % 4` tokens `[hybrid-idx:1088-1100]`. Identical to the model's rule for a single unpadded sequence. The indexer cache has the attention cache's type (F16 by default), so the key and gate are rounded to F16 before pooling and the pooled key is rounded to F16 before scoring; the model keeps them in bf16.
- CPU arithmetic (fwe's `glm5_indexer`): the key's LayerNorm is three ops (`ggml_norm`: mean as the `f64` sum rounded to `f32` over the length in `f32`, variance summed in `f64` from NEON groups of four; then `mul` by the weight, `add` of the bias). Pooling: per channel `gate + ape`, `soft_max` over the 4 members (the 4 exponentials are ggml's NEON `expf`, summed in `f32` before widening), times `1 / sum` rounded to `f32`, times the member's key, `sum_rows` in `f64` in member order. `lightning_indexer`: per pool, `score += MAX(q_h . K, 0) * w_h` over the heads in order, which GCC contracts into one fused multiply-add per head (`q_h . K` is `ggml_vec_dot_f32`), then `+ mask`. The fused `top_k_mask` (the fork's default) keeps the cells of every picked pool whose score is above `-inf` and the tail cells; the order of the picked pools does not reach the mask.
- Pooling: `softmax` over the 4 members of `gate + ape` per channel, `sum(probs * k)` `[fork:1074-1082]`.
- Scaling folded: `weights = indexer_proj(x) * 1/sqrt(128 * 32)`, then `ggml_lightning_indexer(q, pooled, weights, pool_mask)` computes `sum_h w_h ReLU(q_h . K_g)` plus the additive pool mask `[fork:1094-1098]`. Because ReLU is positively homogeneous this equals the model's `(w * 32^-0.5) ReLU(128^-0.5 q.K)`; rounding differs. The CUDA kernel converts q to half2 for the MMA path (`lightning-indexer.cu:109, 136-139`), which the model never does.
- Selection: `ggml_top_k(score, 512)` (unordered) then either the fused `ggml_top_k_mask` or an ordering by score and `ggml_set_rows` scatter into a `[n_kv, T]` additive mask `[fork:1101-1167]`. Tie-breaking among equal scores is whatever the CPU top-k (`std::partial_sort` on `score[a] > score[b]`, a heap selection) or the CUDA radix/bitonic top-k does; the model's `torch.topk` is also unspecified on ties. fwe picks the earlier pool, so a reference is valid only where no cut falls on a tie (the rig's tie detector).
- The fork can split a multi-token verify step into one attention call per token to keep decode arithmetic identical (`exact_verify`, `[fork:1259-1291]`).
- CPU flash attention (`ggml-cpu/ops.cpp`, `flash_attn_ext_f16*`; fwe's `glm5_mla`): F32 queries, the F16 latent cache as keys and values, the selection as an F16 mask of 0 and -inf, F32 accumulation. Which path runs depends on the call: fewer than 64 queries per stream take one query at a time in cell order (online softmax: `s = dot * scale + mask`, `ms = expf(old - new)` on a new maximum, else `vs = expf(s - max)`; `acc = v * vs + acc` fused, `S = S * ms + vs` fused by GCC); 64 or more take the tiled path (64 queries by 64 cells; scores and value sums as chains of fused multiply-adds, the tile softmax through ggml's NEON `expf` with its sum in f64); with one stream, one query over 512 or more cells takes the split-KV path (one chunk of cells per thread, each run as the one-query path without the division, merged in chunk order as `acc * old + part * fresh` with the first product fused), so its result depends on the thread count. Which path runs also depends on the cache view's cell count (`n_kv`, padded to 256), not on the cells in use. The key dot (`ggml_vec_dot_f16_f32` with F32 as F16's dot type) widens 64 values at a time, dots them in f32 and sums the chunks in f64. The order of the selected cells in the indexer's output does not reach the attention: the mask is read in cell order.

## 8. Mixture of experts and dense FFN

### 8.1 Model code

Router `[hf:152-190]` (`scoring_func` sigmoid, `topk_method` `noaux_tc`, `n_group` 1, `topk_group` 1, `norm_topk_prob` true, `routed_scaling_factor` 2.5 `[cfg]`):

```
logits = x.float() @ W.float()                 # [288] fp32
scores = sigmoid(logits)
choice = scores + e_score_correction_bias      # selection uses the biased score
# n_group = 1: the group top-2 sum, group mask and masked_fill are identities
idx    = topk(choice, 8, sorted=False)
w      = scores[idx]                           # unbiased sigmoid scores
w      = w / (w.sum() + 1e-20)
w      = w * 2.5
```

Experts `[hf:110-149]`: per selected expert `gate, up = split(gate_up @ x)`, `gate = clamp(gate, max=10)`, `up = clamp(up, -10, 10)`, `h = silu(gate) * up`, `down @ h`, times `w`, summed into the token's output (`index_add_` in fp32 of `zeros_like(hidden)` which is bf16: accumulation dtype is bf16 in eager `[hf:125, 140]`). Shared expert: `Glm5NextTextMLP` with the same clamp, intermediate 2048, added to the routed sum `[hf:207-214]`. Dense layers 0-2: the same clamped SwiGLU with intermediate 12288 `[hf:88-106]`. `swiglu_limit` 10.0 `[cfg]`.

### 8.2 Fork

`build_moe_ffn` with `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID` (the GGUF default when unset `[fork:31-33]`), `exp_probs_b`, `expert_weights_norm` true, `expert_weights_scale` 2.5 `[fork:894-904]`, `[conv:496-499]`: sigmoid probs `[llama-graph.cpp:2463-2466]`, bias added for selection, unbiased weights normalized by `sum_rows` (optional `expert_weights_norm_eps`, zero here) `[llama-graph.cpp:2555-2572]`, scaled. Clamp: `ggml_swiglu_clamp(gate, up, 10)` for routed experts (`swiglu_clamp_exp`) `[llama-graph.cpp:2698-2702]` and for every `build_ffn` with `il >= 0` through `swiglu_clamp_shexp` `[llama-graph.cpp:2245-2249]`, which the converter sets to 10 for all blocks `[conv:500-502]`, so the dense layers 0-2 and the shared experts are clamped too. Matches the model.

CPU rounding (`fwe_core::glm5_ffn`, checked against the fork's aarch64 CPU build): router logits are an `f32` `mul_mat` (`ggml_vec_dot_f32`, NEON order); `sigmoid` is `1 / (1 + expf(-x))`; the eight selected probabilities are summed in `f64` in selection order (`ggml_vec_sum_f32`) and rounded to `f32`, floored at 2^-14 (`ggml_clamp`, no epsilon), divided (one rounding) and multiplied by 2.5 (another). `ggml_swiglu_clamp` is a scalar loop: `g = min(gate, 10)`, `u = clamp(up, -10, 10)`, `g / (1 + expf(-g)) * u`, nothing fused. Each routed output is multiplied by its weight (`ggml_mul`), the eight are added left to right in selection order, then the shared expert is added; all in `f32`, where the model code accumulates the routed sum in bf16. Selection order between equal scores is unspecified in the fork (`std::sort` in `ggml_argsort`); fwe takes the lower expert id first. Because the selection order is also the summation order, the rig's tie detector rejects a gold with two equal scores anywhere among the nine largest of a router column.

## 9. Tokenizer, special tokens, chat template, generation defaults

Tokenizer `[tok]`: byte-level BPE, 154,820 vocabulary entries, 321,649 merges, `ignore_merges` true, no normalizer, `byte_fallback` false. Pre-tokenizer: one `Split` with regex

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

(behavior `Isolated`) followed by `ByteLevel(add_prefix_space=false, use_regex=false)`; decoder `ByteLevel`. The fork maps this to its `glm4` pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_CHATGLM4`, `llama-vocab.cpp:424, 2609-2615`; "tokpre hash-resolves to glm4" `[conv:427-429]`).

Added tokens `[tok]` (special = true unless marked):

| id | token | | id | token |
|---|---|---|---|---|
| 154820 | `<\|endoftext\|>` (eos, pad) | | 154838 | `<\|code_prefix\|>` (not special) |
| 154821 | `[MASK]` | | 154839 | `<\|code_middle\|>` (not special) |
| 154822 | `[gMASK]` | | 154840 | `<\|code_suffix\|>` (not special) |
| 154823 | `[sMASK]` | | 154841 | `<think>` (not special) |
| 154824 | `<sop>` | | 154842 | `</think>` (not special) |
| 154825 | `<eop>` | | 154843 | `<tool_call>` (not special) |
| 154826 | `<\|system\|>` | | 154844 | `</tool_call>` (not special) |
| 154827 | `<\|user\|>` (eos) | | 154845 | `<tool_response>` (not special) |
| 154828 | `<\|assistant\|>` | | 154846 | `</tool_response>` (not special) |
| 154829 | `<\|observation\|>` (eos) | | 154847 | `<arg_key>` (not special) |
| 154830 | `<\|begin_of_image\|>` | | 154848 | `</arg_key>` (not special) |
| 154831 | `<\|end_of_image\|>` | | 154849 | `<arg_value>` (not special) |
| 154832 | `<\|begin_of_video\|>` | | 154850 | `</arg_value>` (not special) |
| 154833 | `<\|end_of_video\|>` | | 154851 | `/nothink` (not special) |
| 154834 | `<\|begin_of_audio\|>` | | 154852 | `<\|begin_of_box\|>` (not special) |
| 154835 | `<\|end_of_audio\|>` | | 154853 | `<\|end_of_box\|>` (not special) |
| 154836 | `<\|begin_of_transcription\|>` | | 154854 | `<\|image\|>` (not special; `image_token_id`) |
| 154837 | `<\|end_of_transcription\|>` | | 154855 | `<\|video\|>` (not special; `video_token_id`) |

`eos_token_id` = [154820, 154827, 154829] `[cfg]`, `[gen]`; `pad_token_id` 154820; no BOS token (`bos_token_id` None `[hfcfg:124]`); `padding_side` left `[tokenizer_config]`.

Chat template `[tpl]` (byte-exact rules the renderer must follow):

1. Output always starts with the literal `[gMASK]<sop>` (two added tokens 154822, 154824).
2. Then `<|system|>Reasoning Effort: {Low|High|Max}`; `reasoning_effort` other than `low`/`high` (or missing) means `Max`. This line is always present.
3. If `tools`: `<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{one JSON object per line, keys except defer_loading/strict, ensure_ascii=False}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>`.
4. Messages: `<|user|>{text}`; `<|system|>{text}`; `<|assistant|>` then `<think>{reasoning}</think>` if the message has reasoning and (`clear_thinking` is false or the message is after the last user turn), else `<think></think>`; then the stripped content; then for each tool call `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>` where `v` is the raw string if it is a string, else JSON. `clear_thinking` defaults to false (the model card says to pass true for chat).
5. Tool results: a run of `tool` messages renders once as `<|observation|>` followed by `<tool_response>{text}</tool_response>` per result, reordered to match the preceding assistant's `tool_calls` by id when every id is present and unique, else in message order. `tool_reference` outputs render as `<tool_response><tools>\n{json}\n</tools></tool_response>`.
6. Images and videos in content lists render as `<|begin_of_image|><|image|><|end_of_image|>` and `<|begin_of_video|><|video|><|end_of_video|>`; the processor then repeats `<|image|>` to the image's token count (`grid_thw.prod() // 4`) `[processing:72-75]`. Audio: `<|begin_of_audio|><|end_of_audio|>`.
7. `add_generation_prompt` appends `<|assistant|><think>`.

Stop condition for serving: any of the three eos ids; `<|user|>` and `<|observation|>` are eos because the model emits them to hand over the turn. Tool-call grammar for the parser: `<tool_call>NAME(<arg_key>K</arg_key><arg_value>V</arg_value>)*</tool_call>`, reasoning in `<think>...</think>` first.

Generation defaults `[gen]`: `temperature` 1.0, `top_p` 0.95, eos as above. Model card evaluation settings: temperature 1.0 and top_p 0.95 (HLE, BabyVision), 1.0 and 1.0 (Terminal-Bench, NL2Repo), 0.95 and 1.0 (DeepSWE); max generation 163,840 tokens for HLE; context management at 300k, 400k and 1M. `reasoning_effort` default `max` (zai-org/GLM-5 README notes).

## 10. MTP / NextN block

**Paper.** GLM-5 trains three MTP layers with shared parameters so that one draft block at inference predicts more than one step well; accept length 2.76 at 4 speculative steps on their prompt set, against 2.55 for DeepSeek-V3.2 `[glm5 §2.1 "Multi-token Prediction with Parameter Sharing", Table 2]`. That is a GLM-5 number; no acceptance number is published for Flash. The original MTP paper proposes n independent heads on a shared trunk and reports up to 3x faster inference with 4-token prediction `[mtp abstract]`; GLM uses the DeepSeek-V3 sequential block instead.

**Model code.** None. transformers ignores layer 45 `[hf:1420]`; the docs say "The implementation in transformers does not include an MTP layer" (`glm5_next.md`). `index_share_for_mtp_iteration: true` `[cfg]` is read by nothing.

**Checkpoint.** Section 3.7: `eh_proj` [4096, 8192], `enorm`, `hnorm`, `shared_head.norm`, a full DSA block with indexer, a full MoE block, two layer norms, no `hc_*`.

**Fork** (`graph_mtp` `[fork:597-722]`), the only executable reference:

```
e = RMSNorm_enorm(embed(next_token))           # tok_embd shared with the trunk (no nextn.embed_tokens in the checkpoint)
h = RMSNorm_hnorm(h_trunk)                     # h_trunk = trunk output AFTER hc-mean and output_norm (res->t_h_nextn, [fork:931-938])
x = eh_proj( concat(e, h) )                    # [4096] from [8192]: e first, then h  [fork:654]
x = x + DSA_attn(input_layernorm(x))           # plain residual, no hyper-connections  [fork:659-673]; full indexer, own latent and indexer cache
x = x + (MoE(post_attention_layernorm(x)) + shared_expert(.))   [fork:676-703]
logits = lm_head( RMSNorm_shared_head_norm(x) )                 # head weight shared with the trunk (no nextn.shared_head.head)  [fork:705-719]
```

Fork choices with no model-code backing: plain residual add (consistent with the missing `hc_*` tensors), the post-final-norm trunk hidden feeding `hnorm`, and a single NextN block (`n_layer_nextn == 1` asserted `[fork:601]`). The fork converter writes the block with `supports_mtp_export` and `add_nextn_predict_layers(1)` `[conv:411-414, 461-462]`. The fork keeps `nextn.eh_proj` at Q8_0 or better `[quant:576-590]`.

## 11. Vision tower and how images enter

Preprocessing `[proc]`, `image_processing_glm5_next.py:60-125, 127-143`: convert to RGB, `smart_resize` to a height and width that are multiples of 28 (patch 14 x merge 2) so that the token count (`2 * 28 * 28` pixels per token, the 2 being the temporal patch an image is duplicated into) lies in [`min_image_tokens` 16, `max_image_tokens` 8000]; bicubic resample; rescale 1/255; normalize with mean [0.48145466, 0.4578275, 0.40821073], std [0.26862954, 0.26130258, 0.27577711]. Video: same with budget up to 240,000 tokens, `fps` 2, `max_frames` 2048, per-frame text `<|begin_of_image|>{tokens}<|end_of_image|>{t:.1f} seconds` `[processing:201-202]`.

Tower `[hf:1546-1905]`:

1. `patch_embed`: Conv3d(3 -> 1024, kernel = stride = (2, 14, 14)) on `[N, 3, 2, 14, 14]` patches `[hf:1757-1766]`.
2. 2D axial RoPE `[hf:1769-1823]`: `spatial_dim = head_dim/2 = 32`, `inv_freq = 1 / theta^(arange(0, 32, 2)/32)` (16 frequencies), angles for h and w positions concatenated (32) then `cat([f, f])` (64): full head dim rotated, `rotate_half` convention `[hf:1610-1628]`, computed in fp32. `rope_theta` comes from `vision_config.rope_parameters`, which `config.json` does not set; the transformers default applies (`default_rope_type = "axial"` `[hfcfg:243]`). Position ids are laid out block-major over the 2x2 merge blocks (`get_vision_position_ids`, `vision_utils.py:81-126`) so that the four patches of a merge block are consecutive.
3. 24 pre-norm blocks `[hf:1719-1746]`: `x += attn(norm1 x)`; `x += mlp(norm2 x)`. Attention: `qkv` with bias, per-head RMSNorm on q and k (eps 1e-5), RoPE, non-causal attention restricted to each image (`cu_seqlens`), scale `64^-0.5`, `proj` with bias. MLP: clamped SwiGLU 1024 -> 4096 -> 1024 with biases.
4. `post_layernorm` (RMSNorm) `[hf:1893]`.
5. Spatial merge: view `[N/4, 2, 2, 1024]` -> permute to channels-first -> Conv2d(1024 -> 4096, kernel = stride = 2) -> `[N/4, 4096]` `[hf:1895-1899]`.
6. `merger` `[hf:1566-1586]`: `proj` (4096 -> 4096, no bias) -> LayerNorm -> GELU -> clamped SwiGLU 4096 -> 10240 -> 4096 (no bias).
7. The resulting `t*h*w/4` vectors of 4096 replace the embeddings of the `<|image|>` (154854) placeholder tokens by position (`masked_scatter`) `[hf:2057-2064]`; image versus video placeholders are told apart by whether they sit inside a `<|begin_of_video|>...<|end_of_video|>` span `[hf:1991-1998]`. The text model sees them as ordinary embeddings with ordinary (NoPE) positions.

The fork's production servers load a separate `--mmproj`; the fork code read for this spec covers the text model only.

`gelu_erf` and libm: the fork's `ggml_vec_gelu_erf_f32` calls the C library's `erff`, so its bits depend on the libm the reference build links. fwe's `erff_f32` (`crates/core/src/ggml_ops.rs`) is correctly rounded (at most 0.5 ulp) and matches CORE-MATH's `erff`, which glibc ships from 2.41 on, bit for bit. Bit parity of the projector with the fork therefore holds against a build linked to glibc >= 2.41 (or another correctly rounded `erff`). A build linked to an older libm, such as glibc 2.39, differs by a few ulps (up to about 15) on about 2 % of order-1 `gelu_erf` inputs, and the differences carry through the projector MLP. Golds whose post-norm activations stay near zero cannot show this: there `1 + erff(x / sqrt 2)` absorbs the low bits of `erff`.

## 12. What the third-party papers add

- 2609.15030 (hybrid-state cache recovery for GLM-5.3-Flash, vLLM + LMCache): the 45-layer hybrid's reusable state is the MLA latent cache plus per-layer recurrent and conv states plus the indexer tails; restoring a cache for N tokens while the scheduler credits N-1 produced divergent output at generated token 11; the fix was strict-prefix lookup and exact token alignment (§2.2, Fig. 2). For fwe: a prefix snapshot must capture, at one exact token boundary, every KDA `S` and conv window, every DSA latent row, the indexer key/gate rows of the open pool and the pooled keys. A token count alone cannot reconstruct a recurrent state.
- 2611.10219 (AdaOffload, multi-GPU MoE expert offloading): serves GLM-5.3-Flash with experts offloaded to host memory and a GPU expert cache; discusses offloading cold KV and indexer keys separately. Relevant to fwe's expert store and to prefetching from the router; no architecture facts beyond what the config says.
- 2609.09793 (directional ablation on GLM-5.3-Flash): confirms from the weights "320B parameters, 288 routed experts, a four-wide hyper-connection residual, block-FP8"; counts the residual-stream writers as 288 experts x 43 sparse layers (42 trunk + MTP) down-projections, 34 KDA and 11 DSA attention output projections, plus embeddings and the MTP input projection; notes massive activations at layer 22. Useful as an independent check of the layer counts.

## 13. Open points for the engine (not settled by any source)

1. Tie-breaking in the indexer top-512 and the router top-8 is unspecified in both the model (`torch.topk`) and the fork (CUDA top-k). fwe must pick a deterministic rule and verify against fork dumps that ties do not occur on real data, or match the fork's kernel order.
2. The vision `rope_theta` is a transformers default, not in `config.json`; read it from the installed transformers before implementing the tower.
3. MTP semantics rest on the fork alone (section 10).
4. The model's bf16 rounding points (post/comb cast, RMSNorm cast before weight, bf16 expert accumulation) are not what the fork computes; byte parity is defined against the fork, numerical parity against the model is tolerance-based.
