# GLM-5.3-Flash reference rig

Makes the golds that fwe's GLM-5.3-Flash implementation is checked against, from the llama.cpp
fork's CPU build at the commit and flags pinned in `docs/spec/glm-5.3-flash/README.md`.

| File | What it does |
|---|---|
| `build_fork.sh FORK_DIR` | CPU-only build of the fork with the pinned flags into `FORK_DIR/build-cpu`. |
| `run_fork.sh FORK_DIR OUT [THREADS]` | Generates the tiny GGUF (`cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny`), builds `opdump`, and makes `OUT/golden.json`. Fails unless the golds are identical at 1 and THREADS threads and with the eval callback observing the graph, and unless the tie detector finds no tie. |
| `opdump.cpp` | Greedy decode of every prompt in `prompts.txt` with a logit digest per step, each prompt in its own context or all as parallel sequences of one (`--seqs`); the tie detector; raw f32 dumps of named graph tensors and of the unnamed inputs of the fused KDA ops (`--dump NAMES --out DIR`). Usage in its header. |
| `quantdump.cpp` | For every quantized tensor: digests of the dequantized rows, of the `vec_dot` results against a fixed activation and of that activation's quantized bytes, one long `vec_dot` over the whole tensor, and the quantization of an activation built to hit rounding ties. Line format in its header. `run_fork.sh` writes its output as `ggml_dots.txt`. |
| `dump_ops.sh FORK_DIR OUT NAMES [SEQS]` | Named graph tensors of the tiny GGUF for the component tests: the first three tokens of the first prompt as one batch, then two decode steps, one thread (opdump `--observe --dump`). With `SEQS` > 1, that many sequences of three tokens share every batch (opdump `--seqs`). |
| `prompts.txt` | The three prompts of the golds, as token ids (5, 37 and 131 tokens). |
| `inventory.py OUT SHARD...` | Metadata, per-role tensor types and the embedded chat template of a GGUF, from its headers only. Needs the fork's `gguf-py`. |

The tiny GGUF and its description live in `crates/glm5-fixture`; its golds are
`crates/glm5-fixture/data/golden.json`, and a test there pins the generator's bytes to the golds.

To regenerate the golds:

```sh
tools/glm5-ref/build_fork.sh /path/to/llama-fork
tools/glm5-ref/run_fork.sh /path/to/llama-fork /tmp/glm5-golds 16
cp /tmp/glm5-golds/golden.json crates/glm5-fixture/data/golden.json
cp /tmp/glm5-golds/ggml_dots.txt crates/glm5-fixture/data/ggml_dots.txt   # from an aarch64 build only
```

## Tie detector

The order between equal scores is unspecified in the fork's CPU top-k and different in its CUDA
top-k; fwe orders by descending score, then ascending index. A gold is only a valid reference where
no top-k decision falls between equal scores, so `opdump --observe` checks every router column
(`ffn_moe_probs_biased`: is the 8th largest equal to the 9th?) and every indexer column with more
visible pools than the pool budget (`indexer_score`: is the budget-th largest equal to the next?).
`golden.json` records the counts checked and every tie found; the tiny GGUF's golds have none.

## Component dumps

`crates/glm5-fixture/data/<component>/` holds `dump_ops.sh` output (the `.bin` files and
`manifest.tsv`) for one component test each. A name the graph evaluates twice in one step gets a
`.1` suffix the second time (each layer's `hc_*` tensors: before the mixer, then before the FFN).

`mhc/` (fork 028082ef8, aarch64 CPU build, flags as in `golden.json`):

```sh
tools/glm5-ref/dump_ops.sh /path/to/llama-fork /tmp/mhc \
  hc_init,hc_mixes-0,hc_pre-0,hc_post-0,hc_comb-0,hc_attn_pre-0,attn_norm-0,kda_out-0,hc_attn_post-0,hc_ffn_pre-0,ffn_norm-0,ffn_out-0,l_out-0,l_out-2,hc_mixes-3,hc_pre-3,hc_post-3,hc_comb-3,hc_attn_pre-3,attn_norm-3,attn_out-3,hc_attn_post-3,hc_ffn_pre-3,ffn_norm-3,ffn_out-3,l_out-3,l_out-44,hc_head,result_norm
cp /tmp/mhc/*.bin /tmp/mhc/manifest.tsv crates/glm5-fixture/data/mhc/
```

`kda/one-sequence/` and `kda/four-sequences/` (fork 028082ef8, aarch64 CPU build), the second with
`SEQS` 4 and the same names:

```sh
tools/glm5-ref/dump_ops.sh /path/to/llama-fork /tmp/kda1 \
  attn_norm-0,kda_q_conv_x-0,kda_k_conv_x-0,kda_v_conv_x-0,kda_q_conv-0,kda_k_conv-0,kda_v_conv-0,kda_g1-0,kda_beta-0,kda_q_l2-0,kda_k_l2-0,kda_scan_out-0,new_state-0,kda_g2-0,kda_normed-0,kda_gated-0,kda_out-0
cp /tmp/kda1/*.bin /tmp/kda1/manifest.tsv crates/glm5-fixture/data/kda/one-sequence/
```
