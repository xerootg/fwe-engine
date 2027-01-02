# GLM-5.3-Flash reference rig

Makes the golds that fwe's GLM-5.3-Flash implementation is checked against, from the llama.cpp
fork's CPU build at the commit and flags pinned in `docs/spec/glm-5.3-flash/README.md`.

| File | What it does |
|---|---|
| `build_fork.sh FORK_DIR` | CPU-only build of the fork with the pinned flags into `FORK_DIR/build-cpu`. |
| `run_fork.sh FORK_DIR OUT [THREADS]` | Generates the tiny GGUF (`cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny`), builds `opdump`, and makes `OUT/golden.json`. Fails unless the golds are identical at 1 and THREADS threads and with the eval callback observing the graph, and unless the tie detector finds no tie. |
| `opdump.cpp` | Greedy decode of every prompt in `prompts.txt` with a logit digest per step, each prompt in its own context or all as parallel sequences of one (`--seqs`); the tie detector; raw f32 dumps of named graph tensors and of the unnamed inputs of the fused KDA ops (`--dump NAMES --out DIR`). Usage in its header. |
| `quantdump.cpp` | For every quantized tensor: digests of the dequantized rows, of the `vec_dot` results against a fixed activation and of that activation's quantized bytes, one long `vec_dot` over the whole tensor, and the quantization of an activation built to hit rounding ties. Line format in its header. `run_fork.sh` writes its output as `ggml_dots.txt`. |
| `dump_ops.sh FORK_DIR OUT NAMES [SEQS [TOKENS]]` | Named graph tensors of the tiny GGUF for the component tests: the first three tokens of the first prompt as one batch, then two decode steps, one thread (opdump `--observe --dump`). With `SEQS` > 1, that many sequences of three tokens share every batch (opdump `--seqs`). With `TOKENS` (one sequence only), the batch is the first `TOKENS` tokens of the first prompt that long. |
| `clampdump.cpp` | The fork's `ggml_swiglu_clamp` on a built row with values on, inside and past both limits, and layer 0's dense FFN on built inputs scaled until most gate and up values are clamped (the tiny GGUF's own activations never reach the limit). Built values and file names in its header. |
| `mmprojdump.cpp` | The fork's `mtmd` embeddings of synthetic images through the tiny `glm5v` projector: one line per image with the row count and the digest, plus the raw rows. Usage and image pattern in its header. |
| `fattndump.cpp` | The fork's CPU flash attention at the real latent width (512) on built inputs: one query at a time with 64 heads, the tiled path, queries that see no cell, the split-KV path of one query over 512 and 700 cells at several thread counts, and several queries over 700 cells (not split). Built values and file names in its header. |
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
(`ffn_moe_probs_biased`: are any two of the 9 largest equal? The order of the chosen 8 is the order
their outputs are summed in, so a tie inside them matters too) and every indexer column with more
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

`ffn/layers/` (fork 028082ef8, aarch64 CPU build): the dense layers 0 to 2 and the MoE layers 3 to 7
(every routed expert type pair of the fixture), 64 prompt tokens in one batch:

```sh
names=$(for l in 0 1 2; do printf 'ffn_norm-%s,ffn_out-%s,' $l $l; done
        for l in 3 4 5 6 7; do for n in ffn_norm ffn_moe_logits ffn_moe_topk \
            ffn_moe_weights_sum_clamped ffn_moe_weights_scaled ffn_moe_out ffn_shexp ffn_out; do
          printf '%s-%s,' $n $l; done; done)
tools/glm5-ref/dump_ops.sh /path/to/llama-fork /tmp/ffn "${names%,}" 1 64
cp /tmp/ffn/*.bin /tmp/ffn/manifest.tsv crates/glm5-fixture/data/ffn/layers/
```

`ffn/clamp/` (same build), with the tiny GGUF that `dump_ops.sh` wrote:

```sh
g++ -O2 -std=c++17 -I /path/to/llama-fork/ggml/include tools/glm5-ref/clampdump.cpp -o /tmp/clampdump \
  -L /path/to/llama-fork/build-cpu/bin -Wl,-rpath,/path/to/llama-fork/build-cpu/bin -lggml -lggml-base -lggml-cpu
mkdir -p /tmp/clamp && /tmp/clampdump /tmp/ffn/tiny.gguf /tmp/clamp
cp /tmp/clamp/*.bin /tmp/clamp/manifest.tsv crates/glm5-fixture/data/ffn/clamp/
```

`mla/tokens-N/` for N in 1, 3, 4, 5, 37, 64 and 131 (same build): layer 3, the first latent
attention layer, with the first N tokens of a gold prompt as one batch; only the last step's cache
is kept (it holds every row):

```sh
names=attn_norm-3,q_resid-3,kv_cmpr-3,mla_q-3,q_absorbed-3,mla_cache-3,mla_mask-3,mla_fattn-3,fattn_mla-3,kqv_out-3,attn_out-3
for n in 1 3 4 5 37 64 131; do
  tools/glm5-ref/dump_ops.sh /path/to/llama-fork /tmp/mla$n "$names" 1 $n
  d=crates/glm5-fixture/data/mla/tokens-$n; mkdir -p $d
  grep -v -E '^p0-s[01]-mla_cache' /tmp/mla$n/manifest.tsv > $d/manifest.tsv
  for f in $(cut -f1 $d/manifest.tsv); do cp /tmp/mla$n/$f $d/; done
done
```

`mla/wide/` (same build), only the outputs; the test rebuilds the inputs:

```sh
g++ -O2 -std=c++17 -I /path/to/llama-fork/ggml/include tools/glm5-ref/fattndump.cpp -o /tmp/fattndump \
  -L /path/to/llama-fork/build-cpu/bin -Wl,-rpath,/path/to/llama-fork/build-cpu/bin -lggml -lggml-base -lggml-cpu
mkdir -p /tmp/fattn && /tmp/fattndump /tmp/fattn
grep _out /tmp/fattn/manifest.tsv > crates/glm5-fixture/data/mla/wide/manifest.tsv
cp /tmp/fattn/p0-s0-*_out.bin crates/glm5-fixture/data/mla/wide/
```

`indexer/tokens-N/` for N in 1, 3, 4, 5, 31, 32, 33, 34, 128, 129, 130 and 131 (same build): layer
3's k-pool indexer, with the first N tokens of a gold prompt as one batch; the `kpool_*` names are
the fused ops' inputs (`opdump.cpp` header):

```sh
names=attn_norm-3,q_resid-3,indexer_q-3,indexer_k-3,indexer_gate-3,indexer_pool_k_new-3,indexer_pool_k-3,indexer_weights-3,indexer_score-3,kpool_pool_mask-3,kpool_top_k-3,kpool_pool_idxs-3,kpool_tail-3,indexer_sel-3
for n in 1 3 4 5 31 32 33 34 128 129 130 131; do
  tools/glm5-ref/dump_ops.sh /path/to/llama-fork /tmp/idx$n "$names" 1 $n
  d=crates/glm5-fixture/data/indexer/tokens-$n; mkdir -p $d
  cp /tmp/idx$n/manifest.tsv /tmp/idx$n/*.bin $d/
done
```

`tokenizer/` (same build): `llama-tokenize` reference IDs on `corpus.txt` for both the tiny GGUF and
the compact `glm4` tokenizer fixture GGUF (`--tokenizer`, carrying all 36 added tokens and the
`ignore_merges` cases):

```sh
cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny -- /tmp/tiny.gguf
cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny -- --tokenizer /tmp/glm4_tok.gguf
/path/to/llama-fork/build-cpu/bin/llama-tokenize -m /tmp/tiny.gguf \
  -f crates/glm5-fixture/data/tokenizer/corpus.txt --no-escape --ids \
  > crates/glm5-fixture/data/tokenizer/tiny_ids.txt
/path/to/llama-fork/build-cpu/bin/llama-tokenize -m /tmp/tiny.gguf \
  -f crates/glm5-fixture/data/tokenizer/corpus.txt --no-parse-special --no-escape --ids \
  > crates/glm5-fixture/data/tokenizer/tiny_no_special_ids.txt
/path/to/llama-fork/build-cpu/bin/llama-tokenize -m /tmp/glm4_tok.gguf \
  -f crates/glm5-fixture/data/tokenizer/corpus.txt --no-escape --ids \
  > crates/glm5-fixture/data/tokenizer/fixture_ids.txt
/path/to/llama-fork/build-cpu/bin/llama-tokenize -m /tmp/glm4_tok.gguf \
  -f crates/glm5-fixture/data/tokenizer/corpus.txt --no-parse-special --no-escape --ids \
  > crates/glm5-fixture/data/tokenizer/fixture_no_special_ids.txt
```

## Projector golds

`crates/glm5-fixture/src/mmproj.rs` pins the fork's embeddings of three synthetic images
(`IMAGE_GOLDS`) through the tiny projector (fork 028082ef8, `aarch64-linux-gnu` CPU build linked
to glibc 2.44's CORE-MATH `erff`, flags as in `golden.json`; the digests are the same at 1 and 4
threads, and the tiny projector's `1 / sqrt(256)` post-norm scale keeps `gelu_erf` inputs near
zero where glibc 2.39 and 2.41+ agree). The fork build must include the `mtmd` library:

```sh
cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny -- /tmp/mm/tiny.gguf
cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny -- --mmproj /tmp/mm/mmproj.gguf
g++ -O2 -std=c++17 -I /path/to/llama-fork/include -I /path/to/llama-fork/ggml/include \
  -I /path/to/llama-fork/tools/mtmd tools/glm5-ref/mmprojdump.cpp -o /tmp/mmprojdump \
  -L /path/to/llama-fork/build-cpu/bin -Wl,-rpath,/path/to/llama-fork/build-cpu/bin \
  -lmtmd -lllama -lggml -lggml-base -lggml-cpu
/tmp/mmprojdump /tmp/mm/tiny.gguf /tmp/mm/mmproj.gguf 4 /tmp/mm 28x28 60x40 56x84
```
