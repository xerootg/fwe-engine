# GLM-5.3-Flash reference rig

Makes the golds that fwe's GLM-5.3-Flash implementation is checked against, from the llama.cpp
fork's CPU build at the commit and flags pinned in `docs/spec/glm-5.3-flash/README.md`.

| File | What it does |
|---|---|
| `build_fork.sh FORK_DIR` | CPU-only build of the fork with the pinned flags into `FORK_DIR/build-cpu`. |
| `run_fork.sh FORK_DIR OUT [THREADS]` | Generates the tiny GGUF (`cargo run -p fwe-glm5-fixture --bin fwe-glm5-tiny`), builds `opdump`, gathers its documents into `OUT/golden.json`. Fails unless the golds are identical at 1 and THREADS threads and with the eval callback observing the graph, and unless the tie detector finds no tie. |
| `opdump.cpp` | Greedy decode of every prompt in `prompts.txt` with a logit digest per step, each prompt in its own context or all as parallel sequences of one (`--seqs`); the tie detector; raw f32 dumps of named graph tensors and of the unnamed inputs of the fused KDA ops (`--dump NAMES --out DIR`). Prints one JSON document per prompt, on a line, the moment that prompt is done, so a stopped run keeps the prompts it finished. Usage in its header. |
| `quantdump.cpp` | For every quantized tensor: digests of the dequantized rows, of the `vec_dot` results against a fixed activation and of that activation's quantized bytes, one long `vec_dot` over the whole tensor, and the quantization of an activation built to hit rounding ties. Line format in its header. `run_fork.sh` writes its output as `ggml_dots.txt`. |
| `dump_ops.sh FORK_DIR OUT NAMES [SEQS [TOKENS]]` | Named graph tensors of the tiny GGUF for the component tests: the first three tokens of the first prompt as one batch, then two decode steps, one thread (opdump `--observe --dump`). With `SEQS` > 1, that many sequences of three tokens share every batch (opdump `--seqs`). With `TOKENS` (one sequence only), the batch is the first `TOKENS` tokens of the first prompt that long. |
| `clampdump.cpp` | The fork's `ggml_swiglu_clamp` on a built row with values on, inside and past both limits, and layer 0's dense FFN on built inputs scaled until most gate and up values are clamped (the tiny GGUF's own activations never reach the limit). Built values and file names in its header. |
| `fattndump.cpp` | The fork's CPU flash attention at the real latent width (512) on built inputs: one query at a time with 64 heads, the tiled path, queries that see no cell, the split-KV path of one query over 512 and 700 cells at several thread counts, and several queries over 700 cells (not split). Built values and file names in its header. |
| `prompts.txt` | The three prompts of the golds, as token ids (5, 37 and 131 tokens). |
| `real_weights_256.txt`, `real_weights_2k.txt` | The prompts of the real-weight check, as token ids (192 and 2,048): section "Real weights". |
| `real_weights.sh` | Runs `opdump` and `fwe generate` on one GGUF and the prompts of token-id files, 64 greedy tokens each at one thread count, and compares them: section "Real weights". `--side fork` and `--side fwe` make each its own job. |
| `compare_logits.py` | Compares opdump's documents with the log of one `fwe generate --logits-fnv --print-ids` run: generated ids, one logit digest per step, the digest chain, the tie counts of both sides; `--aggregate` gathers the documents into one. Exit status 0 when equal, 1 when different, 2 on a parse error. |
| `fork_commit.sh` | The fork commit the golds and the dumps come from; the scripts that check a fork checkout source it. |
| `guarded_job.sh` | Runs one command in a tmux session, logs the machine's memory and a server's decode speed beside it, and stops the command when either runs short: how a real-weight command runs beside a serving instance. Its header lists the limits and their blind spots. |
| `guarded_job_checks.sh` | Exercises `guarded_job.sh` on any Linux machine: every limit and every path, one PASS or FAIL line per check. About seven minutes; nothing of a box in it. |
| `drop_file_pages.py FILE...` | Drops the file pages of each file (`posix_fadvise(DONTNEED)`): what a run mapped does not stay in the page cache. |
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
opdump prints each prompt's counts and ties with that prompt's document; `golden.json` records them summed over its prompts. The tiny GGUF's golds have none.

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

## Real weights

The tests in `crates/glm5-fixture/tests` check the components and the whole engine against the
fork on the tiny GGUF, at small widths. The production file adds what the tiny one cannot: 45
layers at full width, 288 routed experts, a prompt long enough for the sparse k-pool selection.
`real_weights.sh` runs both engines on it:

```sh
tools/glm5-ref/real_weights.sh /path/to/llama-fork target/release/fwe \
    /path/to/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf /tmp/real-weights 16 \
    tools/glm5-ref/real_weights_256.txt tools/glm5-ref/real_weights_2k.txt
```

`MODEL` is one GGUF or the first shard of a split one; both sides map it where it lies and copy
nothing (fwe with `--mmap-release-after-use`). `FWE_BIN` is built from the tree the script is in: a
binary older than any file a build of fwe reads there is refused, because its results would say
nothing about that tree. Per fixture, each prompt goes to both engines at
`THREADS` threads for 64 greedy tokens: `opdump MODEL FIXTURE 64 THREADS --observe` over the whole
fixture, each prompt in its own context, and once per prompt
`fwe generate MODEL --prompt-ids <ids> --max-tokens 64 --threads THREADS --max-seq-len <ids + 80>
--ignore-eos --logits-fnv --print-ids --mmap-release-after-use`. `compare_logits.py` compares
every fwe log with the opdump documents. `OUTDIR` receives `opdump`, one directory per run with
every raw output and comparison, and `summary.txt`, one line per prompt per run:

```
fixture=real_weights_256.txt prompt=0 threads=16 golden=unchecked result=PASS steps=65 fork_chain=<hex> fwe_chain=<hex> fork_s=12.34 fwe_s=5.67 dir=<run directory>
```

`result=PASS` means the same 64 generated ids and the same FNV-1a digest of the full logits row
at each of the 65 steps (the prompt's last row and one row per generated token), so every logit
of every step is bit-equal. `FAIL` comes with the first differing id or step, `ERROR` with a log
that could not be parsed. The comparison prints the tie counts of both sides: a tie leaves the
order to the fork's unspecified sort, so a prompt with a tie is no reference. A tie is an accepted
divergence by the owner's decision: fwe keeps the lower expert number, the fork's sort is not
ported, and a first difference is looked for only where no tie is. `fork_s` and `fwe_s`
are the wall-clock seconds of `opdump` over the fixture and of this prompt's `fwe generate`. Run
each fixture at 1 and at 16 threads, twice; the exit status is 0 when every prompt passes.

On the real file the thread counts are a stated limit of the run, never a hidden one: the gate asks
for one thread and for N, and beside work that must not be slowed they are one and four. N is four
in such a run, and its summary lines and its report say so; more threads need a machine that serves
nothing.

On a machine that serves at the same time, start each command of a run through
`guarded_job.sh`, one small command per job. It holds a lock, waits until no job of ours ran
for ten minutes, writes what the server decoded in those minutes into the log, refuses to
start unless each watched NUMA node has the room asked for, logs the memory every ten seconds
and the server's decode every minute (its aggregate and per-request median, the slots a minute
beside them), and stops the command when a limit is reached. After the
command it ends whatever it left running, runs `--after` and writes the memory state again:

```sh
tools/glm5-ref/guarded_job.sh --detach --dir /tmp/real-weights-jobs --lock /tmp/real-weights.lock \
    --quiet-minutes 10 --under "nice -n 10 ionice -c3" --node 1:4 --free 0 80 30 --file-pages 1 0.5 2 \
    --after "python3 tools/glm5-ref/drop_file_pages.py $MODEL" \
    --decode-log "sudo -n tail -c 8000000 /var/log/<server log>" \
    real-256-fork-t1 -- <directory of opdump> "$MODEL" tools/glm5-ref/real_weights_256.txt 64 1 --observe
```

A run on a real model leaves its file pages in the page cache, and they cannot be dropped while
the process that mapped them lives: one command per job, and `--after` gives the pages back.
A job that maps a big model runs under a memory cap (`--memory-high 50G`) and names its node's
stop limit with `--cap-room NODE STOP`, not with `--free`: its start limit follows from the cap,
the stop limit and a margin of 10 GiB, so the job can fill its cap and still leave both.
`--side fork` and `--side fwe` split `real_weights.sh` into those two jobs: the first writes the
fork's document of each fixture, the second runs fwe and compares with the newest one in `OUTDIR`.

This is never a `cargo test`: tests do not read a model file. Its result is a `summary.txt` line
per prompt, quoted in the run log and in the pull request, with the fork commit, the architecture
and the `crates` digest beside it, all from the first line of `summary.txt`: that line names the
`fwe` binary next to a digest of the crate sources of the tree it has to be built from.

Before a real file, prove the harness on the tiny GGUF, whose golds exist (`golden.json` is
opdump's document with the fork, the architecture and the flags added):

```sh
cargo run --release -p fwe-glm5-fixture --bin fwe-glm5-tiny -- /tmp/tiny.gguf
tools/glm5-ref/real_weights.sh --golden crates/glm5-fixture/data/golden.json \
    /path/to/llama-fork target/release/fwe /tmp/tiny.gguf /tmp/real-weights-tiny 16 \
    tools/glm5-ref/prompts.txt
tools/glm5-ref/real_weights.sh --golden crates/glm5-fixture/data/golden.json \
    /path/to/llama-fork target/release/fwe /tmp/tiny.gguf /tmp/real-weights-tiny 1 \
    tools/glm5-ref/prompts.txt
```

With `--golden` opdump's documents, gathered into one, must equal that file without its `fork` block
(`golden=EQUAL`). That holds for the aarch64 fork build the golds come from. On x86_64 the
fork's build gives other logits ("Reference order of the quantized dot products" in
`docs/spec/glm-5.3-flash/README.md`), so the lines there read `golden=DIFFER` and `FAIL` at
step 0, and the fwe side is checked against the golds directly:

```sh
for i in 0 1 2; do
    python3 tools/glm5-ref/compare_logits.py crates/glm5-fixture/data/golden.json \
        /tmp/real-weights-tiny/*/prompts.p$i.fwe.log
done
```

### The real-weight fixtures

| File | Prompt ids | Source, a byte range of a file of this repository | With 64 generated tokens |
|---|---|---|---|
| `real_weights_256.txt` | 192 | `docs/spec/glm-5.3-flash/SPEC.md`, bytes `[26534, 27251)` | the context ends at 256 |
| `real_weights_2k.txt` | 2,048 | `docs/spec/glm-5.3-flash/SPEC.md`, bytes `[0, 5980)`: through `### 3.3 K` on line 70 | the context passes 2,048, so the k-pool selection is sparse |

Each is what the `glm4` pre-tokenizer's tokenizer makes of that range, special tokens parsed
(neither range holds one). The ids come from `fwe tokenize` on a GGUF that holds the production
vocabulary: the first shard of the production file (`fwe tokenize` reads its header only), or
what the fork's `convert_hf_to_gguf.py --vocab-only` writes for the HF repository
(zai-org/GLM-5.3-Flash at 46a050be: its `tokenizer.json` beside the other files kept in
`docs/spec/glm-5.3-flash/`). `VOCAB` below is either.

```sh
tail -c +26535 docs/spec/glm-5.3-flash/SPEC.md | head -c 717 > /tmp/real_weights_256.txt
head -c 5980 docs/spec/glm-5.3-flash/SPEC.md > /tmp/real_weights_2k.txt
for n in 256 2k; do
    fwe tokenize "$VOCAB" --file /tmp/real_weights_$n.txt --ids | tr -d '[]' | tr ',' ' ' \
        > /tmp/real_weights_$n.ids
done
```

The committed fixture is that id line under a first line that names its source; `opdump` skips
the lines that start with `#`. Each range was chosen for its id count: the first cut before a
whitespace that reaches it, except that no such cut gives 2,048 (the counts jump from 2,047 to
2,049), so the 2k range ends after the first character of the next word. For both ranges the
production shard's tokenizer and the vocabulary-only GGUF's give the same ids: sha256 of the id
lines `d084fe01bd2e96a4b46fddff1bc89fc34cd4f0db61176edb4cb29c3ae1b0f9e1` (256) and
`092be5fcda37dcbd977286c844796794e8a03cd87ad9449ad327e111a8f33b20` (2k).

### Ties and the 256 fixture

fwe orders equal router scores by expert id and the fork's CPU top-k by its own sort, and the
selection order is the order the expert outputs are summed in. So a prompt in which two of its
nine largest biased scores are equal is no reference: there the two may differ and both be right.
The fork's tie detector finds twelve ties in five other ranges of 192 ids cut from these two
files, one router column in about four and a half thousand. The 256 fixture is a range in which
it finds none over the prompt and 64 generated tokens: 10752 router columns examined, no indexer
column (the prompt never reaches 512 pools), aarch64 CPU build at one thread, chain
4e6364231dccf918. Every tie found on the real file so far is a rounding tie: bias plus probability
differ by less than half a 32-bit step and round to the same score; none is exact.

The 2k fixture is open. On the real file the fork's detector finds 26 ties in its prompt, 8 across
the expert cut, the first at column 36 of layer 7, and the two sides differ at the last prompt
row. So the fixture shows nothing past its first tied column, and the sparse k-pool selection,
which only the tokens past 2,048 reach, has no controlled evidence yet. A shorter prompt cannot
stand in for it: run alone, the first 37 ids of the fixture hold no tie, so the fork's scores of
a column are not the same in a short prefill as in the long one.
