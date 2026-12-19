#!/usr/bin/env python3
"""Rebuild the fixed benchmark prompts in bench/prompts/.

The prompts are checked in, so a benchmark never depends on this script. It exists so the
long prompt can be audited and rebuilt bit-for-bit: the corpus is a fixed list of source
files read with `git show <CORPUS_COMMIT>:<path>`, so later edits to those files do not
change it.

Both prompts are rendered with the Qwen ChatML template that `fwe serve` produces for a
request with `enable_thinking: false` (empty think block), because `fwe generate` takes
raw text and parses the special tokens itself.

The prefill prompt is the first PREFILL_PROMPT_BYTES bytes of the long prompt: an unfinished
user turn of Rust source (no closing tag, no assistant turn), 1,768 Qwen3.8 tokens. It is
kept byte-identical to the file the 2026-12-18 find-the-win runs used so those numbers stay
comparable.

Usage: python3 bench/make_prompts.py [--check]
  --check  rebuild in memory and exit 1 if the checked-in files differ.
"""

import subprocess
import sys
from pathlib import Path

CORPUS_COMMIT = "999856503524a32b838f8afd3e7e00cea838d859"
CORPUS_FILES = [
    "crates/core/src/gdn.rs",
    "crates/core/src/attention.rs",
    "crates/core/src/quant.rs",
    "crates/core/src/ops.rs",
    "crates/core/src/cptc.rs",
    "crates/core/src/config.rs",
    "crates/runtime/src/cache.rs",
]
# `fwe generate --prompt` takes the prompt as one argv string; Linux caps a single
# argument at 128 KiB (MAX_ARG_STRLEN), so the corpus stays well under that. The sizes
# give 3,424 (`medium`) and 30,497 (`long`) prompt tokens with the Qwen4 tokenizer, both
# staying under --max-seq-len 32768 with 128 generated tokens.
MEDIUM_CORPUS_BYTES = 12_300
LONG_CORPUS_BYTES = 95_000
PREFILL_PROMPT_BYTES = 6_400

SYSTEM = "You are a careful senior Rust engineer. Answer precisely and concisely."

CHAT_USER = """I am reviewing a small Rust helper in our inference server and I am not sure it is correct. It is supposed to split a stream of UTF-8 bytes coming from the tokenizer into complete characters, keeping any incomplete trailing sequence for the next call.

```rust
fn flush_utf8(pending: &mut Vec<u8>, out: &mut String) {
    match std::str::from_utf8(pending) {
        Ok(s) => {
            out.push_str(s);
            pending.clear();
        }
        Err(e) => {
            let valid = e.valid_up_to();
            out.push_str(std::str::from_utf8(&pending[..valid]).unwrap());
            pending.drain(..valid);
        }
    }
}
```

Questions:
1. What happens if the tokenizer emits a byte sequence that is invalid UTF-8, not just incomplete? Can `pending` grow without bound?
2. Is the `unwrap()` safe here? Our lint config denies `unwrap_used`, so how would you write it instead?
3. Please give a corrected version that handles both cases, replaces invalid bytes with U+FFFD, and keeps at most 3 pending bytes. Keep the answer short."""

LONG_QUESTION = (
    "Above are several source files from a Rust inference engine. Explain in a few short "
    "paragraphs how the Gated DeltaNet state update and the full-attention KV cache work "
    "together during decoding, naming the main functions involved."
)


def chatml(user: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def git_show(repo: Path, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"{CORPUS_COMMIT}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def source_corpus(repo: Path, max_bytes: int) -> str:
    parts = []
    used = 0
    for path in CORPUS_FILES:
        header = f"// ===== file: {path} =====\n"
        for line in [header] + git_show(repo, path).splitlines(keepends=True):
            n = len(line.encode("utf-8"))
            if used + n > max_bytes:
                return "".join(parts)
            parts.append(line)
            used += n
        parts.append("\n")
        used += 1
    return "".join(parts)


def build(repo: Path) -> dict[str, str]:
    long_prompt = chatml(source_corpus(repo, LONG_CORPUS_BYTES) + "\n" + LONG_QUESTION)
    prefill = long_prompt.encode("utf-8")[:PREFILL_PROMPT_BYTES].decode("utf-8")
    return {
        "chat.txt": chatml(CHAT_USER),
        "prefill.txt": prefill,
        "medium.txt": chatml(source_corpus(repo, MEDIUM_CORPUS_BYTES) + "\n" + LONG_QUESTION),
        "long.txt": long_prompt,
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent
    out_dir = here / "prompts"
    built = build(repo)
    if "--check" in sys.argv[1:]:
        bad = [n for n, t in built.items() if (out_dir / n).read_text(encoding="utf-8") != t]
        for n in bad:
            print(f"differs: prompts/{n}", file=sys.stderr)
        return 1 if bad else 0
    out_dir.mkdir(exist_ok=True)
    for name, text in built.items():
        (out_dir / name).write_text(text, encoding="utf-8")
        print(f"prompts/{name}: {len(text.encode('utf-8'))} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
