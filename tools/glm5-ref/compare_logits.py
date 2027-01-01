#!/usr/bin/env python3
"""Compares the fork's opdump documents with fwe's log of one of its prompts, or gathers them.

usage: tools/glm5-ref/compare_logits.py FORK_JSON FWE_LOG
       tools/glm5-ref/compare_logits.py --aggregate FORK_JSON

FORK_JSON is what opdump.cpp prints (tools/glm5-ref/opdump.cpp): one JSON document per prompt, on
a line of its own, with the prompt ids, the greedy `generated` ids, one `logits_fnv` digest per
step, their `chain` and the prompt's `ties`. It is also the committed golden file, which holds
every prompt in one document.

FWE_LOG is the stderr of `fwe generate <model> --prompt-ids <ids> --logits-fnv --print-ids`:
`Prompt token IDs: [...]`, one `gen[s] = id` per generated token, one
`LOGITS_FNV s digest chain <running>` per step and the `LOGITS_FNV_SUMMARY` line. Step 0 is the
prompt's last logits row; step s is the row after decoding generated[s - 1].

The log is compared with the opdump prompt whose ids equal its `Prompt token IDs:` line; a log
without that line needs a FORK_JSON of exactly one prompt.

Prints, for that prompt: whether the generated ids are equal (else the first differing one), the
number of steps compared, both chains, the first differing step with both digests and the ids
decoded up to it, and the tie counts of both sides. The last line is the verdict:
`result=PASS|FAIL|ERROR steps=N fork_chain=HEX fwe_chain=HEX`.

--aggregate prints FORK_JSON as one document, the golden file's form without its "fork" block:
every prompt, and the ties summed over them.

Exit status: 0 when equal, 1 when different, 2 on a parse error.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass

USAGE = "usage: tools/glm5-ref/compare_logits.py FORK_JSON FWE_LOG | --aggregate FORK_JSON"

HEX = re.compile(r"[0-9a-f]{16}")
STEP_LINE = re.compile(r"LOGITS_FNV (\d+) ([0-9a-f]{16}) chain ([0-9a-f]{16})")
SUMMARY_LINE = re.compile(
    r"LOGITS_FNV_SUMMARY steps=(\d+) chain=([0-9a-f]{16})"
    r" argmax_ties=(\d+) router_ties=(\d+) indexer_cut_ties=(\d+)"
)
PROMPT_LINE = re.compile(r"Prompt token IDs: \[([0-9, ]*)\]")
GENERATED_LINE = re.compile(r"gen\[(\d+)\] = (\d+)")

NO_CHAIN = "-"


class ParseError(Exception):
    """An input that is not what its name says it is."""


@dataclass(frozen=True)
class ForkPrompt:
    generated: list[int]
    digests: list[str]
    chain: str


@dataclass(frozen=True)
class Ties:
    found: list
    # How many columns the tie detector examined; None when opdump ran without --observe.
    router_columns: int | None
    indexer_columns: int | None

    def described(self) -> str:
        text = f"fork {len(self.found)} ties found"
        if self.router_columns is None or self.indexer_columns is None:
            return text + " (router and indexer columns not examined: opdump without --observe)"
        return text + f" ({self.router_columns} router and {self.indexer_columns} indexer columns examined)"


@dataclass(frozen=True)
class ForkDocument:
    gguf_fnv: str
    # One entry per prompt: its ids, its results and its ties.
    prompts: list[tuple[list[int], ForkPrompt, Ties]]
    # The golden file's ties, which cover every prompt at once; None for opdump's documents.
    whole: Ties | None = None


def token_ids(values: object, what: str) -> list[int]:
    if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values):
        raise ParseError(f"{what} is not a list of token ids")
    return values


def listed(text: str, what: str) -> list[int]:
    try:
        return token_ids([int(x) for x in text.split(",")], what)
    except ValueError as e:
        raise ParseError(f"{what}: {e}") from e


def digest(value: object, what: str) -> str:
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ParseError(f"{what} is not a 16-hex-digit digest")
    return value


def digests(values: object, what: str) -> list[str]:
    if not isinstance(values, list):
        raise ParseError(f"{what} is not a list of digests")
    return [digest(v, what) for v in values]


def count(value: object, what: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ParseError(f"{what} is not a count")
    return value


def ties_of(entry: dict, what: str) -> Ties:
    ties = entry.get("ties")
    if not isinstance(ties, dict) or not isinstance(ties.get("found"), list):
        raise ParseError(f"{what}: no ties.found")
    return Ties(
        ties["found"],
        count(ties.get("router_columns_checked"), f"{what}: ties.router_columns_checked"),
        count(ties.get("indexer_columns_checked"), f"{what}: ties.indexer_columns_checked"),
    )


def prompt_of(entry: object, what: str) -> tuple[list[int], ForkPrompt]:
    if not isinstance(entry, dict):
        raise ParseError(f"{what} is not an object")
    return (
        token_ids(entry.get("prompt"), f"{what} prompt ids"),
        ForkPrompt(
            token_ids(entry.get("generated"), f"{what} generated ids"),
            digests(entry.get("logits_fnv"), f"{what} logits_fnv"),
            digest(entry.get("chain"), f"{what} chain"),
        ),
    )


def read_lines(path: str, lines: list[str]) -> ForkDocument:
    prompts = []
    gguf_fnv = None
    for number, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
        except ValueError as e:
            raise ParseError(f"{path}: line {number}: {e}") from e
        if not isinstance(entry, dict):
            raise ParseError(f"{path}: line {number} is not an object")
        where = f"{path}: line {number}"
        ids, fork = prompt_of(entry, where)
        prompts.append((ids, fork, ties_of(entry, where)))
        gguf_fnv = digest(entry.get("gguf_fnv1a64"), f"{where}: gguf_fnv1a64")
    if gguf_fnv is None:
        raise ParseError(f"{path}: no line")
    return ForkDocument(gguf_fnv, prompts)


def read_golden(path: str, whole: dict) -> ForkDocument:
    entries = whole.get("prompts")
    if not isinstance(entries, list) or not entries:
        raise ParseError(f"{path}: no prompts array")
    ties = ties_of(whole, path)
    prompts = []
    for i, entry in enumerate(entries):
        ids, fork = prompt_of(entry, f"{path}: prompt {i}")
        prompts.append((ids, fork, ties))
    return ForkDocument(digest(whole.get("gguf_fnv1a64"), f"{path}: gguf_fnv1a64"), prompts, ties)


def read_fork(path: str) -> ForkDocument:
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except (OSError, ValueError) as e:
        raise ParseError(f"{path}: {e}") from e
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
    if isinstance(whole, dict) and "prompts" in whole:
        return read_golden(path, whole)
    return read_lines(path, [line for line in text.splitlines() if line.strip()])


@dataclass(frozen=True)
class FweRun:
    # None when fwe ran without --print-ids.
    prompt: list[int] | None
    generated: list[int]
    digests: list[str]
    chains: list[str]
    chain: str
    argmax_ties: int
    router_ties: int
    indexer_ties: int


def read_fwe(path: str) -> FweRun:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise ParseError(f"{path}: {e}") from e
    prompts = []
    generated = []
    steps = []
    summaries = []
    for line in lines:
        if m := PROMPT_LINE.fullmatch(line):
            prompts.append(listed(m[1], f"{path}: Prompt token IDs"))
        elif m := GENERATED_LINE.fullmatch(line):
            generated.append((int(m[1]), int(m[2])))
        elif m := STEP_LINE.fullmatch(line):
            steps.append((int(m[1]), m[2], m[3]))
        elif m := SUMMARY_LINE.fullmatch(line):
            summaries.append((int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5])))
    if len(summaries) != 1:
        raise ParseError(f"{path}: {len(summaries)} LOGITS_FNV_SUMMARY lines, expected 1")
    if len(prompts) > 1:
        raise ParseError(f"{path}: {len(prompts)} Prompt token IDs lines")
    if [s for s, _, _ in steps] != list(range(len(steps))):
        raise ParseError(f"{path}: LOGITS_FNV steps are not 0, 1, 2, ...")
    if [s for s, _ in generated] != list(range(len(generated))):
        raise ParseError(f"{path}: gen indices are not 0, 1, 2, ...")
    n_steps, chain, argmax_ties, router_ties, indexer_ties = summaries[0]
    if n_steps != len(steps):
        raise ParseError(
            f"{path}: LOGITS_FNV_SUMMARY counts {n_steps} steps, the log has {len(steps)}"
        )
    if steps and steps[-1][2] != chain:
        raise ParseError(f"{path}: LOGITS_FNV_SUMMARY chain is not the last step's chain")
    return FweRun(
        prompts[0] if prompts else None,
        token_ids([tok for _, tok in generated], f"{path}: gen ids"),
        [d for _, d, _ in steps],
        [c for _, _, c in steps],
        chain,
        argmax_ties,
        router_ties,
        indexer_ties,
    )


def first_difference(a: list, b: list) -> int | None:
    """Where `a` and `b` first disagree, or where only one continues; None when they are equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(doc: ForkDocument, index: int, run: FweRun) -> tuple[list[str], str]:
    ids, fork, ties = doc.prompts[index]
    out = [
        f"prompt {index}: gguf_fnv1a64 {doc.gguf_fnv}, {len(ids)} prompt ids,"
        f" fork generated {len(fork.generated)} ids, fwe {len(run.generated)}"
    ]
    equal = True

    at = first_difference(fork.generated, run.generated)
    if at is None:
        out.append(f"ids: equal ({len(fork.generated)} generated)")
    else:
        equal = False
        both = (
            f"fork {fork.generated[at]}, fwe {run.generated[at]}"
            if at < len(fork.generated) and at < len(run.generated)
            else "one side generated no more ids"
        )
        out.append(f"ids: differ at generated[{at}]: {both}")

    steps = min(len(fork.digests), len(run.digests))
    counted = f" (fork {len(fork.digests)}, fwe {len(run.digests)})"
    out.append(f"steps compared: {steps}{counted if len(fork.digests) != len(run.digests) else ''}")
    out.append(f"chain: fork {fork.chain}, fwe {run.chain}")
    if len(fork.digests) != len(run.digests) or fork.chain != run.chain:
        equal = False

    at = first_difference(fork.digests, run.digests)
    if at is None:
        out.append(f"digests: equal at all {steps} compared steps")
    else:
        equal = False
        out.append(f"first differing step {at}: fork {fork.digests[at]}, fwe {run.digests[at]}")
        # Step s is the row after decoding generated[s - 1]: these ids brought both sides there.
        fork_ids, fwe_ids = fork.generated[:at], run.generated[:at]
        if fork_ids == fwe_ids:
            out.append(f"ids decoded up to it, the same on both sides: {fork_ids}")
        else:
            out.append(f"ids decoded up to it, fork: {fork_ids}")
            out.append(f"ids decoded up to it, fwe: {fwe_ids}")

    out.append(
        f"ties: {ties.described()};"
        f" fwe argmax {run.argmax_ties}, router {run.router_ties}, indexer {run.indexer_ties}"
    )
    if ties.found or run.argmax_ties or run.router_ties or run.indexer_ties:
        out.append(
            "ties present: the fork's order between equal scores is unspecified,"
            " so equality here does not pin it down"
        )
    out += [f"  fork tie: {tie}" for tie in ties.found]

    result = "PASS" if equal else "FAIL"
    return out, f"result={result} steps={steps} fork_chain={fork.chain} fwe_chain={run.chain}"


def aggregate(doc: ForkDocument) -> dict:
    """The golden file's form: every prompt, the ties summed over them."""
    every = doc.prompts if doc.whole is None else [((), ForkPrompt([], [], NO_CHAIN), doc.whole)]
    ties = {
        "found": [tie for _, _, t in every for tie in t.found if tie.startswith("argmax ")]
        + [tie for _, _, t in every for tie in t.found if not tie.startswith("argmax ")]
    }
    if all(t.router_columns is not None for _, _, t in every):
        ties["router_columns_checked"] = sum(t.router_columns for _, _, t in every)
        ties["indexer_columns_checked"] = sum(t.indexer_columns for _, _, t in every)
    return {
        "gguf_fnv1a64": doc.gguf_fnv,
        "prompts": [
            {"prompt": ids, "generated": fork.generated, "logits_fnv": fork.digests, "chain": fork.chain}
            for ids, fork, _ in doc.prompts
        ],
        "ties": ties,
    }


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "--aggregate":
        try:
            doc = read_fork(argv[2])
        except ParseError as e:
            print(f"parse error: {e}", file=sys.stderr)
            return 2
        print(json.dumps(aggregate(doc)))
        return 0
    if len(argv) != 3:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        doc = read_fork(argv[1])
        run = read_fwe(argv[2])
        if run.prompt is not None:
            index = next((i for i, (ids, _, _) in enumerate(doc.prompts) if ids == run.prompt), None)
            if index is None:
                raise ParseError(f"{argv[1]}: no prompt has the ids {argv[2]} was run with")
        elif len(doc.prompts) == 1:
            index = 0
        else:
            raise ParseError(
                f"{argv[2]} has no Prompt token IDs line (run fwe with --print-ids)"
                f" and {argv[1]} has {len(doc.prompts)} prompts"
            )
    except ParseError as e:
        print(f"parse error: {e}", file=sys.stderr)
        print(f"result=ERROR steps=0 fork_chain={NO_CHAIN} fwe_chain={NO_CHAIN}")
        return 2
    lines, verdict = compare(doc, index, run)
    print("\n".join(lines))
    print(verdict)
    return 0 if verdict.startswith("result=PASS ") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
