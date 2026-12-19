#!/usr/bin/env python3
"""Small reproducible benchmark suite for `fwe generate`.

Four workloads (prompts in bench/prompts/, rebuilt by make_prompts.py):
  chat    ~300-token ChatML prompt, greedy, 256 generated tokens
  prefill 1,768-token prompt (first 6,400 bytes of long), greedy, 64 generated tokens
  medium  ~3.4k-token ChatML prompt (fixed source corpus), greedy, 128 generated tokens
  long    ~30k-token ChatML prompt (fixed source corpus), greedy, 128 generated tokens

Each run is one `fwe generate --print-ids --profile` process pinned like production
(`taskset -c 0-15`, `--threads 16`; the FPGA worker moves itself to --fpga-cpu). The
runner records prefill/decode tok/s, decode ms/step, MTP and n-gram acceptance, peak RSS
(wait4 ru_maxrss), peak GPU memory (nvidia-smi polled once a second) and a sha256 of the
generated ids. Nothing here knows about hosts or services: stop whatever else uses the
GPU/FPGA before running.

Environment (paths are never hard-coded):
  FWE_BIN          fwe binary (default: fwe on PATH)
  FWE_MODEL_Q38    Qwen3.8-27B model (.fwe bundle dir or .gguf)
  FWE_MODEL_Q4_UD  Qwen4-35B-A3B UD-Q4_K_XL first shard
  FWE_MODEL_Q4_HW  Qwen4-35B-A3B FWE-IQ4XS-HW first shard
  FWE_FPGA_DEV     xdma device prefix for FPGA configs (default /dev/xdma0)

Usage:
  fwe_bench.py run --config q38-gpu --workload chat --reps 3 --out DIR [--tag TAG]
  fwe_bench.py summarize DIR [--date YYYY-MM-DD --engine SHA]   # markdown + CSV rows
  fwe_bench.py list
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

WORKLOADS = {
    "chat": {"prompt": "chat.txt", "max_tokens": 256},
    "prefill": {"prompt": "prefill.txt", "max_tokens": 64},
    "medium": {"prompt": "medium.txt", "max_tokens": 128},
    "long": {"prompt": "long.txt", "max_tokens": 128},
}

THREADS = 16
CPU_LIST = "0-15"

# Production fwe-serve flags (GPU path) shared by every config.
COMMON = [
    "--threads", str(THREADS),
    "--max-seq-len", "32768",
    "--kv", "q8_0",
    "--use-mtp",
    "--spec-ngram", "6",
    "--spec-draft-max", "1",
]


def fpga_flags(share: str) -> list[str]:
    dev = os.environ.get("FWE_FPGA_DEV", "/dev/xdma0")
    return ["--fpga-dev", dev, "--fpga-cpu", "16", "--fpga-max-k", "4", "--fpga-share", share]


# name -> (model env var, display model, flags builder)
CONFIGS = {
    "q38-gpu": ("FWE_MODEL_Q38", "Qwen3.8-27B cpuffn-IQ4_XS",
                lambda: COMMON + ["--gpu-vram-mib", "5250"]),
    "q38-gpu-fpga": ("FWE_MODEL_Q38", "Qwen3.8-27B cpuffn-IQ4_XS",
                     lambda: COMMON + ["--gpu-vram-mib", "5250"] + fpga_flags("0.10")),
    # Share sweep: q38-gpu-fpgaNN runs share 0.NN of each dense FFN matrix's rows.
    **{
        f"q38-gpu-fpga{nn}": ("FWE_MODEL_Q38", "Qwen3.8-27B cpuffn-IQ4_XS",
                              lambda nn=nn: COMMON + ["--gpu-vram-mib", "5250"] + fpga_flags(f"0.{nn}"))
        for nn in ("08", "10", "12", "14")
    },
    # Card idle during prefill (decode split only), for the prefill A/B at the same share.
    "q38-gpu-fpga12-noprefill": ("FWE_MODEL_Q38", "Qwen3.8-27B cpuffn-IQ4_XS",
                                 lambda: COMMON + ["--gpu-vram-mib", "5250"] + fpga_flags("0.12")
                                 + ["--no-fpga-prefill"]),
    "q4-ud": ("FWE_MODEL_Q4_UD", "Qwen4-35B-A3B UD-Q4_K_XL",
              lambda: COMMON + ["--gpu-vram-mib", "5000"]),
    "q4-ud-hostqsa": ("FWE_MODEL_Q4_UD", "Qwen4-35B-A3B UD-Q4_K_XL",
                      lambda: COMMON + ["--gpu-vram-mib", "5000", "--no-cuda-qsa"]),
    "q4-hw": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW",
              lambda: COMMON + ["--gpu-vram-mib", "5000"]),
    "q4-hw-hostqsa": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW",
                      lambda: COMMON + ["--gpu-vram-mib", "5000", "--no-cuda-qsa"]),
    # Share = each routed expert's gate/up rows on the FPGA.
    "q4-hw-fpga": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW",
                   lambda: COMMON + ["--gpu-vram-mib", "5000"] + fpga_flags("0.06")),
    # Share sweep: q4-hw-fpgaNN runs share 0.NN.
    **{
        f"q4-hw-fpga{nn}": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW",
                            lambda nn=nn: COMMON + ["--gpu-vram-mib", "5000"] + fpga_flags(f"0.{nn}"))
        for nn in ("04", "05", "08", "10", "15", "20")
    },
    # CPU-only (no GPU placement), with and without the FPGA expert share.
    "q4-hw-cpu": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW", lambda: COMMON),
    "q4-hw-cpu-fpga": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW",
                       lambda: COMMON + fpga_flags("0.06")),
    "q4-hw-cpu-fpga04": ("FWE_MODEL_Q4_HW", "Qwen4-35B-A3B FWE-IQ4XS-HW",
                         lambda: COMMON + fpga_flags("0.04")),
}

RE_LOADED = re.compile(r"prompt_tokens=(\d+)")
RE_PREFILL = re.compile(
    r"Prefill: (\d+) tokens in ([\d.]+)s \(([\d.]+) tok/s\) \| Decode: (\d+) steps "
    r"\((\d+) generated\) in ([\d.]+)s \(([\d.]+) tok/s\)"
)
RE_MTP = re.compile(r"MTP: (\d+)/(\d+)")
RE_NGRAM = re.compile(r"N-gram: (\d+)/(\d+)")
# Verify passes by accepted draft length: "Accepted/pass: mean 1.82 over 140 passes, hist [0:12 1:30 2:98]".
RE_ACCEPTED = re.compile(r"Accepted/pass: mean ([\d.]+) over (\d+) passes, hist \[([^\]]*)\]")
RE_STEP = re.compile(r"total=([\d.]+) ms/step")
# `--print-ids` prints each token's text and then `gen[i] = id` on the same line, so the
# match cannot be anchored at the line start.
RE_GEN = re.compile(r"gen\[(\d+)\] = (\d+)$", re.M)
RE_FPGA = re.compile(r"FPGA: (\d+) jobs.*?([\d.]+) GB/s")
RE_FPGA_FAULTS = re.compile(r"FPGA: .*tiled calls (\d+), faults (\d+)")
# Qwen3.8 profiles: per-stage ms/step (decode) or ms/token (prefill) and call counts.
RE_Q38_FPGA = re.compile(r"fpga_split=([\d.]+) \(wait=([\d.]+), (\d+)")
RE_Q38_CPU = re.compile(r"cpu_iq4xs=([\d.]+) \((\d+)\)")
RE_Q38_PREFILL = re.compile(r"Prefill profile \(ms/token over (\d+) tokens, total ([\d.]+) s = ([\d.]+) ms/token\)")
# The Qwen3.8 prefill profile line precedes the decode profile ("Profile (ms/step ...");
# fields with the same names are parsed from their own section.
DECODE_PROFILE_MARK = "Profile (ms/step"
RE_Q38_GDN = re.compile(r"cuda_fused_gdn=[\d.]+ \((\d+) calls\)")
# Qwen4 profile header: "N trunk calls / M tok".
RE_Q4_TRUNK = re.compile(r"(\d+) trunk calls / (\d+) tok")
# Qwen4 routed experts: mean unique experts per grouped call, FPGA split ms/step.
RE_Q4_UNIQUE = re.compile(r"U=([\d.]+) unique experts/call")
# Qwen4 routed-expert time per step; the last match is the decode profile line.
RE_Q4_MOE = re.compile(r"moe_routed=([\d.]+)")
RE_Q4_FPGA = re.compile(r"fpga_moe=([\d.]+) \(wait=([\d.]+), batches=(\d+)")
Q38_GDN_LAYERS = 48


class GpuPeak(threading.Thread):
    """Polls total GPU memory used once a second; peak_mib is the maximum seen."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak_mib: int | None = None
        self.stop = threading.Event()
        self.smi = shutil.which("nvidia-smi")

    def sample(self) -> int | None:
        if not self.smi:
            return None
        try:
            out = subprocess.run(
                [self.smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.split()
            return int(out[0]) if out else None
        except (subprocess.SubprocessError, ValueError, OSError):
            return None

    def run(self) -> None:
        while not self.stop.wait(1.0):
            v = self.sample()
            if v is not None and (self.peak_mib is None or v > self.peak_mib):
                self.peak_mib = v


def ids_sha(log: str) -> tuple[str, int, bool]:
    """sha256 over the generated ids in order, one decimal id per line, each ending in \\n.

    Also returns the id count and whether the indices are exactly 0..n-1.
    """
    gen = sorted((int(i), tok) for i, tok in RE_GEN.findall(log))
    text = "".join(f"{tok}\n" for _, tok in gen)
    contiguous = [i for i, _ in gen] == list(range(len(gen)))
    return hashlib.sha256(text.encode()).hexdigest(), len(gen), contiguous


def parse_log(log: str) -> dict:
    r: dict = {}
    if m := RE_LOADED.search(log):
        r["prompt_tokens"] = int(m.group(1))
    if m := RE_PREFILL.search(log):
        r.update(
            prefill_tokens=int(m.group(1)), prefill_s=float(m.group(2)),
            prefill_tps=float(m.group(3)), decode_steps=int(m.group(4)),
            generated=int(m.group(5)), decode_s=float(m.group(6)),
            decode_tps=float(m.group(7)),
        )
    if m := RE_MTP.search(log):
        r["mtp"] = f"{m.group(1)}/{m.group(2)}"
    if m := RE_NGRAM.search(log):
        r["ngram"] = f"{m.group(1)}/{m.group(2)}"
    if m := RE_ACCEPTED.search(log):
        r["mean_accepted"], r["verify_passes"] = float(m.group(1)), int(m.group(2))
        r["accept_hist"] = {int(a): int(n) for a, n in (x.split(":") for x in m.group(3).split())}
    if m := RE_STEP.search(log):
        r["ms_per_step"] = float(m.group(1))
    if m := RE_FPGA.search(log):
        r["fpga_jobs"], r["fpga_gbps"] = int(m.group(1)), float(m.group(2))
    if m := RE_FPGA_FAULTS.search(log):
        r["fpga_tiled_calls"], r["fpga_faults"] = int(m.group(1)), int(m.group(2))
    # Qwen3.8: the prefill profile (ms/token) and the decode profile (ms/step) share field
    # names, so each is searched in its own part of the log.
    pre_part, mark, dec_part = log.partition(DECODE_PROFILE_MARK)
    if m := RE_Q38_PREFILL.search(pre_part):
        r["prefill_ms_per_token"] = float(m.group(3))
        pre_line = pre_part[m.start():].split("\n", 1)[0]
        if m2 := RE_Q38_FPGA.search(pre_line):
            r["prefill_fpga_split_ms"], r["prefill_fpga_wait_ms"] = float(m2.group(1)), float(m2.group(2))
        if m2 := RE_Q38_CPU.search(pre_line):
            r["prefill_cpu_iq4xs_ms"] = float(m2.group(1))
    decode_part = mark + dec_part if mark else log
    if m := RE_Q38_FPGA.search(decode_part):
        r["fpga_split_ms"], r["fpga_wait_ms"] = float(m.group(1)), float(m.group(2))
    if m := RE_Q38_CPU.search(decode_part):
        r["cpu_iq4xs_ms"] = float(m.group(1))
    if m := RE_Q4_FPGA.search(log):
        r["fpga_split_ms"], r["fpga_wait_ms"] = float(m.group(1)), float(m.group(2))
    if m := RE_Q4_UNIQUE.search(log):
        r["moe_unique"] = float(m.group(1))
    if moe := RE_Q4_MOE.findall(log):
        r["moe_routed_ms"] = float(moe[-1])
    # Mean columns (K) per trunk verify pass during decode. Every trunk pass processes the
    # current token plus its drafts, so K = (passes + drafted) / passes. Qwen3.8 has no
    # pass counter, but each pass runs every GDN layer once, so passes = gdn calls / 48.
    # Qwen4 prints passes and columns directly. The profiler has no per-K histogram.
    if m := RE_Q4_TRUNK.search(log):
        passes, cols = int(m.group(1)), int(m.group(2))
        if passes:
            r["trunk_passes"], r["mean_k"] = passes, round(cols / passes, 3)
    elif (m := RE_Q38_GDN.search(log)) and int(m.group(1)) % Q38_GDN_LAYERS == 0:
        passes = int(m.group(1)) // Q38_GDN_LAYERS
        drafted = sum(int(x.split("/")[1]) for x in (r.get("mtp"), r.get("ngram")) if x)
        if passes:
            r["trunk_passes"], r["mean_k"] = passes, round((passes + drafted) / passes, 3)
    r["ids_sha256"], r["ids_count"], contiguous = ids_sha(log)
    if not contiguous:
        r["ids_error"] = "gen[] indices are not 0..n-1"
    elif "generated" in r and r["ids_count"] != r["generated"]:
        r["ids_error"] = f"{r['ids_count']} ids parsed, {r['generated']} generated"
    return r


def check_record(r: dict) -> None:
    """Sets r["error"] when the run failed or its ids cannot be trusted; clears a stale one."""
    errs = []
    if r.get("rc") != 0 or "decode_tps" not in r:
        errs.append(r.get("run_error") or f"rc={r.get('rc')}, no decode stats")
    if r.get("ids_error"):
        errs.append(r["ids_error"])
    if r.get("fpga_faults"):
        errs.append(f"{r['fpga_faults']} FPGA fault(s): the host recomputed the card's rows")
    if errs:
        r["error"] = "; ".join(errs)
    else:
        r.pop("error", None)


def is_ok(r: dict) -> bool:
    return "error" not in r


def with_draft(flags: list[str], draft: int | None) -> list[str]:
    """Replaces the production --spec-draft-max value when a sweep asks for another depth."""
    if draft is None:
        return flags
    out = list(flags)
    out[out.index("--spec-draft-max") + 1] = str(draft)
    return out


def run_one(cfg: str, workload: str, rep: int, out: Path, tag: str, draft: int | None = None) -> dict:
    env_var, model_name, base_flags = CONFIGS[cfg]
    flags = lambda: with_draft(base_flags(), draft)  # noqa: E731
    model = os.environ.get(env_var)
    if not model:
        raise SystemExit(f"{env_var} is not set")
    w = WORKLOADS[workload]
    prompt = (HERE / "prompts" / w["prompt"]).read_text(encoding="utf-8")
    fwe = os.environ.get("FWE_BIN") or shutil.which("fwe") or "fwe"
    argv = [
        "taskset", "-c", CPU_LIST, fwe, "generate", model,
        "--prompt", prompt, "--max-tokens", str(w["max_tokens"]),
        *flags(), "--print-ids", "--profile",
    ]
    name = f"{cfg}-{workload}" + (f"-d{draft}" if draft is not None else "") + f"-{rep}"
    log_path = out / f"{name}.log"
    shown = [a if a != prompt else f"@prompts/{w['prompt']}" for a in argv]
    (out / f"{name}.cmd").write_text(" ".join(shown) + "\n")

    gpu = GpuPeak()
    gpu_idle = gpu.sample()
    gpu.start()
    t0 = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
    wall = time.time() - t0
    gpu.stop.set()
    gpu.join()

    log = log_path.read_text(encoding="utf-8", errors="replace")
    rec = {
        "config": cfg, "model": model_name, "workload": workload, "rep": rep, "tag": tag,
        "draft_max": int(flags()[flags().index("--spec-draft-max") + 1]),
        "sweep": draft is not None,
        "rc": proc.returncode, "wall_s": round(wall, 1),
        "peak_rss_gib": round(ru.ru_maxrss / (1024 * 1024), 2),  # ru_maxrss is KiB
        "gpu_idle_mib": gpu_idle, "gpu_peak_mib": gpu.peak_mib,
        "flags": " ".join(flags()),
    }
    rec.update(parse_log(log))
    if proc.returncode != 0 or "decode_tps" not in rec:
        tail = [ln for ln in log.strip().splitlines() if not RE_GEN.search(ln)][-3:]
        rec["run_error"] = " | ".join(tail)[-400:]
    check_record(rec)
    with open(out / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def cmd_run(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    drafts = [int(d) for d in a.drafts.replace(",", " ").split()] if a.drafts else [None]
    failed = 0
    for rep in range(a.first_rep, a.first_rep + a.reps):
        for draft in drafts:
            rec = run_one(a.config, a.workload, rep, out, a.tag, draft)
            brief = {k: rec.get(k) for k in (
                "config", "workload", "draft_max", "rep", "rc", "prompt_tokens", "prefill_tps",
                "prefill_cpu_iq4xs_ms", "prefill_fpga_split_ms", "decode_tps", "ms_per_step",
                "mtp", "ngram", "mean_accepted", "mean_k", "fpga_wait_ms", "fpga_faults",
                "peak_rss_gib", "gpu_peak_mib", "error")}
            brief["ids"] = rec["ids_sha256"][:12]
            print(json.dumps(brief), flush=True)
            failed += "error" in rec
    if failed:
        print(f"{failed} run(s) failed; see \"error\" above", file=sys.stderr)
    return 1 if failed else 0


def spread(vals: list[float]) -> str:
    if len(vals) < 2:
        return "n=1"
    med = statistics.median(vals)
    return f"±{(max(vals) - min(vals)) / 2 / med * 100:.1f}%" if med else "-"


def cmd_summarize(a: argparse.Namespace) -> int:
    recs = [json.loads(ln) for ln in open(Path(a.dir) / "results.jsonl", encoding="utf-8")]
    for r in recs:  # re-parse the logs so parser fixes apply to old runs
        d = f"-d{r['draft_max']}" if r.get("sweep") else ""
        log = Path(a.dir) / f"{r['config']}-{r['workload']}{d}-{r['rep']}.log"
        if log.exists():
            r.pop("ids_error", None)
            if "error" in r and "run_error" not in r:  # records written before run_error
                r["run_error"] = r["error"]
            r.update(parse_log(log.read_text(encoding="utf-8", errors="replace")))
        check_record(r)
        r.setdefault("draft_max", 1)
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in recs:
        if (a.tag is None or r.get("tag") == a.tag) and not r.get("sweep"):
            groups.setdefault((r["config"], r["workload"]), []).append(r)
    md = ["| date | engine | model | config | workload | prompt tok | prefill tok/s | "
          "decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["date,engine,model,config,workload,reps,prompt_tokens,prefill_tps_median,"
           "prefill_spread,decode_tps_median,decode_spread,ms_per_step,mtp,ngram,"
           "peak_rss_gib,peak_gpu_mib,ids_sha256,notes"]
    for (cfg, wl), rs in groups.items():
        ok = [r for r in rs if is_ok(r)]
        notes = []
        if len(ok) < len(rs):
            bad = next(r for r in rs if not is_ok(r))
            notes.append(f"{len(rs) - len(ok)} failed: {bad['error'][:120]}")
        if not ok:
            md.append(f"| {a.date} | {a.engine} | {rs[0]['model']} | {cfg} | {wl} | | | | | | | | | | "
                      f"{'; '.join(notes)} |")
            csv.append(f"{a.date},{a.engine},{rs[0]['model']},{cfg},{wl},0,,,,,,,,,,,,"
                       f"\"{'; '.join(notes)}\"")
            continue
        pre = [r["prefill_tps"] for r in ok]
        dec = [r["decode_tps"] for r in ok]
        steps_v = [r["ms_per_step"] for r in ok if "ms_per_step" in r]
        steps = f"{statistics.median(steps_v):.1f}" if steps_v else "-"
        if 0 < len(steps_v) < len(ok):
            notes.append(f"ms/step from {len(steps_v)} of {len(ok)} reps")
        shas = {r["ids_sha256"] for r in ok}
        sha = ok[0]["ids_sha256"][:12] if len(shas) == 1 else "MISMATCH:" + ",".join(
            s[:8] for s in sorted(shas))
        last = ok[len(ok) // 2]
        rss = max(r["peak_rss_gib"] for r in ok)
        gpu_v = [r["gpu_peak_mib"] for r in ok if r.get("gpu_peak_mib") is not None]
        gpu = max(gpu_v) if gpu_v else "-"
        if 0 < len(gpu_v) < len(ok):
            notes.append(f"peak GPU from {len(gpu_v)} of {len(ok)} reps")
        if any("fpga_gbps" in r for r in ok):
            notes.append(f"FPGA {statistics.median(r.get('fpga_gbps', 0) for r in ok):.2f} GB/s")
        if any("prefill_cpu_iq4xs_ms" in r for r in ok):
            notes.append(f"prefill cpu_iq4xs {med(ok, 'prefill_cpu_iq4xs_ms')} ms/tok, "
                         f"fpga_split {med(ok, 'prefill_fpga_split_ms')} (wait {med(ok, 'prefill_fpga_wait_ms')})")
        if any("mean_accepted" in r for r in ok):
            notes.append(f"accepted/pass {med(ok, 'mean_accepted')}")
        md.append(
            f"| {a.date} | {a.engine} | {ok[0]['model']} | {cfg} | {wl} | {ok[0].get('prompt_tokens')} | "
            f"{statistics.median(pre):.2f} {spread(pre)} | {statistics.median(dec):.2f} {spread(dec)} | "
            f"{steps} | {last.get('mtp', '-')} | {last.get('ngram', '-')} | {rss:.2f} | {gpu} | "
            f"`{sha}` | n={len(ok)}{'; ' + '; '.join(notes) if notes else ''} |")
        csv.append(
            f"{a.date},{a.engine},{ok[0]['model']},{cfg},{wl},{len(ok)},{ok[0].get('prompt_tokens')},"
            f"{statistics.median(pre):.2f},{spread(pre)},{statistics.median(dec):.2f},{spread(dec)},"
            f"{steps if steps_v else ''},{last.get('mtp', '')},{last.get('ngram', '')},{rss:.2f},"
            f"{gpu if gpu_v else ''},"
            f"{ok[0]['ids_sha256'] if len(shas) == 1 else 'MISMATCH'},\"{'; '.join(notes)}\"")
    print("\n".join(md))
    print()
    print("\n".join(csv))
    sweep_table(recs, a)
    failed = [r for r in recs if not is_ok(r) and (a.tag is None or r.get("tag") == a.tag)]
    for r in failed:
        print(f"failed: {r['config']} {r['workload']} d{r['draft_max']} rep {r['rep']}: "
              f"{r['error'][:200]}", file=sys.stderr)
    return 0


def med(rs: list[dict], key: str) -> str:
    vals = [r[key] for r in rs if key in r]
    return f"{statistics.median(vals):.2f}" if vals else "-"


def acc(rs: list[dict], key: str) -> str:
    """Summed accepted/drafted over the reps, with the rate."""
    pairs = [tuple(map(int, r[key].split("/"))) for r in rs if r.get(key)]
    a_, d_ = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    return f"{a_}/{d_} ({a_ / d_ * 100:.0f}%)" if d_ else "0/0"


def sweep_table(recs: list[dict], a: argparse.Namespace) -> None:
    """Draft-depth sweep: one row per (config, workload, depth); ids must match across depths."""
    groups: dict[tuple[str, str, int], list[dict]] = {}
    for r in recs:
        if r.get("sweep") and (a.tag is None or r.get("tag") == a.tag):
            groups.setdefault((r["config"], r["workload"], r["draft_max"]), []).append(r)
    if not groups:
        return
    by_cfg: dict[tuple[str, str], set[str]] = {}
    for (cfg, wl, _), rs in groups.items():
        by_cfg.setdefault((cfg, wl), set()).update(r["ids_sha256"] for r in rs if is_ok(r))
    print()
    print("| date | engine | config | workload | draft max | decode tok/s | MTP acc | n-gram acc | "
          "mean K/verify | accepted/pass | ms/step | fpga_split ms | FPGA wait ms | cpu_iq4xs ms | ids sha256 | notes |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (cfg, wl, d), rs in sorted(groups.items()):
        ok = [r for r in rs if is_ok(r)]
        notes = [f"n={len(ok)}"]
        if len(ok) < len(rs):
            bad = next(r for r in rs if not is_ok(r))
            notes.append(f"{len(rs) - len(ok)} failed: {bad['error'][:100]}")
        shas = {r["ids_sha256"] for r in ok}
        if len(by_cfg[(cfg, wl)]) > 1:
            notes.append("IDS DIFFER ACROSS DEPTHS (bug)")
        sha = (next(iter(shas))[:12] if len(shas) == 1 else
               "MISMATCH:" + ",".join(s[:8] for s in sorted(shas)) if shas else "-")
        dec = [r["decode_tps"] for r in ok]
        dec_s = f"{statistics.median(dec):.2f} {spread(dec)}" if dec else "-"
        print(f"| {a.date} | {a.engine} | {cfg} | {wl} | {d} | {dec_s} | {acc(ok, 'mtp')} | "
              f"{acc(ok, 'ngram')} | {med(ok, 'mean_k')} | {med(ok, 'mean_accepted')} | {med(ok, 'ms_per_step')} | "
              f"{med(ok, 'fpga_split_ms')} | {med(ok, 'fpga_wait_ms')} | {med(ok, 'cpu_iq4xs_ms')} | "
              f"`{sha}` | {'; '.join(notes)} |")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True, choices=sorted(CONFIGS))
    r.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--first-rep", type=int, default=1)
    r.add_argument("--out", required=True)
    r.add_argument("--tag", default="")
    r.add_argument("--drafts", default=os.environ.get("DRAFTS", ""),
                   help='draft-depth sweep, e.g. "1 2 3" (env DRAFTS); overrides --spec-draft-max')
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    s.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    s.add_argument("--engine", default="?")
    s.add_argument("--tag", default=None)
    sub.add_parser("list")
    a = p.parse_args()
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "summarize":
        return cmd_summarize(a)
    for name, (env, model, flags) in CONFIGS.items():
        print(f"{name:15} {env:16} {model:28} {' '.join(flags())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
