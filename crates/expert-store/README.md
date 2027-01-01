# fwe-expert-store

The expert store on disk, served into a bank of host slots.

GLM-5.3-Flash keeps most of its bytes in routed experts. A store file (K3XS v1,
`fwe_formats::expert_store`) holds one record per expert; a bank keeps the records a routing is
likely to need again in host memory. This crate is **the one place where the operating-system
side of that lives**: the page size for the expert store and the CLI, page-aligned and optionally
locked memory, direct I/O (`O_DIRECT`) and the read workers. Every `unsafe` block and every raw
system call for the expert store is here and nowhere else; the format's plain reader and writer
(`ExpertStore`, `write_store_file`) stay edge persistence in `fwe-formats`, which this crate
builds on.

It decides nothing and keeps no state of its own:

- which slot holds which record, and whether that record landed, is `fwe_core::expert_bank`'s:
  `ExpertBank::select` is the one operation that decides, `ExpertBank::land` makes a planned
  record resident, `ExpertBank::void` frees the slot of a read that failed;
- the store file's layout and validation are `fwe_formats::expert_store`'s.

A read error is an error, never a stale slot: a short read, an I/O error or a record past the
end of the file comes back as `Error::Read`, and the expert stays not resident with its slot
free.

## Parts

| Module | What it holds |
|---|---|
| `aligned` | `page_size()`, the owner of the page size for the expert store and the CLI (never a constant: a 64 KiB page kernel is a supported target), and `AlignedBytes`, page-aligned anonymous memory |
| `region` | `RegionLayout` (where each group's slots sit) and `BankRegion` (one page-aligned allocation; `MemoryLock::Locked` is validated by the allocation, not by the caller). Memory and nothing else |
| `file` | `StoreFile`, opened read-only and read in whole records through the page cache (`IoMode::Buffered`) or with direct I/O (`IoMode::Direct`); `RecordSource`, the seam every read comes through |
| `pool` | `ReadPool`, a fixed pool of read workers: no unbounded queue, no allocation and no lock on the way, every job reported exactly once |
| `bank` | `StoreBank`: `lookup` turns a routing into resident slots and misses with their file offsets; `fill` reads the misses into their slots and lands each record in the core bank as its read completes. The valve's page work lives here too: `valve_release` gives the released slots' whole pages back to the kernel, `valve_rearm` takes them back |
| `valve` | the memory valve over an injectable host-memory probe and a `ValveTarget` (the store bank): it keeps the host's `MemAvailable` above a reserve by releasing the bank's least recently used resident slots and re-arms them after the host has been calm; a sampler thread wakes early on a PSI memory trigger and falls back to the timer |
| `rng` | `SplitMix64` and `SyntheticRoutings`, for driving a bank when no routing trace is at hand |

The crate needs Linux.

## Direct I/O

`StoreFile::open(path, IoMode::Direct)` opens the file with `O_DIRECT` and proves, before it
returns, that the system reads one record of every record size this way. The kernel's refusals
(`EINVAL`, `EOPNOTSUPP`, `ENOTTY`, `EPERM`) are `Error::DirectIoRefused`; the caller decides
whether to open again through the page cache. Any other error, a failing disk's included, stays
the error it is. A
direct read's destination must start on a page boundary (`Error::UnalignedDestination`), which
is why every slot of a bank region does: a group whose slot stride is not a multiple of the page
size is refused when the region is planned.

## `fwe generate --expert-store`

```
fwe generate <model.gguf> [--expert-store <store.k3xs> (--expert-bank-mib N | --expert-bank-records N) [--expert-bank-lru]] ...
```

Runs GLM-5.3-Flash with its routed experts read from the store through a bank. The run is the
model's own, token for token, whatever the bank's size: a layer's experts are made resident for
a run of columns (one lookup, one fill for their union), then each is applied from its slot.

Before any tensor loads, the store is proved against the GGUF: its layout is the GGUF's plan,
and one record of every MoE layer is the GGUF's bytes. The record is `layer * 2654435761 mod
experts per layer`, the same on every run. A difference is refused naming the layer and the
expert, and the pages the proof read are released from the page cache. One record of a layer is
a sample: a change in another record is not seen at load. `fwe verify-store` proves every record.

The size of the bank is always said, by bytes (`--expert-bank-mib N`) or by records
(`--expert-bank-records N`, at least N in every group, whatever they weigh): `--expert-store`
without either is refused, naming both and the usage. With `--expert-snapshot <bank.k3sn>` (or
its alias `--expert-store-snapshot <bank.k3sn>`) the bank restores warm from that snapshot at
startup — which experts were resident, their recency and their use counts, the records
themselves re-read from the store — and writes it back atomically when the run ends.
`--expert-snapshot-every SECS` adds a periodic save while serving (`0` saves only on exit; the
default is 300). A snapshot's `store_bytes` header carries the store's logical byte length from
its validated index (`StoreLayout::total_bytes()`), which equals `st_size` on regular files and
remains distinct across stores packed onto raw block partitions (where `st_size` is `0`). A
snapshot whose store or layout no longer matches is refused with a warning
and the cache starts cold; so does a first run with no snapshot yet. Both flags are refused
without `--expert-store` and on architectures whose store loader does not keep snapshots. The bank is one region of memory: on
the real model a bank that holds every record weighs about the model's routed experts. A bank
that gives a group fewer records than a token selects is refused. The bank uses the fork's policy,
decaying LFU with a half-life of 262144 planned ids (the fork's second chance only counts under
LFU and never picks a victim). `fwe generate` applies each plan before it plans again, so its
plans protect nothing and none is refused once it fits the group's slots. `--expert-bank-lru` asks
for LRU with no second chance instead (`--expert-lfu-half-life` and `--expert-second-chance`
tune both, from flags or `FWE_EXPERT_STORE_*`/`LLAMA_EXPERT_STORE_*` variables). The run ends
with one line on what it did through the bank: runs made resident, records
read, records evicted.

## Memory valve

```
fwe generate <model.gguf> --expert-store <store.k3xs> --expert-bank-records N --expert-reserve-mib R ...
```

The valve keeps the host's `MemAvailable` above a reserve so the bank's locked anonymous
memory never starves the rest of the machine. It is off unless a reserve above zero is asked
for (`--expert-reserve-mib`, alias `--expert-store-reserve-mib`) or
`FWE_EXPERT_STORE_VALVE=1` turns it on with the fork's default reserve of 4096 MiB; an
explicit `--expert-reserve-mib 0` or `FWE_EXPERT_STORE_VALVE=0` keeps it off. Under the
reserve the valve releases the least recently used resident slots down to a floor
(`--expert-valve-floor`, 50% of every group's slots, never fewer than a token's experts),
giving their whole pages back to the kernel through `madvise(MADV_DONTNEED)`; the mapping
stays and the experts become misses. Above the reserve plus two hysteresis bands the released
slots are re-armed a chunk at a time after `--expert-valve-regrow-secs` of calm. A release
whose pages did not go back latches the valve off: releasing more would only empty the cache.
A sampler thread samples every `--expert-valve-interval-ms` (default 500) and wakes early on a
PSI memory trigger when `/proc/pressure/memory` is writable. Lossless either way: a record is
only ever dropped whole, never changed.

## `fwe bench-store`

```
fwe bench-store <store.k3xs> --bank-mib N --threads T [--steps N] [--seed N]
    [--policy lfu:HALF_LIFE|lru:SECOND_CHANCE] [--slot-align BYTES] [--n-used N] [--n-layer N]
    [--direct] [--snapshot <bank.k3sn>] (--steps times --n-used at most 4194304 timed reads)
```

Drives a seeded stream of decode routings (four ids in five from the first quarter of the
experts) through a bank over the store and prints **one JSON line**:

| Field | Meaning |
|---|---|
| `io` | `"buffered"` or `"direct"` |
| `bank_mib` | the bank's byte budget, in MiB |
| `slot_align` | slot alignment in bytes (default: the page size) |
| `policy` | the eviction policy, as given (default `lfu:262144`) |
| `threads` | threads that read, the calling thread included |
| `steps` | lookups driven; `steps` times `n_used` is at most 4194304, the record reads a run times (32 MiB of timestamps), and more is refused |
| `seed` | seed of the routing stream |
| `layers` | MoE layers of the store |
| `experts` | experts per layer |
| `n_used` | experts a token selects |
| `slots` | slots per group of the bank, in group order |
| `selected` | distinct experts the lookups selected |
| `hits` | of those, already resident |
| `hit_rate` | `hits` over `selected` |
| `records_read` | records read into slots |
| `bytes_read` | bytes read into slots |
| `seconds` | wall time of the lookups and their fills |
| `records_per_second` | `records_read` over `seconds` |
| `gigabytes_per_second` | `bytes_read` over `seconds`, in GB of 1e9 bytes |
| `p50_read_us` | median latency of one record read, in microseconds |
| `p99_read_us` | 99th percentile latency of one record read, in microseconds (nearest rank) |
| `snapshot_restored` | records restored from `--snapshot <bank.k3sn>` before the timed loop; present only when the flag was passed. A snapshot that exists is the bank's starting state, a missing one starts cold, and the loop's end writes the snapshot back. Pass `--n-layer` matching the GGUF's block count when sharing snapshots with `fwe serve` on a model that has non-MoE blocks after its last stored MoE layer |

A read's latency is measured around the read itself, on the thread that performs it. A miss of
an uncached group (no slots) lands outside the bank: it counts in `hit_rate` and is not read, so
it is not in `records_read`.

## Licence

GPL-3.0-only, like the workspace: see `LICENSE` at the repository root.
