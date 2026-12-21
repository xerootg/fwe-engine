//! Unified-APU and discrete-VRAM memory topology classification, TTM GTT pool sizing,
//! explicit `hipHostMalloc` coherence flag mapping, and coarse-grained weight-arena layout.

use fwe_core::backend::{BackendError, DevicePtr, HostKind, MemoryTopology};

/// Linux sysfs parameter exposing the kernel TTM page pool ceiling (`drivers/gpu/drm/ttm/ttm_tt.c`).
pub const TTM_PAGES_LIMIT_SYSFS_PATH: &str = "/sys/module/ttm/parameters/pages_limit";

/// Minimum valid OS virtual memory page size in bytes (`4 KiB`).
pub const MIN_HOST_PAGE_BYTES: u64 = 4096;

/// Default byte alignment for sub-allocated slices inside a coarse-grained HIP weight arena
/// (256-byte GPU cache-line and quantized super-block boundary).
pub const DEFAULT_WEIGHT_ARENA_ALIGN: usize = 256;

/// Deterministic 64-bit seed used by the 128-bit coalesced streaming-read bandwidth verifier.
pub const STREAM_BENCH_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Explicit `hipHostMalloc` flags verified against ROCm 10.2.0 `hip_runtime_api.h`.
///
/// `hipHostMallocDefault` (`0`) is intentionally omitted because its coherence behavior is
/// environment-dependent (`HIP_HOST_COHERENT`); every host allocation specifies coherence and
/// device-mapping bits explicitly.
pub const HIP_HOST_MALLOC_PORTABLE: u32 = 0x01;
pub const HIP_HOST_MALLOC_MAPPED: u32 = 0x02;
pub const HIP_HOST_MALLOC_COHERENT: u32 = 0x4000_0000;
pub const HIP_HOST_MALLOC_NON_COHERENT: u32 = 0x8000_0000;

/// Maps [`HostKind`] to explicit `hipHostMalloc` coherence and address-mapping flags
/// (never `hipHostMallocDefault`). `Coherent` is fine-grained coherent and device-mapped;
/// `Mapped` is device-mapped without a coherence guarantee, so CPU writes reach device reads
/// only through explicit synchronization; `Pinned` is host-only staging.
#[must_use]
pub const fn host_malloc_flags(kind: HostKind) -> u32 {
    match kind {
        HostKind::Pinned => HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_NON_COHERENT,
        HostKind::Coherent => {
            HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT
        }
        HostKind::Mapped => {
            HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_NON_COHERENT
        }
    }
}

/// Returns whether [`HostKind`] maps the host allocation directly into the HIP device virtual
/// address space (`hipHostGetDevicePointer`).
#[must_use]
pub const fn host_kind_is_device_mapped(kind: HostKind) -> bool {
    (host_malloc_flags(kind) & HIP_HOST_MALLOC_MAPPED) != 0
}

/// Classifies an AMD HIP device's physical memory topology from its `Integrated` attribute.
///
/// On Linux `amdgpu`, every integrated AMD APU partitions shared system DRAM into a fixed BIOS
/// UMA carve-out (`mem_info_vram_total`) plus dynamic TTM GTT pages (`mem_info_gtt_total`),
/// corresponding to [`MemoryTopology::UnifiedWithCarveOut`].
#[must_use]
pub const fn classify_hip_memory_topology(integrated: bool) -> MemoryTopology {
    if integrated {
        MemoryTopology::UnifiedWithCarveOut
    } else {
        MemoryTopology::Discrete
    }
}

/// Parses the contents of `/sys/module/ttm/parameters/pages_limit` (expressed in units of the
/// kernel's `PAGE_SIZE`, `ttm_tt_pages_limit() << PAGE_SHIFT` in `amdgpu_ttm_init`) into a
/// positive GTT byte ceiling.
pub fn parse_ttm_pages_limit_bytes(
    raw_text: &str,
    host_page_size_bytes: u64,
) -> Result<u64, BackendError> {
    if host_page_size_bytes < MIN_HOST_PAGE_BYTES || !host_page_size_bytes.is_power_of_two() {
        return Err(BackendError::InvalidCapability(
            "host page size must be a power of two >= 4096",
        ));
    }
    let trimmed = raw_text.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(BackendError::InvalidCapability(
            "invalid ttm.pages_limit sysfs value",
        ));
    }
    let pages: u64 = trimmed
        .parse()
        .map_err(|_| BackendError::InvalidCapability("ttm.pages_limit u64 overflow"))?;
    if pages == 0 {
        return Err(BackendError::InvalidCapability(
            "ttm.pages_limit must be greater than zero",
        ));
    }
    pages
        .checked_mul(host_page_size_bytes)
        .ok_or(BackendError::InvalidCapability(
            "ttm.pages_limit byte ceiling overflow",
        ))
}

/// Validates that `[addr, addr + byte_len)` is non-null, non-empty, does not overflow `usize`, and
/// does not overlap any existing `(start, len)` host registration.
pub fn validate_non_overlapping_host_range(
    addr: usize,
    byte_len: usize,
    existing: impl IntoIterator<Item = (usize, usize)>,
) -> Result<(), BackendError> {
    if addr == 0 || byte_len == 0 {
        return Err(BackendError::InvalidCapability(
            "registered HIP host region cannot be null or empty",
        ));
    }
    let end = addr
        .checked_add(byte_len)
        .ok_or(BackendError::InvalidCapability(
            "registered HIP host address range overflow",
        ))?;
    for (ex_start, ex_len) in existing {
        let ex_end = ex_start.saturating_add(ex_len);
        if addr < ex_end && ex_start < end {
            return Err(BackendError::InvalidCapability(
                "host region overlaps an already registered HIP host mapping",
            ));
        }
    }
    Ok(())
}

/// Checks whether `[start, end)` lies within `[base, base + cap_bytes)`.
#[must_use]
pub fn range_contains(base: u64, cap_bytes: usize, start: u64, end: u64) -> bool {
    start <= end
        && u64::try_from(cap_bytes)
            .ok()
            .and_then(|c| base.checked_add(c))
            .is_some_and(|limit| start >= base && end <= limit)
}

/// Checks whether `query_ptr` is a read-only sub-range of `reg_ptr`.
#[must_use]
pub fn registered_range_matches(reg_ptr: DevicePtr, query_ptr: DevicePtr) -> bool {
    let Ok(len_u64) = u64::try_from(query_ptr.byte_len()) else {
        return false;
    };
    let Some(end) = query_ptr.raw().checked_add(len_u64) else {
        return false;
    };
    query_ptr.is_read_only()
        && range_contains(reg_ptr.raw(), reg_ptr.byte_len(), query_ptr.raw(), end)
}

/// Checks whether `query_ptr` is a read-only sub-range strictly inside the populated
/// `[base_ptr.raw(), base_ptr.raw() + used_bytes)` prefix of an active coarse-grained weight
/// arena, rejecting unallocated tail capacity and post-`reset` / post-`rollback` stale slices.
#[must_use]
pub fn weight_arena_range_matches(
    base_ptr: DevicePtr,
    used_bytes: usize,
    query_ptr: DevicePtr,
) -> bool {
    if used_bytes == 0 || used_bytes > base_ptr.byte_len() || !query_ptr.is_read_only() {
        return false;
    }
    let Ok(len_u64) = u64::try_from(query_ptr.byte_len()) else {
        return false;
    };
    let Some(end) = query_ptr.raw().checked_add(len_u64) else {
        return false;
    };
    range_contains(base_ptr.raw(), used_bytes, query_ptr.raw(), end)
}

/// Authoritative byte budget and pool accounting for an initialized [`crate::HipBackend`].
///
/// On unified APUs (`UnifiedWithCarveOut` and `UnifiedFlat`), `hipMalloc`, coarse-grained unified
/// weight arenas, `hipHostMalloc`, and `hipHostRegister` all draw from the shared DRAM / TTM GTT
/// page limit, so every pool counts against `budget_bytes`. On discrete GPUs (`Discrete`),
/// `budget_bytes` governs device VRAM (`device_bytes + weight_arena_bytes`) while pinned and
/// registered host bytes are tracked independently.
#[derive(Debug)]
pub struct HipMemoryPlan {
    topology: MemoryTopology,
    pool_capacity_bytes: u64,
    budget_bytes: u64,
    ttm_gtt_limit_bytes: Option<u64>,
    device_bytes: u64,
    weight_arena_bytes: u64,
    host_pinned_bytes: u64,
    registered_host_bytes: u64,
}

impl HipMemoryPlan {
    /// Builds a validated HIP memory plan from runtime `(free, total)` memory, optional Linux
    /// `ttm.pages_limit` byte ceiling, and an optional caller-supplied budget override.
    pub fn new(
        topology: MemoryTopology,
        runtime_free_bytes: u64,
        runtime_total_bytes: u64,
        ttm_gtt_limit_bytes: Option<u64>,
        explicit_budget_bytes: Option<u64>,
    ) -> Result<Self, BackendError> {
        if runtime_total_bytes == 0 {
            return Err(BackendError::HardwareUnavailable(
                "HIP runtime reported zero total device memory",
            ));
        }
        if runtime_free_bytes == 0 {
            return Err(BackendError::HardwareUnavailable(
                "HIP runtime reported zero free device memory",
            ));
        }
        if runtime_free_bytes > runtime_total_bytes {
            return Err(BackendError::InvalidCapability(
                "HIP runtime free memory cannot exceed total device memory",
            ));
        }
        if ttm_gtt_limit_bytes == Some(0) {
            return Err(BackendError::InvalidCapability(
                "HIP ttm_gtt_limit_bytes cannot be zero",
            ));
        }
        let effective_ttm = match topology {
            MemoryTopology::Discrete | MemoryTopology::TwoTierNuma => None,
            MemoryTopology::UnifiedFlat | MemoryTopology::UnifiedWithCarveOut => {
                ttm_gtt_limit_bytes
            }
        };
        // `ttm.pages_limit` is an upper-bound ceiling on GTT pages, never additional physical RAM:
        // cap `runtime_total_bytes` from above rather than inflating `pool_capacity_bytes` past
        // the device's reported total pool.
        let pool_capacity_bytes = match effective_ttm {
            Some(ttm) => runtime_total_bytes.min(ttm),
            None => runtime_total_bytes,
        };
        let available_ceiling = runtime_free_bytes.min(pool_capacity_bytes);
        if available_ceiling == 0 {
            return Err(BackendError::HardwareUnavailable(
                "HIP device pool has zero available bytes",
            ));
        }
        let budget_bytes = match explicit_budget_bytes {
            Some(0) => {
                return Err(BackendError::InvalidCapability(
                    "HIP memory_budget_bytes must be > 0",
                ));
            }
            Some(budget) if budget > available_ceiling => {
                return Err(BackendError::HardwareUnavailable(
                    "requested HIP memory_budget_bytes exceeds available memory pool ceiling",
                ));
            }
            Some(budget) => budget,
            None => available_ceiling,
        };
        Ok(Self {
            topology,
            pool_capacity_bytes,
            budget_bytes,
            ttm_gtt_limit_bytes: effective_ttm,
            device_bytes: 0,
            weight_arena_bytes: 0,
            host_pinned_bytes: 0,
            registered_host_bytes: 0,
        })
    }

    #[must_use]
    pub const fn topology(&self) -> MemoryTopology {
        self.topology
    }

    /// Total addressable device pool capacity in bytes (`runtime_total_bytes` capped by
    /// `ttm.pages_limit` on unified APUs when present).
    #[must_use]
    pub const fn pool_capacity_bytes(&self) -> u64 {
        self.pool_capacity_bytes
    }

    /// Active allocation ceiling enforced by `fwe`'s own deterministic byte accounting.
    #[must_use]
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Kernel `ttm.pages_limit` ceiling in bytes when active for a unified APU.
    #[must_use]
    pub const fn ttm_gtt_limit_bytes(&self) -> Option<u64> {
        self.ttm_gtt_limit_bytes
    }

    #[must_use]
    pub const fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    #[must_use]
    pub const fn weight_arena_bytes(&self) -> u64 {
        self.weight_arena_bytes
    }

    #[must_use]
    pub const fn host_pinned_bytes(&self) -> u64 {
        self.host_pinned_bytes
    }

    #[must_use]
    pub const fn registered_host_bytes(&self) -> u64 {
        self.registered_host_bytes
    }

    /// Whether host pinned and registered regions draw from the same physical budget as device
    /// allocations.
    #[must_use]
    pub const fn shares_unified_budget(&self) -> bool {
        matches!(
            self.topology,
            MemoryTopology::UnifiedFlat | MemoryTopology::UnifiedWithCarveOut
        )
    }

    /// Total bytes currently charged against [`Self::budget_bytes`].
    #[must_use]
    pub const fn accounted_budget_bytes(&self) -> u64 {
        let dev_total = self.device_bytes.saturating_add(self.weight_arena_bytes);
        if self.shares_unified_budget() {
            dev_total
                .saturating_add(self.host_pinned_bytes)
                .saturating_add(self.registered_host_bytes)
        } else {
            dev_total
        }
    }

    /// Remaining unallocated bytes inside [`Self::budget_bytes`].
    #[must_use]
    pub const fn remaining_budget_bytes(&self) -> u64 {
        self.budget_bytes
            .saturating_sub(self.accounted_budget_bytes())
    }

    fn verify_budget_headroom(&self, add_bytes: u64) -> Result<(), BackendError> {
        let used = self.accounted_budget_bytes();
        let next = used
            .checked_add(add_bytes)
            .ok_or(BackendError::InvalidCapability(
                "HIP memory accounting overflow",
            ))?;
        if next > self.budget_bytes {
            return Err(BackendError::HardwareUnavailable(
                "HIP allocation exceeds configured memory budget",
            ));
        }
        Ok(())
    }

    pub fn charge_device(&mut self, bytes: u64) -> Result<(), BackendError> {
        if bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP device allocation byte_len must be > 0",
            ));
        }
        self.verify_budget_headroom(bytes)?;
        self.device_bytes =
            self.device_bytes
                .checked_add(bytes)
                .ok_or(BackendError::InvalidCapability(
                    "HIP device_bytes accounting overflow",
                ))?;
        Ok(())
    }

    pub fn release_device(&mut self, bytes: u64) -> Result<(), BackendError> {
        self.device_bytes =
            self.device_bytes
                .checked_sub(bytes)
                .ok_or(BackendError::InvalidCapability(
                    "HIP device_bytes accounting underflow",
                ))?;
        Ok(())
    }

    pub fn charge_weight_arena(&mut self, bytes: u64) -> Result<(), BackendError> {
        if bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP weight arena capacity_bytes must be > 0",
            ));
        }
        self.verify_budget_headroom(bytes)?;
        self.weight_arena_bytes =
            self.weight_arena_bytes
                .checked_add(bytes)
                .ok_or(BackendError::InvalidCapability(
                    "HIP weight_arena_bytes accounting overflow",
                ))?;
        Ok(())
    }

    pub fn release_weight_arena(&mut self, bytes: u64) -> Result<(), BackendError> {
        self.weight_arena_bytes =
            self.weight_arena_bytes
                .checked_sub(bytes)
                .ok_or(BackendError::InvalidCapability(
                    "HIP weight_arena_bytes accounting underflow",
                ))?;
        Ok(())
    }

    pub fn charge_host_pinned(&mut self, bytes: u64) -> Result<(), BackendError> {
        if bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP host allocation byte_len must be > 0",
            ));
        }
        if self.shares_unified_budget() {
            self.verify_budget_headroom(bytes)?;
        }
        self.host_pinned_bytes =
            self.host_pinned_bytes
                .checked_add(bytes)
                .ok_or(BackendError::InvalidCapability(
                    "HIP host_pinned_bytes accounting overflow",
                ))?;
        Ok(())
    }

    pub fn release_host_pinned(&mut self, bytes: u64) -> Result<(), BackendError> {
        self.host_pinned_bytes =
            self.host_pinned_bytes
                .checked_sub(bytes)
                .ok_or(BackendError::InvalidCapability(
                    "HIP host_pinned_bytes accounting underflow",
                ))?;
        Ok(())
    }

    pub fn charge_registered_host(&mut self, bytes: u64) -> Result<(), BackendError> {
        if bytes == 0 {
            return Err(BackendError::InvalidCapability(
                "registered HIP host region cannot be empty",
            ));
        }
        if self.shares_unified_budget() {
            self.verify_budget_headroom(bytes)?;
        }
        self.registered_host_bytes = self.registered_host_bytes.checked_add(bytes).ok_or(
            BackendError::InvalidCapability("HIP registered_host_bytes accounting overflow"),
        )?;
        Ok(())
    }

    pub fn release_registered_host(&mut self, bytes: u64) -> Result<(), BackendError> {
        self.registered_host_bytes = self.registered_host_bytes.checked_sub(bytes).ok_or(
            BackendError::InvalidCapability("HIP registered_host_bytes accounting underflow"),
        )?;
        Ok(())
    }
}

/// Pure bump sub-allocator tracking aligned, read-only tensor slices inside a single coarse-grained
/// weight arena.
#[derive(Debug)]
pub struct WeightArenaLayout {
    base_ptr: DevicePtr,
    cursor_bytes: usize,
    /// Highest arena byte offset ever successfully populated. Unified coarse-grain memory is
    /// populate-once (GPU-cached lines are not invalidated by later CPU writes), so unified
    /// arenas refuse reservations below this mark.
    populated_high_water: usize,
    /// Whether reservations over populated bytes are refused (unified coarse-grain arenas).
    populate_once: bool,
}

/// Move-only top-of-arena reservation returned by [`WeightArenaLayout::reserve`], carrying the
/// byte offset, read-only sub-slice [`DevicePtr`], arena provenance, and cursor bounds for exact
/// LIFO rollback on load failure.
#[derive(Debug)]
pub struct ArenaSliceReservation {
    arena_base_raw: u64,
    offset_bytes: usize,
    saved_cursor_bytes: usize,
    end_cursor_bytes: usize,
    device_ptr: DevicePtr,
}

impl ArenaSliceReservation {
    #[must_use]
    pub const fn offset_bytes(&self) -> usize {
        self.offset_bytes
    }

    #[must_use]
    pub const fn device_ptr(&self) -> DevicePtr {
        self.device_ptr
    }
}

impl WeightArenaLayout {
    /// Creates an empty bump layout over a read-only coarse-grained weight arena `base_ptr`.
    /// `populate_once` enforces the unified coarse-grain populate-once contract (see
    /// [`Self::reserve`]).
    pub fn new(base_ptr: DevicePtr, populate_once: bool) -> Result<Self, BackendError> {
        if !base_ptr.is_read_only() {
            return Err(BackendError::InvalidCapability(
                "HIP coarse-grained weight arena base DevicePtr must be read-only",
            ));
        }
        Ok(Self {
            base_ptr,
            cursor_bytes: 0,
            populated_high_water: 0,
            populate_once,
        })
    }

    #[must_use]
    pub const fn base_ptr(&self) -> DevicePtr {
        self.base_ptr
    }

    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.base_ptr.byte_len()
    }

    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.cursor_bytes
    }

    #[must_use]
    pub const fn remaining_bytes(&self) -> usize {
        self.base_ptr.byte_len().saturating_sub(self.cursor_bytes)
    }

    /// Reserves an `align`-byte-aligned sub-slice of `byte_len` bytes within the arena, returning
    /// its move-only reservation token and read-only [`DevicePtr`]. On populate-once arenas,
    /// reservations reaching into already-populated bytes are refused before any state changes.
    pub fn reserve(
        &mut self,
        byte_len: usize,
        align: usize,
    ) -> Result<ArenaSliceReservation, BackendError> {
        if byte_len == 0 {
            return Err(BackendError::InvalidCapability(
                "HIP weight arena slice byte_len must be > 0",
            ));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(BackendError::InvalidCapability(
                "HIP weight arena slice alignment must be a non-zero power of two",
            ));
        }
        let mask = align - 1;
        let aligned_offset = self
            .cursor_bytes
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or(BackendError::InvalidCapability(
                "HIP weight arena alignment overflow",
            ))?;
        if self.populate_once && aligned_offset < self.populated_high_water {
            return Err(BackendError::InvalidCapability(
                "HIP unified coarse-grained weight-arena bytes are populate-once; free the arena and initialize a new one instead of repopulating",
            ));
        }
        let next_cursor =
            aligned_offset
                .checked_add(byte_len)
                .ok_or(BackendError::InvalidCapability(
                    "HIP weight arena cursor overflow",
                ))?;
        if next_cursor > self.base_ptr.byte_len() {
            return Err(BackendError::BufferBoundsExceeded {
                buffer_len: self.base_ptr.byte_len(),
                offset: aligned_offset,
                len: byte_len,
            });
        }
        let slice_ptr = self.base_ptr.slice(aligned_offset, byte_len)?;
        let saved = self.cursor_bytes;
        self.cursor_bytes = next_cursor;
        Ok(ArenaSliceReservation {
            arena_base_raw: self.base_ptr.raw(),
            offset_bytes: aligned_offset,
            saved_cursor_bytes: saved,
            end_cursor_bytes: next_cursor,
            device_ptr: slice_ptr,
        })
    }

    /// Records `reservation`'s byte range as populated after its in-place population succeeded.
    pub fn commit_populated(&mut self, reservation: &ArenaSliceReservation) {
        self.populated_high_water = self.populated_high_water.max(reservation.end_cursor_bytes);
    }

    /// Rolls the bump cursor back to the position prior to `reservation`, requiring `reservation`
    /// to belong to `self` and to represent the most recent active top-of-stack reservation.
    pub fn rollback(&mut self, reservation: ArenaSliceReservation) -> Result<(), BackendError> {
        if reservation.arena_base_raw != self.base_ptr.raw()
            || reservation.saved_cursor_bytes >= reservation.end_cursor_bytes
            || self.cursor_bytes != reservation.end_cursor_bytes
        {
            return Err(BackendError::InvalidCapability(
                "HIP weight arena rollback requires the active top-of-stack reservation of this arena",
            ));
        }
        self.cursor_bytes = reservation.saved_cursor_bytes;
        Ok(())
    }

    /// Resets the bump cursor to offset `0` while keeping the underlying coarse-grained allocation
    /// and the populate-once high-water mark.
    pub fn reset(&mut self) {
        self.cursor_bytes = 0;
    }
}

/// Deterministic 128-bit (`(lo, hi)`) vector element `(v0, v1)` at 16-byte index `vec_idx` for
/// streaming-read bandwidth verification.
#[must_use]
pub const fn stream_pattern_pair(vec_idx: u64, seed: u64) -> (u64, u64) {
    let v0 = vec_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ seed;
    let v1 = vec_idx.wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (seed >> 1);
    (v0, v1)
}

/// Per-16-byte-element contribution to the order-independent streaming-read 64-bit XOR digest.
#[must_use]
pub const fn stream_pattern_term_xor(v0: u64, v1: u64) -> u64 {
    v0 ^ v1.wrapping_add(0x9e37_79b9_7f4a_7c15)
}

/// Populates `dst` (whose length must be a positive multiple of 16 bytes) in parallel with
/// [`stream_pattern_pair`] in little-endian byte order and returns the expected 64-bit XOR digest.
pub fn fill_stream_pattern_bytes(dst: &mut [u8], seed: u64) -> Result<u64, BackendError> {
    if dst.is_empty() || !dst.len().is_multiple_of(16) {
        return Err(BackendError::InvalidCapability(
            "streaming benchmark buffer length must be a positive multiple of 16 bytes",
        ));
    }
    let total_vecs = dst.len() / 16;
    let workers = std::thread::available_parallelism()
        .map(core::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 8)
        .min(total_vecs);
    let vecs_per_worker = total_vecs.div_ceil(workers);
    let bytes_per_worker = vecs_per_worker * 16;

    let mut total_xor = 0_u64;
    let mut worker_panicked = false;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_idx, chunk) in dst.chunks_mut(bytes_per_worker).enumerate() {
            let base_vec = (chunk_idx * vecs_per_worker) as u64;
            handles.push(scope.spawn(move || {
                let mut local_xor = 0_u64;
                let (slots, _) = chunk.as_chunks_mut::<16>();
                for (i, slot) in slots.iter_mut().enumerate() {
                    let (v0, v1) = stream_pattern_pair(base_vec + (i as u64), seed);
                    slot[0..8].copy_from_slice(&v0.to_le_bytes());
                    slot[8..16].copy_from_slice(&v1.to_le_bytes());
                    local_xor ^= stream_pattern_term_xor(v0, v1);
                }
                local_xor
            }));
        }
        for h in handles {
            match h.join() {
                Ok(part) => total_xor ^= part,
                Err(_) => worker_panicked = true,
            }
        }
    });
    if worker_panicked {
        return Err(BackendError::InvalidCapability(
            "stream-pattern worker panicked",
        ));
    }
    Ok(total_xor)
}

/// Computes the 64-bit streaming-read XOR digest of a host slice whose byte length is a positive
/// multiple of 16.
pub fn compute_stream_xor_digest(src: &[u8]) -> Result<u64, BackendError> {
    if src.is_empty() || !src.len().is_multiple_of(16) {
        return Err(BackendError::InvalidCapability(
            "streaming digest buffer length must be a positive multiple of 16 bytes",
        ));
    }
    let mut acc = 0_u64;
    let (slots, _) = src.as_chunks::<16>();
    for slot in slots {
        let mut lo_b = [0_u8; 8];
        let mut hi_b = [0_u8; 8];
        lo_b.copy_from_slice(&slot[0..8]);
        hi_b.copy_from_slice(&slot[8..16]);
        let v0 = u64::from_le_bytes(lo_b);
        let v1 = u64::from_le_bytes(hi_b);
        acc ^= stream_pattern_term_xor(v0, v1);
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_malloc_flags_are_explicit_non_zero_and_mutually_exclusive_on_coherence() {
        for kind in [HostKind::Pinned, HostKind::Coherent, HostKind::Mapped] {
            let flags = host_malloc_flags(kind);
            assert_ne!(flags, 0, "hipHostMallocDefault (0) must never be used");
            assert_ne!(flags & HIP_HOST_MALLOC_PORTABLE, 0);
            let is_coh = (flags & HIP_HOST_MALLOC_COHERENT) != 0;
            let is_non_coh = (flags & HIP_HOST_MALLOC_NON_COHERENT) != 0;
            assert!(
                is_coh ^ is_non_coh,
                "every HostKind must specify exactly one of Coherent or NonCoherent"
            );
        }
        assert!(!host_kind_is_device_mapped(HostKind::Pinned));
        assert!(host_kind_is_device_mapped(HostKind::Coherent));
        assert!(host_kind_is_device_mapped(HostKind::Mapped));
        assert_ne!(
            host_malloc_flags(HostKind::Coherent),
            host_malloc_flags(HostKind::Mapped)
        );
    }

    #[test]
    fn topology_and_ttm_pages_limit_honor_host_page_size_and_reject_invalid_sysfs()
    -> Result<(), BackendError> {
        assert_eq!(
            classify_hip_memory_topology(false),
            MemoryTopology::Discrete
        );
        assert_eq!(
            classify_hip_memory_topology(true),
            MemoryTopology::UnifiedWithCarveOut
        );

        let gib = 1024 * 1024 * 1024_u64;
        assert_eq!(parse_ttm_pages_limit_bytes("41943040\n", 4096)?, 160 * gib);
        // 64 KiB-page kernels scale `ttm.pages_limit` by 65,536 bytes per page.
        assert_eq!(parse_ttm_pages_limit_bytes("2621440\n", 65_536)?, 160 * gib);
        assert!(parse_ttm_pages_limit_bytes("41943040", 0).is_err());
        assert!(parse_ttm_pages_limit_bytes("41943040", 2048).is_err());
        assert!(parse_ttm_pages_limit_bytes("41943040", 6000).is_err());
        assert!(parse_ttm_pages_limit_bytes("", 4096).is_err());
        assert!(parse_ttm_pages_limit_bytes("0\n", 4096).is_err());
        assert!(parse_ttm_pages_limit_bytes("-10", 4096).is_err());
        assert!(parse_ttm_pages_limit_bytes("41943040 pages", 4096).is_err());
        assert!(parse_ttm_pages_limit_bytes("18446744073709551615", 4096).is_err());
        Ok(())
    }

    #[test]
    fn unified_memory_plan_caps_pool_by_ttm_without_inflating_past_total_ram()
    -> Result<(), BackendError> {
        let gib = 1024 * 1024 * 1024_u64;
        // `free > total` is rejected loudly.
        assert!(
            HipMemoryPlan::new(
                MemoryTopology::UnifiedWithCarveOut,
                181 * gib,
                180 * gib,
                None,
                None,
            )
            .is_err()
        );

        // When vendor runtime reports 180 GiB total / 170 GiB free and TTM caps GTT at 160 GiB,
        // `pool_capacity_bytes` is capped down to 160 GiB.
        let mut plan = HipMemoryPlan::new(
            MemoryTopology::UnifiedWithCarveOut,
            170 * gib,
            180 * gib,
            Some(160 * gib),
            None,
        )?;
        assert_eq!(plan.pool_capacity_bytes(), 160 * gib);
        assert_eq!(plan.budget_bytes(), 160 * gib);
        assert_eq!(plan.ttm_gtt_limit_bytes(), Some(160 * gib));
        assert!(plan.shares_unified_budget());

        // Conversely, an oversized `ttm.pages_limit` (e.g. 256 GiB fleet setting on a 60 GiB APU)
        // never inflates `pool_capacity_bytes` past `runtime_total_bytes` (60 GiB).
        let uncapped_ttm = HipMemoryPlan::new(
            MemoryTopology::UnifiedWithCarveOut,
            58 * gib,
            60 * gib,
            Some(256 * gib),
            None,
        )?;
        assert_eq!(uncapped_ttm.pool_capacity_bytes(), 60 * gib);
        assert_eq!(uncapped_ttm.budget_bytes(), 58 * gib);

        // Explicit budget above TTM ceiling fails loudly.
        assert!(
            HipMemoryPlan::new(
                MemoryTopology::UnifiedWithCarveOut,
                170 * gib,
                180 * gib,
                Some(160 * gib),
                Some(161 * gib),
            )
            .is_err()
        );

        // Charge weight arena (110 GiB), registered mmap (30 GiB), pinned host (10 GiB), device (10 GiB).
        plan.charge_weight_arena(110 * gib)?;
        plan.charge_registered_host(30 * gib)?;
        plan.charge_host_pinned(10 * gib)?;
        plan.charge_device(10 * gib)?;
        assert_eq!(plan.accounted_budget_bytes(), 160 * gib);
        assert_eq!(plan.remaining_budget_bytes(), 0);

        // Even 1 extra byte across any unified pool fails loudly without mutating counters.
        assert!(plan.charge_registered_host(1).is_err());
        assert!(plan.charge_host_pinned(1).is_err());
        assert!(plan.charge_device(1).is_err());
        assert_eq!(plan.accounted_budget_bytes(), 160 * gib);

        plan.release_registered_host(30 * gib)?;
        plan.release_host_pinned(10 * gib)?;
        plan.release_weight_arena(110 * gib)?;
        plan.release_device(10 * gib)?;
        assert_eq!(plan.accounted_budget_bytes(), 0);
        assert!(plan.release_device(1).is_err());

        // Discrete VRAM ignores host TTM ceiling for VRAM pool sizing and does not charge host
        // pinned memory against VRAM budget.
        let mut discrete = HipMemoryPlan::new(
            MemoryTopology::Discrete,
            16 * gib,
            16 * gib,
            Some(64 * gib),
            None,
        )?;
        assert_eq!(discrete.pool_capacity_bytes(), 16 * gib);
        assert_eq!(discrete.ttm_gtt_limit_bytes(), None);
        assert!(!discrete.shares_unified_budget());
        discrete.charge_device(16 * gib)?;
        discrete.charge_host_pinned(4 * gib)?;
        discrete.charge_registered_host(8 * gib)?;
        assert_eq!(discrete.accounted_budget_bytes(), 16 * gib);
        assert_eq!(discrete.host_pinned_bytes(), 4 * gib);
        assert_eq!(discrete.registered_host_bytes(), 8 * gib);
        Ok(())
    }

    #[test]
    fn weight_arena_layout_enforces_lifo_rollback_and_populated_prefix_bounds()
    -> Result<(), BackendError> {
        let writable = DevicePtr::new(0x10_0000, 4096)?;
        assert!(WeightArenaLayout::new(writable, false).is_err());

        let base = DevicePtr::new_read_only(0x10_0000, 1024)?;
        let mut arena = WeightArenaLayout::new(base, true)?;
        assert_eq!(arena.capacity_bytes(), 1024);
        assert_eq!(arena.used_bytes(), 0);
        // Empty arena (`used_bytes == 0`) refuses every pointer in `[0..capacity_bytes)`.
        assert!(!weight_arena_range_matches(
            base,
            arena.used_bytes(),
            base.slice(0, 64)?
        ));

        let r1 = arena.reserve(100, DEFAULT_WEIGHT_ARENA_ALIGN)?;
        let p1 = r1.device_ptr();
        assert_eq!(r1.offset_bytes(), 0);
        assert!(p1.is_read_only());
        assert_eq!(p1.raw(), 0x10_0000);
        assert_eq!(p1.byte_len(), 100);
        assert_eq!(arena.used_bytes(), 100);
        assert!(weight_arena_range_matches(base, arena.used_bytes(), p1));
        // Unallocated tail `[100..1024)` is rejected.
        assert!(!weight_arena_range_matches(
            base,
            arena.used_bytes(),
            base.slice(64, 64)?
        ));

        // Next 256-byte-aligned slice lands at offset 256.
        let r2 = arena.reserve(300, DEFAULT_WEIGHT_ARENA_ALIGN)?;
        let p2 = r2.device_ptr();
        assert_eq!(r2.offset_bytes(), 256);
        assert_eq!(p2.raw(), 0x10_0100);
        assert_eq!(arena.used_bytes(), 556);
        assert!(weight_arena_range_matches(base, arena.used_bytes(), p2));

        // Out-of-order rollback of `r1` while `r2` is on top of the stack must fail without
        // rewinding over `r2`.
        assert!(arena.rollback(r1).is_err());
        assert_eq!(arena.used_bytes(), 556);

        // Foreign-arena reservation is rejected even if cursor offsets happen to match.
        let foreign_base = DevicePtr::new_read_only(0x20_0000, 1024)?;
        let mut foreign_arena = WeightArenaLayout::new(foreign_base, true)?;
        let _ = foreign_arena.reserve(100, DEFAULT_WEIGHT_ARENA_ALIGN)?;
        let foreign_r2 = foreign_arena.reserve(300, DEFAULT_WEIGHT_ARENA_ALIGN)?;
        assert!(arena.rollback(foreign_r2).is_err());
        assert_eq!(arena.used_bytes(), 556);

        // Top-of-stack LIFO rollback of `r2` restores cursor to 100 and invalidates `p2`.
        arena.rollback(r2)?;
        assert_eq!(arena.used_bytes(), 100);
        assert!(weight_arena_range_matches(base, arena.used_bytes(), p1));
        assert!(!weight_arena_range_matches(base, arena.used_bytes(), p2));

        // Non-power-of-two alignment and out-of-bounds slices fail loudly.
        assert!(arena.reserve(64, 3).is_err());
        assert!(arena.reserve(0, 16).is_err());
        assert!(matches!(
            arena.reserve(900, DEFAULT_WEIGHT_ARENA_ALIGN),
            Err(BackendError::BufferBoundsExceeded { .. })
        ));
        assert_eq!(arena.used_bytes(), 100);

        // `reset()` sets `used_bytes == 0`, invalidating pre-reset `p1`.
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert!(!weight_arena_range_matches(base, arena.used_bytes(), p1));
        Ok(())
    }

    #[test]
    fn non_overlapping_host_range_rejects_null_empty_and_overlapping_spans() {
        assert!(validate_non_overlapping_host_range(0, 64, []).is_err());
        assert!(validate_non_overlapping_host_range(0x1000, 0, []).is_err());
        assert!(validate_non_overlapping_host_range(0x2000, 0x1000, [(0x1000, 0x1000)]).is_ok());
        assert!(validate_non_overlapping_host_range(0x1fff, 16, [(0x1000, 0x1000)]).is_err());
        assert!(validate_non_overlapping_host_range(0x1800, 64, [(0x1000, 0x1000)]).is_err());
    }

    #[test]
    fn parallel_stream_pattern_fill_equals_scalar_digest() -> Result<(), BackendError> {
        let mut buf = vec![0_u8; 4096];
        let parallel_digest = fill_stream_pattern_bytes(&mut buf, STREAM_BENCH_SEED)?;
        let scalar_digest = compute_stream_xor_digest(&buf)?;
        assert_eq!(parallel_digest, scalar_digest);
        assert_ne!(parallel_digest, 0);
        assert!(fill_stream_pattern_bytes(&mut [], STREAM_BENCH_SEED).is_err());
        assert!(fill_stream_pattern_bytes(&mut [0_u8; 24], STREAM_BENCH_SEED).is_err());
        Ok(())
    }
}
