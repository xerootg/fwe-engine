//! GLM-5.3-Flash's routed experts read from the expert store through a bank, for `fwe generate
//! --expert-store`: the check of the store against the GGUF before anything loads, the bank
//! every MoE layer's experts come from, and what a run did through it.
//!
//! The core bank decides which slot holds which record and whether a record landed, and the
//! store's bank does the reads ([`StoreBank`]). A layer's experts make a run of columns resident
//! with one lookup and one fill for the union of their experts, then each expert is handed out
//! as a [`SwiGlu`] over its slot for as long as the bank is held, so an expert is read only
//! while its record is landed.
//!
//! The bank uses the fork's policy, decaying LFU. Its victim search steps over the experts the
//! protection window keeps for layers whose slots something may still be reading, which can
//! leave no slot to evict and refuse a plan. This source applies its plan before it plans again,
//! so nothing reads a plan's slots that long: it selects with [`RoutingKind::Applied`], which
//! protects nothing and is never refused a plan that fits the group's slots. LRU is asked for by
//! a flag.

use std::fs::File;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::backend::{BackendError as CoreBackendError, SharedHostRegion};
use fwe_core::expert_bank::{BankGroupLayout, EvictionPolicy, Routing, RoutingKind};
use fwe_core::ggml_dot::{DotMatrix, DotWeight};
use fwe_core::glm5::{Glm5Config, Glm5Ffn};
use fwe_core::glm5_ffn::{FfnError, RoutedExpertSource, SwiGlu};
#[cfg(any(feature = "cuda", feature = "hip"))]
use fwe_core::ieee_lane32::IeeeDotWeight;
use fwe_expert_store::bank::{Lookup, StoreBank, groups_of};
use fwe_expert_store::error::Error as BankError;
use fwe_expert_store::file::{IoMode, StoreFile, release_pages};
use fwe_expert_store::page_size;
use fwe_expert_store::region::MemoryLock;
use fwe_formats::expert_store::{
    ExpertMatrix, ExpertSample, ExpertStore, StoreError, StoreLayer, StoreLayout,
    release_gguf_pages, sampled, verify_store,
};
use fwe_formats::gguf::ShardedGgufFile;

/// The records a run compares with the GGUF before it loads anything: one of every MoE layer.
const SAMPLE: ExpertSample = ExpertSample::OnePerLayer;

const POISONED: &str = "the expert bank's lock was poisoned by a panic";
/// The fork's LFU half-life, in planned ids: what its cache uses unless its environment says
/// another. (Its second chance only counts under LFU and never picks a victim there.)
const FORK_HALF_LIFE: u32 = 262_144;
const HELD: &str = "the bank was asked while one of its layers was handing out an expert";

/// How the bank is sized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BankSize {
    /// `--expert-bank-mib`: the bank's byte budget, split over its groups.
    Bytes(NonZeroU64),
    /// `--expert-bank-records`: at least this many records in every group, whatever they weigh.
    Records(NonZeroU32),
}

/// The expert store a run reads its routed experts from (`--expert-store`), the size of its
/// bank and whether the bank uses LRU. The size is never implied: the bank is one region of
/// memory that can be as large as the model's experts, so a store is opened with a size or not
/// at all. The policy is the fork's LFU unless LRU is asked for by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpertStoreOptions {
    path: PathBuf,
    nvme_p2p_bdf: Option<String>,
    nvme_p2p_model: Option<String>,
    size: BankSize,
    /// `--expert-bank-lru`.
    lru: bool,
}

impl ExpertStoreOptions {
    /// The bank is sized one way, by bytes or by records, and never by default.
    pub(crate) fn new(
        path: PathBuf,
        bank_mib: Option<NonZeroU64>,
        bank_records: Option<NonZeroU32>,
        lru: bool,
    ) -> Result<Self, String> {
        let size = match (bank_mib, bank_records) {
            (None, None) => {
                return Err(
                    "`--expert-store` needs the size of its bank: `--expert-bank-mib N` or `--expert-bank-records N`"
                        .into(),
                );
            }
            (Some(mib), None) => BankSize::Bytes(
                NonZeroU64::new(
                    mib.get()
                        .checked_mul(1 << 20)
                        .ok_or("`--expert-bank-mib` is more bytes than a bank can hold")?,
                )
                .ok_or("`--expert-bank-mib` is more bytes than a bank can hold")?,
            ),
            (None, Some(records)) => BankSize::Records(records),
            (Some(_), Some(_)) => {
                return Err(
                    "`--expert-bank-mib` and `--expert-bank-records` each size the bank: give one"
                        .into(),
                );
            }
        };
        Ok(Self {
            path,
            nvme_p2p_bdf: None,
            nvme_p2p_model: None,
            size,
            lru,
        })
    }

    /// Constructs bank options backed by a dedicated userspace NVMe P2P scratch controller
    /// (`--nvme-p2p <bdf> [--nvme-p2p-model <substr>]`).
    pub(crate) fn new_nvme_p2p(
        pci_bdf: String,
        expected_model_substr: Option<String>,
        bank_mib: Option<NonZeroU64>,
        bank_records: Option<NonZeroU32>,
        lru: bool,
    ) -> Result<Self, String> {
        let mut opts = Self::new(PathBuf::new(), bank_mib, bank_records, lru)
            .map_err(|why| why.replace("`--expert-store`", "`--nvme-p2p`"))?;
        opts.nvme_p2p_bdf = Some(pci_bdf);
        opts.nvme_p2p_model = expected_model_substr;
        Ok(opts)
    }

    #[must_use]
    pub(crate) fn path(&self) -> &std::path::Path {
        &self.path
    }

    #[must_use]
    pub(crate) fn nvme_p2p_bdf(&self) -> Option<&str> {
        self.nvme_p2p_bdf.as_deref()
    }

    #[must_use]
    pub(crate) fn nvme_p2p_model(&self) -> Option<&str> {
        self.nvme_p2p_model.as_deref()
    }

    /// The bank's policy: the fork's decaying LFU, or LRU with no second chance when
    /// `--expert-bank-lru` is given.
    pub(crate) fn policy(&self) -> EvictionPolicy {
        if self.lru {
            EvictionPolicy::Lru { second_chance: 0 }
        } else {
            EvictionPolicy::Lfu {
                half_life: NonZeroU32::new(FORK_HALF_LIFE).unwrap_or(NonZeroU32::MIN),
            }
        }
    }

    /// The bank's byte budget.
    pub(crate) fn budget(
        &self,
        groups: &[BankGroupLayout],
        n_expert: u32,
        page: u64,
    ) -> Result<u64, String> {
        match self.size {
            BankSize::Bytes(bytes) => Ok(bytes.get()),
            BankSize::Records(records) => budget_for_records(groups, records.get(), n_expert, page),
        }
    }
}

/// The smallest byte budget that gives every group of `groups` at least `records` slots, as many
/// as it has experts. The budget is split by each group's share of the expert bytes, and a group
/// of `n` slots spends `n + 1` strides of its record rounded up to `page`; one stride more than
/// the exact budget absorbs the rounding of a share.
fn budget_for_records(
    groups: &[BankGroupLayout],
    records: u32,
    n_expert: u32,
    page: u64,
) -> Result<u64, String> {
    let too_large = || "the expert store is larger than a bank can be sized for".to_owned();
    let experts = u64::from(n_expert);
    let keys = |group: &BankGroupLayout| {
        u64::try_from(group.layers().len())
            .ok()
            .and_then(|layers| layers.checked_mul(experts))
            .ok_or_else(too_large)
    };
    let host = |group: &BankGroupLayout| {
        keys(group)?
            .checked_mul(group.payload_bytes())
            .ok_or_else(too_large)
    };
    let total = groups.iter().map(host).try_fold(0_u64, |total, bytes| {
        total.checked_add(bytes?).ok_or_else(too_large)
    })?;
    let mut budget = 0_u64;
    let mut widest = 0_u64;
    for group in groups {
        let strides = u64::from(records).min(keys(group)?).saturating_add(1);
        let stride = group
            .record_bytes()
            .checked_next_multiple_of(page)
            .ok_or_else(too_large)?;
        let bytes = strides.checked_mul(stride).ok_or_else(too_large)?;
        // The group's share is budget * host / total, rounded down; it has to reach `bytes`.
        let times = bytes.checked_mul(total).ok_or_else(too_large)?;
        let host = host(group)?;
        let exact = times / host + u64::from(times % host != 0);
        budget = budget.max(exact);
        widest = widest.max(stride);
    }
    budget.checked_add(widest).ok_or_else(too_large)
}

/// An expert store checked against the GGUF a run loads: its layout is the GGUF's, and the
/// records of [`SAMPLE`] held the GGUF's bytes.
#[derive(Debug, Clone)]
pub(crate) struct CheckedExpertStore {
    options: ExpertStoreOptions,
    layout: StoreLayout,
    compared: u64,
}

impl CheckedExpertStore {
    #[must_use]
    pub(crate) const fn options(&self) -> &ExpertStoreOptions {
        &self.options
    }

    #[must_use]
    pub(crate) const fn layout(&self) -> &StoreLayout {
        &self.layout
    }

    #[must_use]
    pub(crate) const fn compared(&self) -> u64 {
        self.compared
    }
}

/// Opens the store under `options` and proves it holds `gguf`'s routed experts: its layout is
/// the GGUF's plan, and one record of every MoE layer is the GGUF's bytes. The pages the proof
/// reads are then told to the OS to be not needed, so a run that reads its experts from the
/// store keeps neither file's expert pages in the page cache.
///
/// A refusal says whose it is: the GGUF's, when its routed experts cannot go into a store or
/// could not be read to compare; the store's, when its layout or its records differ, or when it
/// could not be opened or read.
pub(crate) fn check(
    options: &ExpertStoreOptions,
    gguf: &ShardedGgufFile,
) -> Result<CheckedExpertStore, String> {
    if options.nvme_p2p_bdf.is_some() {
        let layout = StoreLayout::plan(gguf)
            .map_err(|err| format!("this GGUF's routed experts cannot go into a store: {err}"))?;
        return Ok(CheckedExpertStore {
            options: options.clone(),
            layout,
            compared: 0,
        });
    }
    let path = options.path.display();
    let store = ExpertStore::open(&options.path)
        .map_err(|err| format!("`--expert-store {path}`: {err}"))?;
    // The comparison plans the GGUF first, and its error says whose it is: the plan's and the
    // GGUF's read errors are the GGUF's, the rest the store's.
    let report = verify_store(&store, gguf, SAMPLE).map_err(|err| match err {
        StoreError::NoExperts
        | StoreError::BadExpertTensor { .. }
        | StoreError::IncompleteLayer { .. }
        | StoreError::ExpertCountMismatch { .. } => {
            format!("this GGUF's routed experts cannot go into a store: {err}")
        }
        StoreError::Gguf(err) => {
            format!("this GGUF's routed experts could not be read to compare them with `--expert-store {path}`: {err}")
        }
        err => format!("`--expert-store {path}` does not hold this GGUF's routed experts: {err}"),
    })?;
    let release = || format!("`--expert-store {path}`: releasing the pages its check read");
    release_gguf_pages(&store, gguf, SAMPLE).map_err(|err| format!("{}: {err}", release()))?;
    let file =
        File::open(&options.path).map_err(|err| format!("`--expert-store {path}`: {err}"))?;
    for (layer, expert) in sampled(store.layout(), SAMPLE) {
        let record = store
            .layout()
            .record(layer.layer(), expert)
            .map_err(|err| format!("{}: {err}", release()))?;
        release_pages(&file, record.offset(), record.bytes())
            .map_err(|err| format!("{}: {err}", release()))?;
    }
    Ok(CheckedExpertStore {
        options: options.clone(),
        layout: store.layout().clone(),
        compared: report.records,
    })
}

/// What a run did through the expert store's bank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpertStoreStats {
    /// MoE layers served from the store.
    pub(crate) layers: usize,
    /// Records of every group of the bank, in group order.
    pub(crate) slots: Vec<u32>,
    /// Bytes of the bank's records.
    pub(crate) bytes: u64,
    /// Records compared with the GGUF when the store was checked.
    pub(crate) compared: u64,
    /// Runs of columns the bank made resident: one for a column, more for a pass wider than the
    /// bank.
    pub(crate) runs: u64,
    /// Records read into the bank.
    pub(crate) records_read: u64,
    /// Records whose slots the bank gave to other experts.
    pub(crate) evictions: u64,
}

impl ExpertStoreStats {
    /// The bank as it was opened, for the load summary.
    pub(crate) fn describe_bank(&self) -> String {
        self.bank()
    }

    /// The bank and what the run did through it.
    pub(crate) fn describe(&self) -> String {
        format!(
            "{}, {} runs made resident, {} records read, {} evicted",
            self.bank(),
            self.runs,
            self.records_read,
            self.evictions
        )
    }

    fn bank(&self) -> String {
        format!(
            "expert store: {} layers from the bank ({} records in {} group{}, {:.1} MiB), {} records compared with the GGUF",
            self.layers,
            self.slots.iter().sum::<u32>(),
            self.slots.len(),
            if self.slots.len() == 1 { "" } else { "s" },
            self.bytes as f64 / f64::from(1 << 20),
            self.compared
        )
    }
}

/// The bank between two of its plans: the bank, the scratch of a plan and what the run did.
#[derive(Debug)]
struct BankState {
    bank: StoreBank,
    lookup: Lookup,
    /// The distinct experts of the run of columns being made resident.
    union: Vec<u32>,
    /// `[experts]`: the stamp of an id's last visit, so the union holds an id once.
    seen: Vec<u32>,
    stamp: u32,
    runs: u64,
    records_read: u64,
}

/// The bank of one model, the file its fills read, and the bank as it was opened.
///
/// Every layer's source shares this one lock: a plan with its fill is one step under it, and an
/// expert is handed out under it. One thread runs the model, so a lock that is held when a
/// source asks for it is held by a hand-out the ask is inside, this layer's or another layer's,
/// and the ask fails instead of waiting for it.
#[derive(Debug)]
struct Bank {
    state: Mutex<BankState>,
    file: StoreFile,
    /// MoE layers the bank serves.
    layers: usize,
    /// The group of the bank whose slots hold each model layer's records.
    group_of: Vec<Option<usize>>,
    slots: Vec<u32>,
    bytes: u64,
    compared: u64,
}

impl Bank {
    /// Opens the checked store again for the bank, with the store's policy, and sizes the bank
    /// over its layout. Every group has to hold at least the experts one token selects: a group
    /// that holds fewer is uncached, and nothing would serve its layers from the bank.
    fn open(
        checked: &CheckedExpertStore,
        config: &Glm5Config,
        threads: NonZeroUsize,
    ) -> Result<Self, String> {
        if checked.options.nvme_p2p_bdf.is_some() {
            return Err(
                "`--nvme-p2p` userspace NVMe P2P is not supported for architecture `glm5-next`"
                    .to_owned(),
            );
        }
        let path = checked.options.path.display();
        let file = StoreFile::open(&checked.options.path, IoMode::Buffered)
            .map_err(|err| format!("`--expert-store {path}`: {err}"))?;
        if file.layout() != &checked.layout {
            return Err(format!(
                "`--expert-store {path}` changed since it was checked"
            ));
        }
        let n_expert = u32::try_from(config.num_experts())
            .map_err(|_| "the model has more experts than a bank counts".to_owned())?;
        let n_used = u32::try_from(config.experts_per_tok())
            .map_err(|_| "the model selects more experts than a bank counts".to_owned())?;
        let layers = checked
            .layout
            .layers()
            .last()
            .ok_or_else(|| format!("`--expert-store {path}` holds no MoE layer"))?
            .layer()
            .checked_add(1)
            .ok_or_else(|| "the store indexes more layers than a bank serves".to_owned())?;
        let routing = Routing::new(layers, n_expert, n_used)
            .map_err(|err| format!("`--expert-store {path}`: {err}"))?;
        let page = page_size()
            .and_then(|page| {
                u64::try_from(page.bytes()).map_err(|_| fwe_expert_store::Error::SizeOverflow)
            })
            .map_err(|err| format!("`--expert-store {path}`: {err}"))?;
        let groups =
            groups_of(&checked.layout).map_err(|err| format!("`--expert-store {path}`: {err}"))?;
        let budget = checked.options.budget(&groups, n_expert, page)?;
        let bank = StoreBank::open(
            &checked.layout,
            routing,
            budget,
            page,
            checked.options.policy(),
            MemoryLock::Unlocked,
            threads,
        )
        .map_err(|err| format!("`--expert-store {path}`: {err}"))?;
        for group in bank.geometry().groups() {
            if group.n_slots() == 0 {
                return Err(format!(
                    "`--expert-store {path}`: the bank gives layers {:?} {} bytes, which hold fewer than the {n_used} records a token selects; give it more (`--expert-bank-mib`), or at least {n_used} records a group (`--expert-bank-records`)",
                    group.layers(),
                    group.budget_bytes()
                ));
            }
        }
        let geometry = bank.geometry();
        let slots: Vec<u32> = geometry
            .groups()
            .iter()
            .map(|group| group.n_slots())
            .collect();
        let bytes = geometry
            .groups()
            .iter()
            .map(|group| group.region_bytes())
            .sum();
        let mut group_of = vec![None; layers as usize];
        for (group, plan) in geometry.groups().iter().enumerate() {
            for &layer in plan.layers() {
                group_of[layer as usize] = Some(group);
            }
        }
        let routed = |layer: &StoreLayer| {
            let at = layer.layer() as usize;
            at < config.spec().layers() && config.spec().ffn(at) == Some(Glm5Ffn::Moe)
        };
        let served = checked
            .layout
            .layers()
            .iter()
            .filter(|layer| routed(layer))
            .count();
        let experts = config.num_experts();
        Ok(Self {
            state: Mutex::new(BankState {
                bank,
                lookup: Lookup::with_capacity(n_expert),
                union: Vec::with_capacity(experts),
                seen: vec![0; experts],
                stamp: 0,
                runs: 0,
                records_read: 0,
            }),
            file,
            layers: served,
            group_of,
            slots,
            bytes,
            compared: checked.compared,
        })
    }
}

/// One matrix of a record: how it is quantized and where it lies in the record.
#[derive(Debug, Clone)]
struct Part {
    weight: DotWeight,
    range: Range<usize>,
}

impl Part {
    /// The part for `matrix`, which has to hold `rows` rows of `cols`.
    fn new(
        layer: &StoreLayer,
        matrix: ExpertMatrix,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let at = format!("layer {}: {matrix}", layer.layer());
        let part = layer.part(matrix).ok_or_else(|| {
            format!(
                "layer {}: the store's records have no {matrix}",
                layer.layer()
            )
        })?;
        let qtype = part
            .ggml_type()
            .to_core_quant_type()
            .map_err(|err| format!("{at}: {err}"))?;
        let weight = DotWeight::try_from(qtype).map_err(|err| format!("{at}: {err}"))?;
        let row = weight
            .quant_type()
            .row_bytes(cols)
            .map_err(|err| format!("{at}: {err}"))?;
        let bytes = usize::try_from(part.bytes()).map_err(|_| format!("{at}: too large"))?;
        if row.checked_mul(rows) != Some(bytes) {
            return Err(format!(
                "{at}: an expert's {matrix} holds {bytes} bytes, and the model needs {rows} rows of {cols}"
            ));
        }
        let range = layer
            .part_range(matrix)
            .ok_or_else(|| format!("{at}: absent from the records"))?;
        let start = usize::try_from(range.start).map_err(|_| format!("{at}: too large"))?;
        let end = usize::try_from(range.end).map_err(|_| format!("{at}: too large"))?;
        Ok(Self {
            weight,
            range: start..end,
        })
    }

    /// The matrix as it lies in `record`.
    fn matrix<'a>(&self, record: &'a [u8], layer: u32) -> Result<DotMatrix<'a>, FfnError> {
        let bytes = record.get(self.range.clone()).ok_or_else(|| {
            FfnError::Source(format!(
                "layer {layer}: the bank's slot holds {} bytes of a record that needs {}",
                record.len(),
                self.range.end
            ))
        })?;
        Ok(DotMatrix::new(self.weight, bytes))
    }
}

/// The routed experts of one MoE layer, served from the store's bank. A layer's weights hold
/// their own, so handing a layer out needs no lookup and can meet no absence.
#[derive(Debug, Clone)]
pub(crate) struct BankedLayer {
    bank: Arc<Bank>,
    layer: u32,
    /// The group of the bank whose slots hold the layer's records.
    group: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    limit: f32,
    gate: Part,
    up: Part,
    down: Part,
}

/// Device-mapping layout of one MoE layer inside the shared host [`fwe_expert_store::region::BankRegion`].
#[cfg(any(feature = "cuda", feature = "hip"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BankedLayerGpuLayout {
    pub(crate) group_offset: usize,
    pub(crate) group_region_bytes: usize,
    pub(crate) slot_stride_bytes: u64,
    pub(crate) gate_offset: usize,
    pub(crate) up_offset: usize,
    pub(crate) down_offset: usize,
    pub(crate) gate_weight: IeeeDotWeight,
    pub(crate) up_weight: IeeeDotWeight,
    pub(crate) down_weight: IeeeDotWeight,
}

impl BankedLayer {
    fn new(bank: &Arc<Bank>, layer: &StoreLayer, config: &Glm5Config) -> Result<Self, String> {
        let at = layer.layer();
        let group = bank
            .group_of
            .get(at as usize)
            .copied()
            .flatten()
            .ok_or_else(|| format!("layer {at}: no group of the bank holds its records"))?;
        let limit = config
            .swiglu_clamp_exp(at as usize)
            .ok_or_else(|| format!("layer {at}: the model gives no clamp limit for its experts"))?;
        let (hidden, inter) = (config.hidden(), config.expert_ffn());
        let new = |matrix, rows, cols| Part::new(layer, matrix, rows, cols);
        Ok(Self {
            bank: Arc::clone(bank),
            layer: at,
            group,
            experts: config.num_experts(),
            hidden,
            inter,
            limit,
            gate: new(ExpertMatrix::Gate, inter, hidden)?,
            up: new(ExpertMatrix::Up, inter, hidden)?,
            down: new(ExpertMatrix::Down, hidden, inter)?,
        })
    }

    /// Returns a [`SharedHostRegion`] pin over the shared `BankRegion` backing this bank for
    /// one-time registration via [`fwe_core::backend::DeviceAllocator::register_host`].
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn shared_host_pin(&self) -> Result<SharedHostRegion, CoreBackendError> {
        let state = self
            .bank
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.bank.region().shared_host_pin()
    }

    /// Returns byte offsets, strides, and quantization types for binding this MoE layer into
    /// [`fwe_runtime::glm5_gpu::Glm5GpuMoeWeights::BankMapped`].
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn gpu_layout(&self) -> Result<BankedLayerGpuLayout, String> {
        let state = self
            .bank
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let group_reg = state
            .bank
            .region()
            .layout()
            .groups()
            .get(self.group)
            .ok_or_else(|| format!("layer {}: bank group {} missing", self.layer, self.group))?;
        let n_slots = usize::try_from(group_reg.n_slots())
            .map_err(|_| format!("layer {}: bank slot count overflow", self.layer))?;
        let group_region_bytes = n_slots
            .checked_mul(group_reg.stride())
            .ok_or_else(|| format!("layer {}: bank group byte length overflow", self.layer))?;
        let slot_stride_bytes = u64::try_from(group_reg.stride())
            .map_err(|_| format!("layer {}: bank stride overflow", self.layer))?;
        let gate_weight = IeeeDotWeight::try_from(self.gate.weight.quant_type())
            .map_err(|err| format!("layer {} gate: {err}", self.layer))?;
        let up_weight = IeeeDotWeight::try_from(self.up.weight.quant_type())
            .map_err(|err| format!("layer {} up: {err}", self.layer))?;
        let down_weight = IeeeDotWeight::try_from(self.down.weight.quant_type())
            .map_err(|err| format!("layer {} down: {err}", self.layer))?;
        Ok(BankedLayerGpuLayout {
            group_offset: group_reg.offset(),
            group_region_bytes,
            slot_stride_bytes,
            gate_offset: self.gate.range.start,
            up_offset: self.up.range.start,
            down_offset: self.down.range.start,
            gate_weight,
            up_weight,
            down_weight,
        })
    }

    /// Makes resident the experts of the longest contiguous column run starting at `from_col`
    /// (`expert_ids` has length `n_cols * top_k`), writes each `(col, k)` pair's resident bank
    /// slot index into `out_slots[..run_cols * top_k]`, and returns `run_cols` (`>= 1`).
    ///
    /// Callers driving a GPU backend must synchronize their execution stream before invoking this
    /// method so no in-flight GPU kernel reads a bank slot evicted and overwritten by `fill`.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn retain_and_resolve_slots(
        &self,
        expert_ids: &[u32],
        top_k: usize,
        from_col: usize,
        out_slots: &mut [u32],
    ) -> Result<usize, FfnError> {
        let mut state = self.lock()?;
        let BankState {
            bank,
            lookup,
            union,
            seen,
            stamp,
            runs,
            records_read,
        } = &mut *state;
        if top_k == 0 || !expert_ids.len().is_multiple_of(top_k) {
            return Err(FfnError::InvalidShape(
                "bank slot resolution expert_ids length is not a multiple of top_k",
            ));
        }
        let columns = expert_ids.len() / top_k;
        if from_col >= columns {
            return Err(FfnError::InvalidShape(
                "bank slot resolution starting column out of range",
            ));
        }
        let group = bank.geometry().groups().get(self.group).ok_or_else(|| {
            FfnError::Source(format!(
                "layer {}: no group of the bank holds its records",
                self.layer
            ))
        })?;
        let capacity = usize::try_from(group.n_slots()).map_err(|_| {
            FfnError::Source(format!(
                "layer {}: more slots than this target counts",
                self.layer
            ))
        })?;
        let no_expert = |id: usize| FfnError::NoExpert {
            id,
            experts: self.experts,
        };
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            seen.fill(0);
            *stamp = 1;
        }
        union.clear();
        let mut served = 0usize;
        while from_col + served < columns {
            let col_ids = &expert_ids[(from_col + served) * top_k..(from_col + served + 1) * top_k];
            let mut fresh = 0usize;
            for &id_u32 in col_ids {
                let id = id_u32 as usize;
                fresh += usize::from(seen.get(id).ok_or(no_expert(id))? != stamp);
            }
            if union.len() + fresh > capacity {
                break;
            }
            for &id_u32 in col_ids {
                let id = id_u32 as usize;
                let visit = seen.get_mut(id).ok_or(no_expert(id))?;
                if *visit != *stamp {
                    *visit = *stamp;
                    union.push(id_u32);
                }
            }
            served += 1;
        }
        if served == 0 {
            let first = &expert_ids[from_col * top_k..(from_col + 1) * top_k];
            let distinct = first
                .iter()
                .enumerate()
                .filter(|(i, id)| !first[..*i].contains(id))
                .count();
            return Err(FfnError::Source(format!(
                "layer {}: a column selects {distinct} experts and the bank holds {capacity}",
                self.layer
            )));
        }
        let pairs = served * top_k;
        if out_slots.len() < pairs {
            return Err(FfnError::InvalidShape(
                "bank slot resolution output slice too small",
            ));
        }
        bank.lookup(lookup, self.layer, RoutingKind::Applied, union)
            .map_err(|err| self.unserved(&err))?;
        let filled = bank
            .fill(&self.bank.file, lookup)
            .map_err(|err| self.unserved(&err))?;
        *runs += 1;
        *records_read += u64::try_from(filled.read).unwrap_or(u64::MAX);

        let run_ids = &expert_ids[from_col * top_k..(from_col + served) * top_k];
        for (dst, &eid) in out_slots[..pairs].iter_mut().zip(run_ids.iter()) {
            let slot = bank
                .expert_bank()
                .resident_slot(self.layer, eid)
                .map_err(|err| FfnError::Source(format!("layer {}: {err}", self.layer)))?
                .ok_or_else(|| {
                    FfnError::Source(format!(
                        "layer {}: expert {eid} is not resident after bank fill",
                        self.layer
                    ))
                })?;
            *dst = slot;
        }
        Ok(served)
    }

    /// What the run did through the bank so far. It waits for the lock instead of failing, so
    /// it must not be asked for from inside a hand-out: the load summary asks, after the load,
    /// and the end of the run asks, and nothing else does.
    pub(crate) fn stats(&self) -> ExpertStoreStats {
        let state = self
            .bank
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        ExpertStoreStats {
            layers: self.bank.layers,
            slots: self.bank.slots.clone(),
            bytes: self.bank.bytes,
            compared: self.bank.compared,
            runs: state.runs,
            records_read: state.records_read,
            evictions: state.bank.evictions(),
        }
    }

    /// The bank, or why it cannot be had. The lock is taken without waiting: one thread runs
    /// the model, so a lock that is held is held by a hand-out this ask is inside, this layer's
    /// or another layer's over the same bank, and that is an error rather than a wait that never
    /// ends. A lock a panic left behind is named too.
    fn lock(&self) -> Result<MutexGuard<'_, BankState>, FfnError> {
        self.bank.state.try_lock().map_err(|held| match held {
            TryLockError::Poisoned(_) => FfnError::Source(POISONED.to_owned()),
            TryLockError::WouldBlock => FfnError::Source(HELD.to_owned()),
        })
    }

    fn unserved(&self, err: &BankError) -> FfnError {
        FfnError::Source(format!("layer {}: {err}", self.layer))
    }
}

impl RoutedExpertSource for BankedLayer {
    fn experts(&self) -> usize {
        self.experts
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn inter(&self) -> usize {
        self.inter
    }

    fn retain(&self, ids: &[usize], top_k: usize, from: usize) -> Result<usize, FfnError> {
        let mut state = self.lock()?;
        let BankState {
            bank,
            lookup,
            union,
            seen,
            stamp,
            runs,
            records_read,
        } = &mut *state;
        let columns = ids.len() / top_k;
        let group = bank.geometry().groups().get(self.group).ok_or_else(|| {
            FfnError::Source(format!(
                "layer {}: no group of the bank holds its records",
                self.layer
            ))
        })?;
        let capacity = usize::try_from(group.n_slots()).map_err(|_| {
            FfnError::Source(format!(
                "layer {}: more slots than this target counts",
                self.layer
            ))
        })?;
        let no_expert = |id: usize| FfnError::NoExpert {
            id,
            experts: self.experts,
        };
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            seen.fill(0);
            *stamp = 1;
        }
        union.clear();
        let mut served = 0;
        while from + served < columns {
            let column = &ids[(from + served) * top_k..(from + served + 1) * top_k];
            let mut fresh = 0;
            for &id in column {
                fresh += usize::from(seen.get(id).ok_or(no_expert(id))? != stamp);
            }
            if union.len() + fresh > capacity {
                break;
            }
            for &id in column {
                let visit = seen.get_mut(id).ok_or(no_expert(id))?;
                if *visit != *stamp {
                    *visit = *stamp;
                    union.push(u32::try_from(id).map_err(|_| no_expert(id))?);
                }
            }
            served += 1;
        }
        if served == 0 {
            let first = &ids[from * top_k..(from + 1) * top_k];
            let distinct = first
                .iter()
                .enumerate()
                .filter(|(i, id)| !first[..*i].contains(id))
                .count();
            return Err(FfnError::Source(format!(
                "layer {}: a column selects {distinct} experts and the bank holds {capacity}",
                self.layer
            )));
        }
        // Applied before anything plans again: nothing protects these experts, and the plan
        // is never refused once it fits the group's slots.
        bank.lookup(lookup, self.layer, RoutingKind::Applied, union)
            .map_err(|err| self.unserved(&err))?;
        let filled = bank
            .fill(&self.bank.file, lookup)
            .map_err(|err| self.unserved(&err))?;
        *runs += 1;
        *records_read += u64::try_from(filled.read).unwrap_or(u64::MAX);
        Ok(served)
    }

    fn expert(&self, id: usize, apply: &mut dyn FnMut(SwiGlu<'_>) -> bool) -> Result<(), FfnError> {
        let state = self.lock()?;
        let id = u32::try_from(id).map_err(|_| FfnError::NoExpert {
            id,
            experts: self.experts,
        })?;
        let record = state
            .bank
            .record(self.layer, id)
            .map_err(|err| self.unserved(&err))?
            .ok_or_else(|| {
                FfnError::Source(format!("layer {}: expert {id} is not resident", self.layer))
            })?;
        let expert = SwiGlu::new(
            self.gate.matrix(record, self.layer)?,
            self.up.matrix(record, self.layer)?,
            self.down.matrix(record, self.layer)?,
            self.hidden,
            self.inter,
            self.limit,
        )?;
        apply(expert);
        Ok(())
    }
}

/// The bank over a checked store with the source of every MoE layer's experts. A loader takes
/// each layer's source from it, to hold in the layer's weights.
#[derive(Debug)]
pub(crate) struct BankedExperts {
    /// Each model layer's source, in layer order: `None` for a layer without routed experts.
    sources: Vec<Option<BankedLayer>>,
}

impl BankedExperts {
    /// Opens the bank over the checked store for the model `config` describes. A store can hold
    /// the layers past the trunk (the NextN layer's experts), which nothing runs here: they get
    /// no source.
    pub(crate) fn open(
        checked: &CheckedExpertStore,
        config: &Glm5Config,
        threads: NonZeroUsize,
    ) -> Result<Self, String> {
        let bank = Arc::new(Bank::open(checked, config, threads)?);
        let mut sources: Vec<Option<BankedLayer>> =
            (0..bank.group_of.len()).map(|_| None).collect();
        for layer in checked.layout.layers() {
            let at = layer.layer() as usize;
            if at >= config.spec().layers() {
                continue;
            }
            if config.spec().ffn(at) != Some(Glm5Ffn::Moe) {
                return Err(format!(
                    "the store holds experts for layer {at}, whose FFN the model does not route"
                ));
            }
            sources[at] = Some(BankedLayer::new(&bank, layer, config)?);
        }
        Ok(Self { sources })
    }

    /// The source of the routed experts of model layer `layer`, for the layer's weights to
    /// hold. Handing a layer out moves its source, so a layer is handed out once; a layer that
    /// has no source is an error.
    pub(crate) fn take(&mut self, layer: usize) -> Result<BankedLayer, String> {
        self.sources
            .get_mut(layer)
            .and_then(Option::take)
            .ok_or_else(|| {
                format!("layer {layer} has no source in this store: the store holds no experts for it, or they were handed out already")
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::StoreLoader;
    use crate::engine::{EngineLoadOptions, ModelLoaderRegistry};
    use crate::glm5_model::tests::{GoldenPrompt, parse_golden_prompts};
    use crate::{GenerateReport, run_generate};
    use fwe_formats::expert_store::{StoreLayout, write_store_file};
    use fwe_glm5_fixture::tiny_glm5_gguf;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// The tiny GGUF and the store packed from it, in a directory of their own.
    struct Fixture {
        dir: tempfile::TempDir,
        gguf: PathBuf,
        store: PathBuf,
    }

    fn fixture() -> Result<Fixture, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny_glm5.gguf");
        std::fs::write(&gguf, tiny_glm5_gguf()?)?;
        let open = ShardedGgufFile::open(&gguf)?;
        let store = dir.path().join("tiny.k3xs");
        write_store_file(&open, &StoreLayout::plan(&open)?, &store)?;
        Ok(Fixture { dir, gguf, store })
    }

    /// `fwe generate` for `tokens` tokens of `prompt`. With `store` the routed experts come
    /// from the expert store, sized by its flags; `speculation` is appended as it stands.
    fn generate(
        fixture: &Fixture,
        prompt: &[u32],
        tokens: usize,
        threads: usize,
        store: Option<&[&str]>,
        speculation: &[&str],
    ) -> Result<GenerateReport, Box<dyn std::error::Error>> {
        let ids = prompt
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let head = [
            fixture.gguf.display().to_string(),
            "--prompt-ids".to_owned(),
            ids,
            "--max-tokens".to_owned(),
            tokens.to_string(),
            "--threads".to_owned(),
            threads.to_string(),
            "--max-seq-len".to_owned(),
            "256".to_owned(),
        ];
        let tail = ["--ignore-eos", "--logits-fnv"].map(str::to_owned);
        let mut args: Vec<String> = head.into_iter().chain(tail).collect();
        args.extend(speculation.iter().map(|flag| (*flag).to_owned()));
        if let Some(bank) = store {
            args.push("--expert-store".to_owned());
            args.push(fixture.store.display().to_string());
            args.extend(bank.iter().map(|flag| (*flag).to_owned()));
        }
        run_generate(&args)
    }

    /// The run `golden.json` holds for a prompt, with no tie anywhere.
    fn holds_golden(report: &GenerateReport, golden: &GoldenPrompt, what: &str) -> TestResult {
        assert_eq!(report.generated_ids, golden.generated, "{what}: token ids");
        let digests: Vec<String> = report
            .logits_fnv
            .iter()
            .map(|hash| format!("{hash:016x}"))
            .collect();
        assert_eq!(digests, golden.logits_fnv, "{what}: per-step logit digests");
        assert_eq!(
            format!(
                "{:016x}",
                report.logits_fnv_chain.ok_or("missing digest chain")?
            ),
            golden.chain,
            "{what}: digest chain"
        );
        assert_eq!(
            (
                report.argmax_ties,
                report.router_ties,
                report.indexer_cut_ties
            ),
            (0, 0, 0),
            "{what}: ties"
        );
        Ok(())
    }

    /// A size of the bank in records a group.
    fn records(n: u32) -> Result<NonZeroU32, String> {
        NonZeroU32::new(n).ok_or_else(|| "a bank holds at least one record".to_owned())
    }

    /// The stats of a run through the store.
    fn stats(report: &GenerateReport) -> Result<ExpertStoreStats, String> {
        report
            .expert_store
            .clone()
            .ok_or_else(|| "the run kept no expert store stats".to_owned())
    }

    /// The MoE layers of the tiny model, each with 16 experts: one group of the bank for each
    /// record size, five over the model.
    const MOE_LAYERS: usize = 42;
    const EXPERTS: u32 = 16;
    /// The store also holds the NextN layer's experts, which no run here reads.
    const STORE_LAYERS: usize = MOE_LAYERS + 1;

    #[test]
    fn a_short_run_through_a_small_bank_equals_the_run_on_the_gguf() -> TestResult {
        let fixture = fixture()?;
        let golden = parse_golden_prompts()?;
        let small = ["--expert-bank-records", "9"];
        let through = generate(&fixture, &golden[0].prompt, 4, 16, Some(&small), &[])?;
        let mut same = through.clone();
        same.expert_store = None;
        assert_eq!(
            same,
            generate(&fixture, &golden[0].prompt, 4, 16, None, &[])?,
            "through the store against the GGUF's tensors"
        );
        // The first four tokens of the golden run, with their five logit digests.
        assert_eq!(through.generated_ids, &golden[0].generated[..4]);
        let digests: Vec<String> = through
            .logits_fnv
            .iter()
            .map(|hash| format!("{hash:016x}"))
            .collect();
        assert_eq!(digests, &golden[0].logits_fnv[..5]);
        // The run went through the bank: nine records a group cannot serve the prompt without
        // giving slots away.
        let stats = stats(&through)?;
        assert_eq!(
            (stats.layers, stats.evictions > 0),
            (MOE_LAYERS, true),
            "{stats:?}"
        );
        Ok(())
    }

    #[test]
    fn a_bank_that_holds_every_expert_gives_the_golden_runs() -> TestResult {
        let fixture = fixture()?;
        let golden = parse_golden_prompts()?;
        // Twice what the store weighs holds every record: a slot is a record rounded up to the
        // page, and a group keeps a slot past its last one.
        let twice_mib =
            (2 * std::fs::metadata(&fixture.store)?.len().div_ceil(1 << 20)).to_string();
        // (threads, how the bank is asked for). By records, 144: more than any group of the tiny
        // model's bank has experts, so every record; and by bytes, twice what the store weighs.
        let every = ["--expert-bank-records", "144"];
        let banks = [
            every.to_vec(),
            vec!["--expert-bank-mib", twice_mib.as_str()],
            every.to_vec(),
        ];
        for ((threads, bank), gp) in [(1_usize, &banks[0]), (16, &banks[1]), (16, &banks[2])]
            .into_iter()
            .zip(&golden)
        {
            let through = generate(&fixture, &gp.prompt, 64, threads, Some(bank), &[])?;
            holds_golden(&through, gp, "through the store, every expert resident")?;
            // The same bytes as the GGUF's own tensors give: every field of the report but the
            // store's.
            let mut same = through.clone();
            same.expert_store = None;
            let own = generate(&fixture, &gp.prompt, 64, threads, None, &[])?;
            assert_eq!(same, own, "through the store against the GGUF's tensors");
            let stats = stats(&through)?;
            assert_eq!(stats.layers, MOE_LAYERS);
            assert_eq!(
                stats.slots.iter().sum::<u32>(),
                EXPERTS * STORE_LAYERS as u32,
                "every record of the store, the NextN layer's included"
            );
            assert_eq!(stats.compared, STORE_LAYERS as u64);
            assert_eq!(stats.evictions, 0, "nothing is ever given away");
            // One run made resident for every MoE layer of the prompt's pass and of each of the
            // 64 decode steps.
            assert_eq!(stats.runs, u64::try_from(MOE_LAYERS * 65)?);
        }
        Ok(())
    }

    #[test]
    fn a_bank_that_holds_half_of_the_experts_gives_the_golden_runs() -> TestResult {
        let fixture = fixture()?;
        let golden = parse_golden_prompts()?;
        let half = ["--expert-bank-records", "72"];
        for (threads, gp) in [(16_usize, &golden[0]), (1, &golden[1]), (16, &golden[2])] {
            let through = generate(&fixture, &gp.prompt, 64, threads, Some(&half), &[])?;
            holds_golden(
                &through,
                gp,
                "through the store, half of the experts resident",
            )?;
            let stats = stats(&through)?;
            assert!(
                stats.slots.iter().all(|slots| (72..16 * 9).contains(slots)),
                "{stats:?}"
            );
            let resident: u32 = stats.slots.iter().sum();
            assert!(
                (EXPERTS * MOE_LAYERS as u32 / 2..EXPERTS * MOE_LAYERS as u32).contains(&resident),
                "{stats:?}"
            );
            assert!(stats.evictions > 0, "{stats:?}");
        }
        Ok(())
    }

    #[test]
    fn a_bank_too_small_for_one_pass_takes_more_runs_and_still_gives_the_golden_runs() -> TestResult
    {
        let fixture = fixture()?;
        let golden = parse_golden_prompts()?;
        let small = ["--expert-bank-records", "9"];
        // The smallest bank that serves a token, one record above what a token selects, under
        // the fork's LFU: all three gold prompts and 64 decode steps, and not one plan refused
        // (a refusal is an error and fails the run), with records read and evicted.
        for (threads, gp) in [(16_usize, &golden[0]), (16, &golden[1]), (1, &golden[2])] {
            let through = generate(&fixture, &gp.prompt, 64, threads, Some(&small), &[])?;
            holds_golden(&through, gp, "through the store, nine records a group")?;
            let stats = stats(&through)?;
            // Nine or ten records in every group: a token's eight fit, one layer's sixteen do not.
            assert!(
                stats.slots.iter().all(|slots| (9..16).contains(slots)),
                "{stats:?}"
            );
            assert!(stats.evictions > 0, "evictions happen: {stats:?}");
            assert!(stats.records_read > 0, "{stats:?}");
            assert_eq!(stats.layers, MOE_LAYERS, "{stats:?}");
        }
        // The same prompt through a bank that holds everything makes one run resident for every
        // MoE layer of its pass; nine records a group take more than one for the layers whose
        // experts the prompt's columns select.
        let short = &golden[0];
        let all = ["--expert-bank-records", "144"];
        let every = stats(&generate(&fixture, &short.prompt, 64, 16, Some(&all), &[])?)?;
        let nine = stats(&generate(
            &fixture,
            &short.prompt,
            64,
            16,
            Some(&small),
            &[],
        )?)?;
        assert_eq!(every.runs, u64::try_from(MOE_LAYERS * 65)?);
        assert!(
            nine.runs >= every.runs + u64::try_from(MOE_LAYERS)?,
            "at least one more run for every MoE layer: {nine:?}"
        );
        assert!(nine.records_read > every.records_read, "{nine:?}");
        Ok(())
    }

    #[test]
    fn speculation_through_the_expert_store_gives_the_golden_run() -> TestResult {
        let fixture = fixture()?;
        let golden = parse_golden_prompts()?;
        let draft = ["--spec-ngram", "1", "--spec-draft-max", "3"];
        let small = ["--expert-bank-records", "9"];
        let through = generate(&fixture, &golden[2].prompt, 64, 4, Some(&small), &draft)?;
        holds_golden(&through, &golden[2], "speculation through the store")?;
        let mut same = through.clone();
        same.expert_store = None;
        let own = generate(&fixture, &golden[2].prompt, 64, 4, None, &draft)?;
        assert_eq!(
            same, own,
            "speculation through the store against the GGUF's tensors"
        );
        // The speculation went through the bank.
        let stats = stats(&through)?;
        assert_eq!(
            (stats.layers, stats.evictions > 0),
            (MOE_LAYERS, true),
            "{stats:?}"
        );
        Ok(())
    }

    #[test]
    fn a_store_that_does_not_hold_this_gguf_is_refused_before_any_loader_runs() -> TestResult {
        use std::path::Path;

        let fixture = fixture()?;
        let mut registry = ModelLoaderRegistry::new();
        registry.register(Box::new(StoreLoader("glm5-next")))?;
        // The loader's own failure says the check passed; a store's refusal comes first.
        let load = |path: &Path| -> Result<String, String> {
            // A size is part of the options; the check never opens the bank, so one record
            // a group is enough here.
            let options = ExpertStoreOptions::new(path.to_owned(), None, Some(records(1)?), false)?;
            Ok(
                match registry.load_path(
                    &fixture.gguf,
                    EngineLoadOptions {
                        threads: 1,
                        max_seq_len: 16,
                        kv_precision: None,
                        gpu_vram_bytes: 0,
                        gpu_backend: None,
                        glm_prefill_policy:
                            fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
                        initial_slots: 1,
                        fpga_cfg: None,
                        use_speculative: false,
                        accel_qsa: true,
                        mmap_release_after_use: false,
                        expert_store: Some(&options),
                        allocator: None,
                    },
                ) {
                    Ok(_) => "loaded".to_owned(),
                    Err(err) => err.to_string(),
                },
            )
        };
        let reached = "synthetic loader invoked".to_owned();
        assert_eq!(load(&fixture.store)?, reached);

        let whole = std::fs::read(&fixture.store)?;
        let refused = |name: &str, bytes: &[u8]| -> Result<String, String> {
            let path = fixture.dir.path().join(name);
            std::fs::write(&path, bytes).map_err(|err| err.to_string())?;
            load(&path)
        };
        // A store cut short.
        let short = &whole[..whole.len() / 2];
        let why = refused("short.k3xs", short)?;
        assert!(
            why.starts_with("`--expert-store") && why != reached,
            "{why}"
        );
        // An index entry that names another layer.
        let mut other = whole.clone();
        other[fwe_formats::expert_store::STORE_ALIGN as usize] ^= 0x02;
        let why = refused("other.k3xs", &other)?;
        assert!(why.contains("does not hold this GGUF"), "{why}");
        // A stale pack: the layout of this GGUF and other bytes. The rule names expert 3 of
        // layer 3 (3 * 2654435761 is 3 modulo the 16 experts), so a change there is refused,
        // naming the layer and the expert.
        let layout = StoreLayout::plan(&ShardedGgufFile::open(&fixture.gguf)?)?;
        let mut stale = whole.clone();
        let named = usize::try_from(layout.record(3, 3)?.offset())?;
        stale[named] ^= 0x01;
        let why = refused("stale.k3xs", &stale)?;
        assert!(why.contains("layer 3 expert 3"), "{why}");
        // The sample sees one record of a layer. A change in another record of the same layer is
        // not seen at load, and the loader runs: the whole store is proved by `fwe verify-store`.
        let mut unseen = whole.clone();
        let at = usize::try_from(layout.record(3, 2)?.offset())?;
        unseen[at] ^= 0x01;
        assert_eq!(refused("unseen.k3xs", &unseen)?, reached);
        // A GGUF without routed experts a store can carry is refused for its own reason, before
        // the store is compared with anything.
        let qwen = fixture.dir.path().join("tiny_qwen35.gguf");
        crate::gguf_model::tests::write_tiny_qwen35_gguf(&qwen)?;
        let mut other = ModelLoaderRegistry::new();
        other.register(Box::new(StoreLoader("qwen35")))?;
        let options =
            ExpertStoreOptions::new(fixture.store.clone(), None, Some(records(9)?), false)?;
        let why = match other.load_path(
            &qwen,
            EngineLoadOptions {
                threads: 1,
                max_seq_len: 16,
                kv_precision: None,
                gpu_vram_bytes: 0,
                gpu_backend: None,
                glm_prefill_policy: fwe_runtime::glm5_ieee_ref::Glm5GpuPrefillPolicy::default(),
                initial_slots: 1,
                fpga_cfg: None,
                use_speculative: false,
                accel_qsa: true,
                mmap_release_after_use: false,
                expert_store: Some(&options),
                allocator: None,
            },
        ) {
            Ok(_) => "loaded".to_owned(),
            Err(err) => err.to_string(),
        };
        assert!(
            why.starts_with("this GGUF's routed experts cannot go into a store: "),
            "{why}"
        );
        Ok(())
    }

    /// The banked experts of the tiny model over a bank of nine records a group, and the
    /// directory that keeps their files.
    fn banked() -> Result<(tempfile::TempDir, BankedExperts), Box<dyn std::error::Error>> {
        let Fixture { dir, gguf, store } = fixture()?;
        let open = ShardedGgufFile::open(&gguf)?;
        let config = open.extract_glm5_config()?;
        let options = ExpertStoreOptions::new(store, None, Some(records(9)?), false)?;
        let banked = BankedExperts::open(&check(&options, &open)?, &config, NonZeroUsize::MIN)?;
        Ok((dir, banked))
    }

    fn reasons(asked: Vec<Option<FfnError>>) -> Vec<String> {
        asked
            .into_iter()
            .map(|asked| match asked {
                Some(FfnError::Source(why)) => why,
                other => format!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn asking_the_bank_for_its_experts_while_a_layer_hands_one_out_is_an_error_and_not_a_wait()
    -> TestResult {
        let (_dir, mut banked) = banked()?;
        let source = banked.take(3)?;
        let other = banked.take(4)?;
        let column = [0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(source.retain(&column, column.len(), 0)?, 1);
        // From inside the expert it is handing out, the bank is asked again: for the same
        // layer, for another, and for a run of columns. Each ask fails at once with the one
        // reason that is true, and the expert it was handing out is still applied.
        let mut asked = Vec::new();
        let handed = source.expert(0, &mut |_expert| {
            asked.push(source.expert(1, &mut |_| true).err());
            asked.push(source.retain(&column, column.len(), 0).err());
            asked.push(other.expert(1, &mut |_| true).err());
            true
        });
        assert_eq!(handed, Ok(()));
        assert_eq!(reasons(asked), [HELD, HELD, HELD]);
        // Outside it, both layers answer again.
        assert_eq!(source.expert(1, &mut |_| true), Ok(()));
        assert_eq!(other.retain(&column, column.len(), 0)?, 1);
        Ok(())
    }

    #[test]
    fn a_panic_inside_a_hand_out_poisons_the_bank_and_the_next_ask_names_it() -> TestResult {
        let (_dir, mut banked) = banked()?;
        let source = banked.take(3)?;
        let column = [0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(source.retain(&column, column.len(), 0)?, 1);
        // The closure panics while the layer holds the bank. The panic is caught here, and its
        // message is printed by the test thread all the same.
        let empty: Vec<u8> = Vec::new();
        let panicking = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            source.expert(0, &mut |_| {
                let _ = empty[0];
                true
            })
        }));
        assert!(panicking.is_err());
        // The next asks name the panic, not an expert being handed out.
        let why = source.expert(0, &mut |_| true).err();
        assert_eq!(why, Some(FfnError::Source(POISONED.to_owned())));
        let why = source.retain(&column, column.len(), 0).err();
        assert_eq!(why, Some(FfnError::Source(POISONED.to_owned())));
        Ok(())
    }

    /// The tiny GGUF with the gate of layer 5's experts declared as 128 rows of 512 instead of
    /// 256 of 256: as many bytes, since the type's block divides 512, and another shape. The
    /// mapped path refuses it; the store's path has to refuse it too, or it would serve bytes
    /// that are laid out another way.
    fn gguf_with_another_expert_shape(path: &std::path::Path) -> TestResult {
        let mut bytes = tiny_glm5_gguf()?;
        let name = b"blk.5.ffn_gate_exps.weight";
        let at: Vec<usize> = bytes
            .windows(name.len())
            .enumerate()
            .filter(|&(_, window)| window == name)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(at.len(), 1, "the tensor's name is written once");
        // Past the name and the count of dimensions lie the three dimensions.
        let dims = at[0] + name.len() + 4;
        let was: Vec<u64> = bytes[dims..dims + 24]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|eight| u64::from_le_bytes(*eight))
            .collect();
        assert_eq!(was, [256, 256, 16]);
        bytes[dims..dims + 8].copy_from_slice(&512_u64.to_le_bytes());
        bytes[dims + 8..dims + 16].copy_from_slice(&128_u64.to_le_bytes());
        std::fs::write(path, bytes)?;
        Ok(())
    }

    #[test]
    fn a_gguf_whose_expert_tensors_have_another_shape_is_refused_through_the_store_as_well()
    -> TestResult {
        let fixture = fixture()?;
        let other = fixture.dir.path().join("another_shape.gguf");
        gguf_with_another_expert_shape(&other)?;
        let expected = "shape mismatch for GLM-5.3-Flash tensor `blk.5.ffn_gate_exps.weight`";
        let head = [
            other.display().to_string(),
            "--prompt-ids".to_owned(),
            "7 104 201 298 395".to_owned(),
            "--max-tokens".to_owned(),
            "1".to_owned(),
        ];
        for bank in [None, Some(["--expert-bank-records", "144"])] {
            let mut args: Vec<String> = head.to_vec();
            if let Some(bank) = bank {
                args.push("--expert-store".to_owned());
                args.push(fixture.store.display().to_string());
                args.extend(bank.map(str::to_owned));
            }
            let why = run_generate(&args).map_err(|err| err.to_string());
            assert!(
                matches!(&why, Err(why) if why.contains(expected)),
                "{why:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_forks_policy_is_the_default_and_lru_is_asked_for_by_name() -> TestResult {
        let store = PathBuf::from("never-opened.k3xs");
        let policy = |lru| {
            ExpertStoreOptions::new(store.clone(), None, Some(records(9)?), lru)
                .map(|options| options.policy())
        };
        assert_eq!(
            policy(false)?,
            EvictionPolicy::Lfu {
                half_life: NonZeroU32::new(262_144).ok_or("the fork's half-life")?
            }
        );
        assert_eq!(policy(true)?, EvictionPolicy::Lru { second_chance: 0 });
        Ok(())
    }

    #[test]
    fn a_bank_asked_to_use_lru_still_gives_the_golden_run() -> TestResult {
        let fixture = fixture()?;
        let golden = parse_golden_prompts()?;
        let lru = ["--expert-bank-records", "9", "--expert-bank-lru"];
        let through = generate(&fixture, &golden[0].prompt, 64, 16, Some(&lru), &[])?;
        holds_golden(
            &through,
            &golden[0],
            "through the store, LRU, nine records a group",
        )?;
        let stats = stats(&through)?;
        assert!(stats.evictions > 0, "{stats:?}");
        Ok(())
    }

    #[test]
    fn a_bank_too_small_to_serve_a_token_and_misgiven_sizes_are_refused() -> TestResult {
        let fixture = fixture()?;
        let prompt = [7, 104, 201, 298, 395];
        let refused = |bank: &[&str]| -> Result<String, String> {
            Ok(match generate(&fixture, &prompt, 64, 16, Some(bank), &[]) {
                Ok(report) => format!("loaded: {:?}", report.expert_store),
                Err(err) => err.to_string(),
            })
        };
        for records in ["1", "4", "7"] {
            let why = refused(&["--expert-bank-records", records])?;
            assert!(
                why.contains("fewer than the 8 records a token selects"),
                "{records} records: {why}"
            );
        }
        // The size is never implied: a bank can be as large as the model's experts.
        let why = refused(&[])?;
        assert!(
            why.contains("`--expert-store` needs the size of its bank: `--expert-bank-mib N` or `--expert-bank-records N`")
                && why.contains("usage: fwe generate"),
            "{why}"
        );
        let why = refused(&["--expert-bank-records", "8", "--expert-bank-mib", "1"])?;
        assert!(why.contains("each size the bank"), "{why}");
        let bare = |bank: &[&str]| -> Result<String, String> {
            let mut args = vec![
                fixture.gguf.display().to_string(),
                "--prompt-ids".to_owned(),
                "7 104 201 298 395".to_owned(),
            ];
            args.extend(bank.iter().map(|flag| (*flag).to_owned()));
            Ok(match run_generate(&args) {
                Ok(_) => "loaded".to_owned(),
                Err(err) => err.to_string(),
            })
        };
        for bank in [
            &["--expert-bank-records", "8"][..],
            &["--expert-bank-mib", "8"],
            &["--expert-bank-lru"],
        ] {
            let why = bare(bank)?;
            assert!(
                why.contains("the bank of `--expert-store`"),
                "{bank:?}: {why}"
            );
        }
        Ok(())
    }
}
