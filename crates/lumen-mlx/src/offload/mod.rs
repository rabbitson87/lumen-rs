//! SSD expert offload: keep a fixed number of a MoE layer's experts resident in
//! GPU-visible slots and stream the rest from disk (task 023).
//!
//! The pieces build on each other:
//!
//! * [`expert_store`] — where each routed expert's bytes live in the original
//!   safetensors shards (no repacking, no extra disk).
//! * [`io`] — a thread pool that reads those byte ranges in parallel into
//!   private aligned buffers and copies them into slot memory.
//! * [`expert_bank`] — the four pieces joined: `begin_acquire(layer, experts)` makes
//!   experts resident and returns slot numbers for the gather.
//! * [`slot_pool`] — stacked tensors whose slots the CPU can overwrite in place.
//! * [`slot_map`] — which `(layer, expert)` lives in which slot: pins, the free list and the
//!   plan → load → commit protocol.
//! * [`slot_policy`] — which resident expert goes when the pool is full: CLOCK, or the
//!   alternatives a trace replay found better (`LUMEN_MOE_EVICTION`).
//! * [`trace`] — opt-in recording of every layer call's expert ids (`LUMEN_MOE_TRACE`).
//!
//! [`MoeOffload`] is what the model holds: every MoE layer calls
//! [`MoeOffload::route`] between computing its routing and gathering. Flash-Next then hands
//! [`MoeOffload::predicted`] the next layer's ranking (`LUMEN_MOE_READ_AHEAD`, on by default),
//! and the experts that ranking put first are read while this layer computes.

pub(crate) mod expert_bank;
pub(crate) mod expert_store;
pub(crate) mod io;
pub mod lowbit;
pub(crate) mod pack;
pub(crate) mod slot_map;
pub(crate) mod slot_policy;
pub(crate) mod slot_pool;
#[cfg(test)]
pub(crate) mod slot_replay;
pub(crate) mod trace;

#[cfg(test)]
mod exactness_tests;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::Array;

pub(crate) use expert_bank::{Acquired, Acquiring, ExpertBank, RegionLoad, STAGING_REGIONS};
pub(crate) use expert_store::MTP_LAYER;
pub(crate) use expert_store::read_header;
pub(crate) use io::{IoMode, IoPool, ReadJob};
pub(crate) use pack::PackMode;

use crate::handoff::Handoff;
use crate::queue_hold::QueueHold;

lumen_flags::flag! {
    /// Keep the GPU busy while a decode step's missing experts are read from the SSD: as soon as
    /// the routing is known, submit the routed experts the pool already holds (and the shared
    /// expert), and gather the missing ones once their reads land. Each expert's output is the
    /// same per-row `gather_qmm` kernel over the same bytes either way, and the outputs are put
    /// back in the routing's order before today's score-weighted sum, so the output is
    /// bit-identical (`offload::exactness_tests`). Only calls of up to four rows that both hit
    /// and miss, with reads expected to take at least 0.5 ms; everything else (prefill, staging,
    /// `LUMEN_QWEN4_BUILD_AHEAD`) is unchanged. Measured on the real checkpoint (M3 Max, N=5,
    /// identical text): +4.0% at a 4.2 GB pool and +4.6% at 15 GB on this 6.5 GB/s SSD, -0.8%
    /// (noise) at 6.7 GB, and only +1.3% to +2.4% with reads paced to 3 or 1.5 GB/s, where the
    /// read is 5-10 ms and the hidden GPU work 0.1-0.2 ms per layer call. Kept opt-in. A
    /// one-row Qwen4 decode step does not reach it while `LUMEN_QWEN4_BUILD_AHEAD` (on by
    /// default) takes that step through its own pipelined order; set that to `0` to use this.
    pub(crate) overlap {
        env: "LUMEN_MOE_OVERLAP",
        default: false,
        kind: Optimization,
    }
}

lumen_flags::flag! {
    /// Read the next layer's likely experts into the pool while the GPU works. After each layer
    /// call of a decode step or a speculative verify, the next layer's gate is asked about this
    /// layer's streams, mixed the way the next layer mixes its MoE input (the ranking is computed
    /// with the routing it follows), and those of its 8 best-ranked experts per row that are not
    /// resident, 8 at most, are queued to be read into slots, one after the other, behind every
    /// read a layer call waits for. The next layer call waits only for the guesses it asks for:
    /// those not started yet move to the front, and the wrong ones are dropped unread or, once
    /// started, left to finish behind the call. Only which experts are resident when changes,
    /// never the output (with `LUMEN_QWEN4_MTP`, the draft governor picks rounds
    /// by measured speed, so a faster step changes which rounds run; the text is the same, since a
    /// verify pass computes what the decode steps it stands in for would). Only Flash-Next
    /// (`qwen4_exp`) asks; other models are
    /// unaffected. Against no read ahead, measured on the 125B checkpoint while a call still waited
    /// for every guess (M3 Max, server, ABBA, warm tok/s, pools exact): at 15 GB, +14.6% plain,
    /// +17.3% with drafts, +7.1% on the `3,64,top` copy, +18.5% on the copy with drafts; at 6.7 GB,
    /// +10.7%, +13.8%, +14.2%, +15.9%. Waiting only for the right ones added, on Qwen4 35B-A3B,
    /// +13% at 4.6 GB, +10% at 8 GB, and +33% at 4 GB with the SSD held to 3 GB/s.
    pub(crate) read_ahead {
        env: "LUMEN_MOE_READ_AHEAD",
        default: true,
        kind: Optimization,
    }
}

/// How deep into each row's ranking a read ahead looks, and how many experts it queues at most per
/// layer call: as many as a row of Qwen4 35B-A3B routes to (Flash-Next routes to ten). The queue
/// is what limits the reading: guesses are read best first while the layer before computes, and
/// what has not started by then is dropped.
/// The rank alone decides. A chance learned per layer from the gate's scores while serving was
/// built and measured on Qwen4 35B-A3B (M3 Max, server, rules switched prompt by prompt): reading
/// what is at least 15% or 20% likely is within noise of this at 4.6 GB, 8 GB, and 4 GB with the
/// SSD held to 3 GB/s (-1.7% to +0.6%, standard errors 0.8 to 2.9).
const READ_AHEAD: usize = 8;

/// What a layer's gate ranks highest for the streams before the previous layer's experts: what
/// a read ahead and the routing trace know about a layer call before it happens. Built by the
/// model and submitted with the routing it follows.
pub(crate) struct Prediction {
    /// The MoE layer the ranking is for.
    pub layer: u16,
    /// `moe_ranked`, flattened: every row's `per_row` experts, best last.
    pub ranked: Array,
    pub per_row: usize,
    pub wanted: Wanted,
}

/// What a prediction is for: decided where the step is built, as the flags stand there.
#[derive(Clone, Copy)]
pub(crate) struct Wanted {
    /// Read the best of them ahead ([`read_ahead`]).
    read: bool,
    /// Record them in the routing trace.
    record: bool,
}

/// The experts a ranking of `per_row` per row names, best first: every row's best, then every
/// row's second, and so on to rank `top`, each expert once. One row is its ranking reversed.
fn best_first(ids: &[u32], per_row: usize, top: usize) -> Result<Vec<u16>> {
    let per_row = per_row.max(1);
    let rows = ids.len() / per_row;
    let mut out: Vec<u16> = Vec::with_capacity(rows * top.min(per_row));
    for rank in 0..top.min(per_row) {
        for row in 0..rows {
            let id = ids[row * per_row + per_row - 1 - rank];
            let e = u16::try_from(id)
                .map_err(|_| anyhow!("offload: predicted expert {id} out of range"))?;
            if !out.contains(&e) {
                out.push(e);
            }
        }
    }
    Ok(out)
}

/// One layer call of a decode step whose graph is built and submitted before the call is routed,
/// for [`MoeOffload::route_queued`] on another thread.
pub(crate) struct QueuedCall {
    pub layer: u16,
    /// The flattened `[.., k]` expert ids, submitted.
    pub flat: Array,
    pub k: usize,
    /// What the layer's gather reads ([`MoeOffload::routed_ahead`]).
    pub slots: Arc<SlotIndices>,
    pub predicted: Option<Prediction>,
    /// Holds the gather, and everything after it, back.
    pub hold: QueueHold,
}

/// How long [`await_awake`] looks before it leaves the wait to `eval`, which sleeps. A layer's
/// segment takes about 0.3 ms; what takes this long is waiting for something else.
const AWAKE_FOR: std::time::Duration = std::time::Duration::from_millis(4);

/// Wait for a submitted `array` without sleeping: waking a thread takes about 20 us, forty times
/// a token. An error of the GPU's goes unnoticed here: MLX keeps it, and raises it from the
/// step's next submission or its final `eval`.
fn await_awake(array: &Array) {
    let started = std::time::Instant::now();
    let mut there = false;
    while !there && started.elapsed() < AWAKE_FOR {
        // SAFETY: a live array, owned by this thread, and a valid out pointer.
        if unsafe { mlx_sys::_mlx_array_is_available(&mut there, array.as_ptr()) } != 0 {
            return;
        }
        std::hint::spin_loop();
    }
}

/// One expert being read ahead: planned into a slot (pinned and reserved, so nothing reads it or
/// takes it) with its reads queued or running. Each expert is an acquire of its own, so a layer
/// call can wait for the guesses it asks for and for no other.
struct Ahead {
    acquiring: Acquiring,
    layer: u16,
    expert: u16,
}

/// An overlapped call runs one more GPU submission and gathers in two parts, which costs a few
/// tens of microseconds; reads expected to take less than this are not worth splitting for.
const OVERLAP_MIN_READ_US: u64 = 500;

/// [`OVERLAP_MIN_READ_US`] in ns, unless a test lowered it for its thread.
fn overlap_min_read_ns() -> u64 {
    #[cfg(test)]
    if let Some(ns) = test_overlap::MIN_READ_NS.with(std::cell::Cell::get) {
        return ns;
    }
    OVERLAP_MIN_READ_US * 1_000
}

/// The tiny replica's experts are a few KB, read in microseconds, so no call of it would reach
/// [`OVERLAP_MIN_READ_US`]: tests that want the overlapped path exercised lower the bar.
#[cfg(test)]
pub(crate) mod test_overlap {
    use std::cell::Cell;

    thread_local! {
        pub(super) static MIN_READ_NS: Cell<Option<u64>> = const { Cell::new(None) };
    }

    /// Run `f` with every read long enough to overlap (on this thread), restoring on unwind.
    pub(crate) fn with_any_read<R>(f: impl FnOnce() -> R) -> R {
        struct Reset(Option<u64>);
        impl Drop for Reset {
            fn drop(&mut self) {
                MIN_READ_NS.with(|c| c.set(self.0));
            }
        }
        let _reset = Reset(MIN_READ_NS.with(Cell::get));
        MIN_READ_NS.with(|c| c.set(Some(0)));
        f()
    }
}

/// Reader threads per bank. Four saturate the SSD for reads of 1 MB and up, but an
/// expert is 6-9 ranges of 50 KB to 900 KB and a layer call misses several experts, so
/// the queue depth decides the speed. Flash-Next at a 6.7 GB pool (about 40 reads per
/// layer call): 8 / 16 / 32 / 48 / 64 lanes decode at 4.78 / 5.24 / 5.68 / 5.73 / 5.86
/// tok/s. The 35B (about 14 reads per call) is indifferent, so 32 costs nothing there.
const DEFAULT_LANES: usize = 32;

/// Most reader threads a bank accepts: past this a typo, not a tuning choice.
const MAX_LANES: usize = 64;

/// How the expert bytes are read: the knobs that only change speed, never the
/// output.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IoTuning {
    pub lanes: usize,
    pub mode: IoMode,
    /// Whether the contiguous expert pack is used (and built when missing).
    pub pack: PackMode,
    /// Serve the draft head's routed experts (`mtp.safetensors`) from the pool too.
    pub mtp_experts: bool,
}

impl Default for IoTuning {
    fn default() -> Self {
        Self {
            lanes: DEFAULT_LANES,
            mode: IoMode::Auto,
            pack: PackMode::Auto,
            mtp_experts: false,
        }
    }
}

impl IoTuning {
    /// `LUMEN_MOE_IO_LANES` (1..=64 reader threads), `LUMEN_MOE_IO_MODE`
    /// (`direct` bypasses the page cache, `buffered` uses it, `auto` picks by the
    /// free memory and is the default) and `LUMEN_MOE_PACK` (`auto` uses an expert pack
    /// when one is there, `off` never does, `build` makes one first; see [`pack`]). Unset keeps the
    /// default; anything unparsable is an error, since a typo that silently fell
    /// back would make an A/B run measure the default twice.
    pub(crate) fn from_env() -> Result<Self> {
        Self::parse(
            std::env::var("LUMEN_MOE_IO_LANES").ok().as_deref(),
            std::env::var("LUMEN_MOE_IO_MODE").ok().as_deref(),
        )
        .and_then(|mut t| {
            t.pack = PackMode::from_env()?;
            Ok(t)
        })
    }

    fn parse(lanes: Option<&str>, mode: Option<&str>) -> Result<Self> {
        let mut tuning = Self::default();
        if let Some(raw) = lanes.map(str::trim).filter(|r| !r.is_empty()) {
            tuning.lanes = raw
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=MAX_LANES).contains(n))
                .ok_or_else(|| {
                    anyhow!("LUMEN_MOE_IO_LANES={raw:?} is not a number from 1 to {MAX_LANES}")
                })?;
        }
        if let Some(raw) = mode {
            tuning.mode = match raw.trim().to_ascii_lowercase().as_str() {
                "" | "auto" => IoMode::Auto,
                "direct" => IoMode::Direct,
                "buffered" => IoMode::Buffered,
                other => bail!("LUMEN_MOE_IO_MODE={other:?} is not `auto`, `direct` or `buffered`"),
            };
        }
        Ok(tuning)
    }
}

/// How many slots a pool of `budget_bytes` has, never fewer than one staging region plus one
/// layer's worth beside it: a call that touches most of a layer's experts but not enough to take
/// the staging path must still fit, and below `MIN_SLOTS` not even decode does. A pool with room
/// for a second region (three layers' worth) gets it, and with it prefetching of the next layer.
fn pool_slot_count(budget_bytes: u64, per_expert: u64, total: usize, widest_layer: usize) -> usize {
    let floor = (2 * widest_layer).max(MIN_SLOTS).min(total);
    ((budget_bytes / per_expert.max(1)) as usize).clamp(floor, total)
}

#[cfg(test)]
mod slot_count_tests {
    use super::*;

    #[test]
    fn the_budget_decides_between_the_floor_and_the_whole_model() {
        // 100 bytes per expert, 40 layers x 256 experts.
        assert_eq!(pool_slot_count(1_000_000, 100, 10_240, 256), 10_000);
        assert_eq!(
            pool_slot_count(u64::MAX, 100, 10_240, 256),
            10_240,
            "capped at every expert"
        );
    }

    #[test]
    fn a_tiny_budget_still_holds_a_staging_region_and_a_layer() {
        assert_eq!(pool_slot_count(0, 100, 10_240, 256), 512);
        assert_eq!(pool_slot_count(5_000, 100, 10_240, 256), 512);
    }

    #[test]
    fn a_second_region_needs_three_layers_of_slots() {
        use super::expert_bank::{STAGING_REGIONS, regions_for};
        assert_eq!(regions_for(512, 256), 1);
        assert_eq!(regions_for(767, 256), 1);
        assert_eq!(regions_for(768, 256), STAGING_REGIONS);
    }

    #[test]
    fn a_tiny_model_is_not_padded_past_its_experts() {
        assert_eq!(pool_slot_count(0, 100, 8, 8), 8);
        assert_eq!(pool_slot_count(0, 100, 0, 0), 0);
    }
}

#[cfg(test)]
mod tuning_tests {
    use super::*;

    #[test]
    fn unset_or_empty_keeps_the_defaults() {
        for (lanes, mode) in [(None, None), (Some(""), Some("")), (Some("  "), Some(" "))] {
            let t = IoTuning::parse(lanes, mode).unwrap();
            assert_eq!((t.lanes, t.mode), (DEFAULT_LANES, IoMode::Auto));
        }
    }

    #[test]
    fn valid_values_are_taken_and_junk_is_an_error() {
        let t = IoTuning::parse(Some(" 16 "), Some("Buffered")).unwrap();
        assert_eq!((t.lanes, t.mode), (16, IoMode::Buffered));
        for bad in ["0", "65", "-1", "many", "8.5"] {
            assert!(IoTuning::parse(Some(bad), None).is_err(), "lanes {bad:?}");
        }
        assert!(IoTuning::parse(None, Some("mmap")).is_err());
        assert_eq!(
            IoTuning::parse(None, Some("Direct")).unwrap().mode,
            IoMode::Direct
        );
    }
}

/// Build the contiguous expert pack of the checkpoint in `dir` (68 GB for Flash-Next), or
/// report that a usable one is already there. For `lumen-server --pack-experts`.
pub fn build_expert_pack(dir: &Path) -> Result<std::path::PathBuf> {
    let source = expert_store::ExpertStore::open(dir)?;
    if pack::open_pack(dir, &source)?.is_some() {
        return Ok(pack::pack_path(dir));
    }
    let started = std::time::Instant::now();
    let path = pack::build(dir, &source, |done, total| {
        eprintln!("[offload] expert pack: layer {done} of {total}");
    })?;
    eprintln!(
        "[offload] expert pack ready in {:.0} s: {}",
        started.elapsed().as_secs_f64(),
        path.display()
    );
    Ok(path)
}

/// Does the low-bit copy `spec` of the checkpoint in `dir` hold the draft head's experts?
pub(crate) fn lowbit_holds_head(dir: &Path, spec: lowbit::LowbitSpec) -> Result<bool> {
    pack::lowbit_holds_head(dir, spec)
}

/// Build the low-bit copy `spec` of the checkpoint in `dir`, whose experts are `src_bits` bits.
pub fn build_lowbit_pack(
    dir: &Path,
    src_bits: u32,
    spec: lowbit::LowbitSpec,
) -> Result<std::path::PathBuf> {
    let source = expert_store::ExpertStore::open(dir)?;
    let started = std::time::Instant::now();
    let (path, fidelity) = pack::build_lowbit(dir, &source, src_bits, spec, |done, total| {
        eprintln!("[offload] low-bit pack: layer {done} of {total}");
    })?;
    eprintln!(
        "[offload] low-bit pack ready in {:.0} s: {}",
        started.elapsed().as_secs_f64(),
        path.display()
    );
    for (name, f) in &fidelity {
        eprintln!("[offload] {name}: {:.2} dB", f.snr_db());
    }
    // A copy that does not read back is not a copy.
    let head = dir.join("mtp.safetensors").is_file();
    let copy = pack::open_lowbit(dir, &source, spec, head)?
        .ok_or_else(|| anyhow::anyhow!("{} did not read back", path.display()))?;
    eprintln!(
        "[offload] {:.2} MB per expert, {:.2} of the source",
        copy.expert_bytes() as f64 / 1e6,
        copy.expert_bytes() as f64 / source.expert_bytes() as f64,
    );
    Ok(path)
}

/// [`build_lowbit_pack`], unless the copy is there and reads back for these shards (and for the
/// draft head, when the checkpoint has one). A copy that does not is built again.
pub(crate) fn ensure_lowbit_pack(
    dir: &Path,
    src_bits: u32,
    spec: lowbit::LowbitSpec,
) -> Result<std::path::PathBuf> {
    let source = expert_store::ExpertStore::open(dir)?;
    let head = dir.join("mtp.safetensors").is_file();
    match pack::open_lowbit(dir, &source, spec, head) {
        Ok(Some(_)) => {
            let path = pack::lowbit_path(dir, spec);
            eprintln!("[offload] low-bit pack already built: {}", path.display());
            return Ok(path);
        }
        Ok(None) => {}
        Err(e) => eprintln!("[offload] building the low-bit pack again: {e:#}"),
    }
    build_lowbit_pack(dir, src_bits, spec)
}

/// Fewest slots a bank is built with: enough for a decode step of a few
/// sequences (each routes 8-10 experts per layer) with room to spare.
const MIN_SLOTS: usize = 16;

/// What one routed MoE layer call gets back: the routing expressed in slots,
/// and handles to the pool arrays the gather must run over.
pub(crate) struct Routed {
    /// The routing's expert ids with every id replaced by its slot, same shape.
    pub slot_inds: Array,
    /// Pool arrays by role (`gate_proj.weight`, ...); cheap handle clones.
    arrays: Vec<(String, Array)>,
}

impl Routed {
    pub(crate) fn array(&self, role: &str) -> Option<&Array> {
        self.arrays.iter().find(|(r, _)| r == role).map(|(_, a)| a)
    }
}

/// What [`MoeOffload::route_overlapping`] returns.
pub(crate) enum Routing {
    /// As [`MoeOffload::route`]: every expert resident by now, gather over `slot_inds`.
    Whole(Routed),
    /// The call's reads overlapped with the resident experts' work.
    Split(Split),
}

/// An overlapped layer call, once its reads have landed. The routed entries (row, top-k
/// position) are in two parts: the resident ones, whose work the caller built while the reads
/// ran and which is running on the GPU, and the missing ones, to gather now.
pub(crate) struct Split {
    /// What the caller's `resident` closure built, in its order, already submitted.
    pub resident_out: Vec<Array>,
    /// The missing entries' slots (`slot_inds`, `[n]`) and the pool arrays to gather over.
    pub missing: Routed,
    /// Row of the call's input (flattened over batch and sequence) of each missing entry.
    pub missing_rows: Array,
    /// For every routed entry in the routing's order, its index among the resident entries
    /// followed by the missing ones: `take(concat(resident, missing), order)` restores the order.
    pub order: Array,
}

/// The work a caller hands [`MoeOffload::route_overlapping`]: given the resident entries (their
/// slots as a `Routed`, and their rows), build (lazily, without evaluating) the GPU work to run
/// while the reads do. The offload submits it and keeps the slots pinned until it is done.
pub(crate) type ResidentWork<'a> = dyn FnMut(&Routed, &Array) -> Result<Vec<Array>> + 'a;

/// A layer call's slots, pinned until the GPU work that reads them is known to be done.
struct Pinned {
    acquired: Acquired,
    /// Work an overlapped call submitted while its reads ran. Its result feeds the next routing,
    /// so that readback completes it too; holding it makes the release wait for it explicitly,
    /// including on the error paths where no readback follows. The plain path has none: its
    /// gather is submitted with the next routing, whose readback completes it.
    ///
    /// A handoff, because the call that releases the pins may run on another thread than the one
    /// that took them. Whoever takes them out of [`MoeOffload::pending`] owns the arrays and only
    /// waits for them.
    gpu: Handoff<Vec<Array>>,
}

impl Pinned {
    fn release(self, bank: &mut ExpertBank) {
        wait_for(self.gpu.get());
        bank.release(self.acquired);
    }
}

/// Block until `arrays` are computed (or evaluate them, if they never were submitted). Errors are
/// ignored: a failed evaluation leaves nothing running, which is all a caller about to unpin needs.
fn wait_for(arrays: &[Array]) {
    for a in arrays {
        let _ = a.eval();
    }
}

/// The routed entries of a call split by whether their expert was resident: slots and rows of
/// each part, and where every entry of the routing lands in `resident ++ missing`.
#[derive(Debug, PartialEq, Eq)]
struct Parts {
    resident_slots: Vec<u32>,
    resident_rows: Vec<u32>,
    missing_slots: Vec<u32>,
    missing_rows: Vec<u32>,
    order: Vec<u32>,
}

/// Split the call's entries (`ids`, `k` per row) into resident and missing ones, each part in the
/// routing's order. `slots` and `missing` are per distinct expert (`index_of`).
fn split_entries(
    ids: &[u32],
    k: usize,
    index_of: &HashMap<u32, usize>,
    slots: &[usize],
    missing: &[bool],
) -> Parts {
    let n_resident = ids.iter().filter(|id| !missing[index_of[id]]).count() as u32;
    let mut p = Parts {
        resident_slots: Vec::with_capacity(n_resident as usize),
        resident_rows: Vec::with_capacity(n_resident as usize),
        missing_slots: Vec::with_capacity(ids.len() - n_resident as usize),
        missing_rows: Vec::with_capacity(ids.len() - n_resident as usize),
        order: Vec::with_capacity(ids.len()),
    };
    for (i, id) in ids.iter().enumerate() {
        let d = index_of[id];
        let (slot, row) = (slots[d] as u32, (i / k) as u32);
        if missing[d] {
            p.order.push(n_resident + p.missing_slots.len() as u32);
            p.missing_slots.push(slot);
            p.missing_rows.push(row);
        } else {
            p.order.push(p.resident_slots.len() as u32);
            p.resident_slots.push(slot);
            p.resident_rows.push(row);
        }
    }
    p
}

/// Whether a pool-path call overlaps its reads with resident work: a decode-sized call (the sizes
/// whose split is proven bit-identical) that both hits and misses, whose reads are expected to
/// take at least `min_read_ns` (`ns_per_expert` 0: no estimate yet, so yes).
fn overlaps(
    rows: usize,
    hits: usize,
    misses: usize,
    ns_per_expert: u64,
    min_read_ns: u64,
) -> Decision {
    if rows > trace::DECODE_ROWS as usize || hits == 0 || misses == 0 {
        Decision::Plain
    } else if ns_per_expert > 0 && misses as u64 * ns_per_expert < min_read_ns {
        Decision::Short
    } else {
        Decision::Overlap
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decision {
    Plain,
    /// Would overlap, but the reads are expected to be too short to be worth it.
    Short,
    Overlap,
}

/// A checkpoint's routed experts, served from a slot pool instead of RAM.
///
/// Held by the model; every MoE layer calls [`Self::route`] between computing
/// its routing and gathering. See the module docs for how the pieces fit.
pub(crate) struct MoeOffload {
    /// `LUMEN_MOE_READ_AHEAD`: the guesses in flight, for the next layer call to settle. First, so
    /// dropping the offload waits for their reads before the pool they write into goes.
    ahead: Mutex<Vec<Ahead>>,
    bank: Mutex<ExpertBank>,
    /// The slots of the previous layer call, still pinned: that call's gather
    /// is only known to be finished once the next routing readback returns (and
    /// whatever it submitted itself, once that has been waited for; see [`Pinned`]).
    pending: Mutex<Option<Pinned>>,
    /// How long reading one missing expert takes here, in ns (a moving average over the calls
    /// that read; 0 until one has): how `LUMEN_MOE_OVERLAP` tells a long read from a short one,
    /// on this machine's SSD or under `LUMEN_MOE_IO_THROTTLE_GBPS`.
    read_ns_per_expert: AtomicU64,
    /// Which layer each staging region holds (or is being loaded with), and the load in flight.
    staging: Mutex<Staging>,
    /// Where the layer calls spend their time, to log now and then.
    timing: Mutex<Timing>,
    /// Bytes one expert occupies, to turn loaded experts into MB.
    expert_bytes: u64,
    /// Set while a prefill feeds several chunks through one layer before moving to the next:
    /// every call then takes the staging path, whatever share of the experts it routes to,
    /// because the layer is already (or about to be) in a region and the next chunk wants it.
    bulk_hint: AtomicBool,
    /// `LUMEN_MOE_TRACE`: records what every layer call asked for. `None` costs a check per call.
    trace: Option<trace::RouteTrace>,
    /// The slot-index arrays of graphs built before their routing is known, by layer and size.
    slots: Mutex<HashMap<(u16, usize), Arc<SlotIndices>>>,
}

/// Sums over the layer calls so far, split by who was working: the host
/// building the graph between two calls, the GPU (and the sync) inside the
/// routing readback, and the SSD inside `acquire`.
/// What the staging regions hold. A region is `loaded` once its reads are known to have
/// finished; the one load in flight is waited for by the call that needs its layer.
#[derive(Default)]
struct Staging {
    loaded: [Option<u16>; STAGING_REGIONS],
    inflight: Option<RegionLoad>,
}

#[derive(Default)]
struct Timing {
    calls: u64,
    /// From the end of the previous call to the start of this one: the host
    /// building lazy graphs while the GPU sits idle.
    build_ns: u64,
    /// `eval(inds)`: GPU work since the previous call plus the sync itself.
    wait_ns: u64,
    /// `acquire` on the calls that read: planning, reads, copies into slots.
    load_ns: u64,
    /// Calls that read at least one expert, and how many experts they read.
    loading_calls: u64,
    loaded_experts: u64,
    /// Layer calls served from a staging region, how many of those had to load their layer
    /// then and there (the first of a chunk), and the time spent waiting for reads that were
    /// meant to be done already (0 when the GPU outlasted the SSD).
    bulk_layers: u64,
    bulk_cold_layers: u64,
    bulk_wait_ns: u64,
    /// `LUMEN_MOE_OVERLAP`: calls whose reads overlapped with resident work, and per such call
    /// the time from the routing readback to that work's submission, how long the reads ran
    /// (submission to the last one finishing), and how long the host still waited for them
    /// after submitting. Plus the calls not overlapped because their reads looked short.
    overlap_calls: u64,
    overlap_submit_ns: u64,
    overlap_read_ns: u64,
    overlap_wait_ns: u64,
    overlap_short: u64,
    /// `LUMEN_MOE_READ_AHEAD`: calls that read ahead, the experts they read, how many of those
    /// the next call then asked for, and how long calls waited for reads ahead still running.
    ahead_calls: u64,
    ahead_reads: u64,
    ahead_used: u64,
    ahead_dropped: u64,
    ahead_wait_ns: u64,
    /// When the previous call returned.
    last_return: Option<std::time::Instant>,
}

/// The line's "host build" runs from one call's return to the next call: with
/// [`MoeOffload::route_queued`], how long the call waited to be built, on a thread that builds
/// nothing itself.
impl Timing {
    fn line(&self, expert_bytes: u64, st: &slot_map::Stats) -> String {
        let per = |ns: u64| ns as f64 / self.calls.max(1) as f64 / 1e3;
        let load_us = self.load_ns as f64 / self.loading_calls.max(1) as f64 / 1e3;
        let prefetch = if self.bulk_layers == 0 {
            String::new()
        } else {
            format!(
                "; staged: {} layers ({} loaded on the spot), waited {:.0} us per layer for the reads",
                self.bulk_layers,
                self.bulk_cold_layers,
                self.bulk_wait_ns as f64 / self.bulk_layers as f64 / 1e3
            )
        };
        let overlap = if self.overlap_calls + self.overlap_short == 0 {
            String::new()
        } else {
            let per_overlap = |ns: u64| ns as f64 / self.overlap_calls.max(1) as f64 / 1e3;
            format!(
                "; overlapped {} calls ({:.0}% of those that read): resident work submitted \
                 {:.0} us after the readback, reads ran {:.0} us, then waited {:.0} us; \
                 {} calls not overlapped (reads expected under {OVERLAP_MIN_READ_US} us)",
                self.overlap_calls,
                100.0 * self.overlap_calls as f64 / self.loading_calls.max(1) as f64,
                per_overlap(self.overlap_submit_ns),
                per_overlap(self.overlap_read_ns),
                per_overlap(self.overlap_wait_ns),
                self.overlap_short,
            )
        };
        let ahead = if self.ahead_calls == 0 {
            String::new()
        } else {
            format!(
                "; read ahead {} experts on {} calls, {:.0}% of them used, waited {:.0} us per \
                 call for them, {} more guesses dropped unread",
                self.ahead_reads.saturating_sub(self.ahead_dropped),
                self.ahead_calls,
                100.0 * self.ahead_used as f64
                    / self.ahead_reads.saturating_sub(self.ahead_dropped).max(1) as f64,
                self.ahead_wait_ns as f64 / self.ahead_calls as f64 / 1e3,
                self.ahead_dropped,
            )
        };
        format!(
            "[offload] {} layer calls: hit rate {:.3} ({} hits, {} misses); per call: \
             host build {:.0} us, GPU wait {:.0} us, load {:.0} us; {:.0}% of calls read, \
             {:.0} us and {:.2} MB each{prefetch}{overlap}{ahead}",
            self.calls,
            st.hit_rate(),
            st.hits,
            st.misses,
            per(self.build_ns),
            per(self.wait_ns),
            per(self.load_ns),
            100.0 * self.loading_calls as f64 / self.calls.max(1) as f64,
            load_us,
            self.loaded_experts as f64 * expert_bytes as f64
                / self.loading_calls.max(1) as f64
                / 1e6,
        )
    }
}

/// A layer call that needs at least this share of the layer's experts takes the staging path:
/// the whole layer is read into a region and gathered from a view of exactly that layer, and
/// the next layer is read into the other region meanwhile. A prefill chunk of a few thousand
/// tokens needs nearly all of them; a decode step, or a short prompt, a small fraction, and
/// reading a whole layer for those would be waste.
const BULK_MIN_PERCENT: usize = 60;

/// MLX's sorted `gather_qmm` (the prefill's) runs its tiled matrix-matrix kernel instead of the
/// per-row one once the call has at least this many index entries per expert **of the stacked
/// tensor it is given** (`B / E >= 4` in `GatherQMM::eval_gpu`). The two kernels accumulate and
/// round differently, so the output moves in its last bits with `E`. The resident model gathers
/// over one layer (`E` = 512), the staging path over a view of exactly one layer, and so do the
/// same bits; the pool path gathers over the whole pool (`E` = its slot count), which flips the
/// kernel at a pool-size-dependent number of rows. A call this large therefore always takes the
/// staging path, so its output is the resident model's whatever the pool size.
const TILED_GATHER_MIN_PER_EXPERT: usize = 4;

/// Whether a layer call takes the staging path instead of the pool path: a prefill feeding
/// several chunks through the layer (`hinted`), a call routing to most of the layer's experts
/// (`BULK_MIN_PERCENT`), or one big enough to change the gather kernel (see
/// `TILED_GATHER_MIN_PER_EXPERT`). `indices` is the call's `rows x top_k`.
fn takes_staging_path(hinted: bool, distinct: usize, indices: usize, experts: usize) -> bool {
    hinted || distinct * 100 >= experts * BULK_MIN_PERCENT || stages_for_size(indices, experts)
}

/// Whether a layer call with `indices` (`rows x top_k`) entries over a layer of `experts` takes
/// the staging path for its size alone, whatever it routes to (see `TILED_GATHER_MIN_PER_EXPERT`).
pub(crate) fn stages_for_size(indices: usize, experts: usize) -> bool {
    indices >= TILED_GATHER_MIN_PER_EXPERT * experts
}

/// A stats line every this many layer calls (about 125 decoded tokens of a
/// 40-layer model), so a long run shows how the hit rate settles.
const STATS_EVERY_CALLS: u64 = 5_000;

/// Hand one layer call to the routing trace: its distinct experts with the engine's hit flags,
/// and, for calls with more than a few rows, how many tokens chose each expert (all of them, and
/// the last `TAIL_ROWS`). Only runs when `LUMEN_MOE_TRACE` is set.
#[allow(clippy::too_many_arguments)]
fn trace_call(
    trace: &trace::RouteTrace,
    layer: u16,
    k: usize,
    ids: &[u32],
    index_of: &HashMap<u32, usize>,
    distinct: &[u16],
    hits: &[bool],
    staged: bool,
    hinted: bool,
    (entered, evaluated): (std::time::Instant, std::time::Instant),
) {
    let rows = (ids.len() / k) as u32;
    let counts = (rows > trace::DECODE_ROWS).then(|| {
        let tail_from = (rows.saturating_sub(trace::TAIL_ROWS) as usize) * k;
        let mut total = vec![0u16; distinct.len()];
        let mut tail = vec![0u16; distinct.len()];
        for (i, id) in ids.iter().enumerate() {
            let p = index_of[id];
            total[p] = total[p].saturating_add(1);
            if i >= tail_from {
                tail[p] = tail[p].saturating_add(1);
            }
        }
        (total, tail)
    });
    trace.record(&trace::Call {
        layer,
        rows,
        staged,
        hinted,
        ids: distinct,
        hits,
        counts: counts.as_ref().map(|(t, l)| (t.as_slice(), l.as_slice())),
        entered,
        evaluated,
        done: std::time::Instant::now(),
    });
}

impl MoeOffload {
    /// Build a bank over `dir` with room for about `budget_bytes` of experts.
    /// `top_k` is how many experts a token routes to per layer.
    pub(crate) fn open(dir: &Path, budget_bytes: u64, top_k: usize, io: IoTuning) -> Result<Self> {
        let store = expert_store::ExpertStore::open_with(dir, io.pack, io.mtp_experts)?;
        Self::over(store, budget_bytes, top_k, io)
            .with_context(|| format!("expert offload: bank over {}", dir.display()))
    }

    /// A bank over the low-bit copy `spec` of `dir`'s experts.
    pub(crate) fn open_lowbit(
        dir: &Path,
        spec: lowbit::LowbitSpec,
        budget_bytes: u64,
        top_k: usize,
        io: IoTuning,
    ) -> Result<Self> {
        let store = expert_store::ExpertStore::open_lowbit(dir, spec, io.mtp_experts)?;
        Self::over(store, budget_bytes, top_k, io)
            .with_context(|| format!("expert offload: low-bit bank over {}", dir.display()))
    }

    /// A bank over an opened store.
    fn over(
        store: expert_store::ExpertStore,
        budget_bytes: u64,
        top_k: usize,
        io: IoTuning,
    ) -> Result<Self> {
        let per = store.expert_bytes().max(1) as u64;
        let total = store
            .layers
            .values()
            .map(|l| l.n_experts)
            .sum::<usize>()
            .max(MIN_SLOTS);
        let widest = store
            .layers
            .values()
            .map(|l| l.n_experts)
            .max()
            .unwrap_or(0);
        let n_slots = pool_slot_count(budget_bytes, per, total, widest);
        if n_slots as u64 * per > budget_bytes && n_slots < total {
            eprintln!(
                "[offload] the {:.2} GB budget is below the {:.2} GB the smallest pool needs \
                 (a staging region of {widest} experts plus one layer); using that.",
                budget_bytes as f64 / 1e9,
                n_slots as f64 * per as f64 / 1e9,
            );
        }
        // One token touches `layers x top_k` experts. A pool smaller than that
        // is scanned cyclically: every expert is evicted before the next token
        // asks for it again, so the hit rate is zero (measured: 101 slots on a
        // 40-layer top-8 model). The output is still exact, just never fast.
        let per_token = store.layers.len() * top_k;
        if n_slots < per_token {
            eprintln!(
                "[offload] WARNING: {n_slots} slots is fewer than the {per_token} experts one token \
                 touches ({} layers x top-{top_k}); nearly every read will be a miss. \
                 Raise LUMEN_MOE_EXPERT_CACHE_GB to at least {:.2}.",
                store.layers.len(),
                (per_token as f64 * per as f64 * 1.25) / 1e9,
            );
        }
        let layers: Vec<u16> = store.layers.keys().copied().collect();
        let n_experts = store.layers.values().next().map_or(0, |l| l.n_experts);
        let bank = ExpertBank::over(store, n_slots, io.lanes, io.mode)?;
        let trace = trace::RouteTrace::from_env(|| trace::Header {
            budget_bytes,
            n_slots,
            regions: bank.regions(),
            width: widest,
            top_k,
            expert_bytes: per,
            bulk_min_percent: BULK_MIN_PERCENT,
            layers: layers.clone(),
        })?;
        eprintln!(
            "[offload] expert bank: {n_slots} slots x {:.2} MB = {:.2} GB resident of {:.2} GB of routed experts \
             ({} MoE layers, {n_experts} experts each), {} read lanes, {:?} reads",
            per as f64 / 1e6,
            n_slots as f64 * per as f64 / 1e9,
            total as f64 * per as f64 / 1e9,
            layers.len(),
            io.lanes,
            io.mode,
        );
        Ok(Self {
            ahead: Mutex::new(Vec::new()),
            bank: Mutex::new(bank),
            pending: Mutex::new(None),
            read_ns_per_expert: AtomicU64::new(0),
            staging: Mutex::new(Staging::default()),
            timing: Mutex::new(Timing::default()),
            expert_bytes: per,
            bulk_hint: AtomicBool::new(false),
            trace,
            slots: Mutex::new(HashMap::new()),
        })
    }

    /// Route every layer call through the staging path (or stop doing so): see `bulk_hint`.
    pub(crate) fn set_bulk_hint(&self, on: bool) {
        self.bulk_hint.store(on, Ordering::Relaxed);
    }

    pub(crate) fn stats(&self) -> slot_map::Stats {
        self.bank.lock().unwrap_or_else(|p| p.into_inner()).stats()
    }

    /// Start the per-call time split over: the next [`Self::report`] covers only
    /// what happens after this (a benchmark resets it between prefill and decode).
    pub(crate) fn reset_timing(&self) {
        *self.timing.lock().unwrap_or_else(|p| p.into_inner()) = Timing::default();
    }

    /// The periodic stats line, on demand: hit rate, where a layer call's time
    /// went, and how the reads behaved.
    pub(crate) fn report(&self) -> String {
        let bank = self.bank.lock().unwrap_or_else(|p| p.into_inner());
        let t = self.timing.lock().unwrap_or_else(|p| p.into_inner());
        let mode = match bank.io_auto_state() {
            Some((direct, free)) => format!(
                "; reads {} ({:.1} GB available at the last look)",
                if direct { "direct" } else { "buffered" },
                free as f64 / 1e9
            ),
            None => String::new(),
        };
        let copied = match bank.copied_experts() {
            0 => String::new(),
            n => format!("; {n} staged experts copied from the pool instead of read"),
        };
        let paced = match bank.io_throttle_gbps() {
            Some(gbps) => format!("; reads paced to {gbps} GB/s (LUMEN_MOE_IO_THROTTLE_GBPS)"),
            None => String::new(),
        };
        format!(
            "{}\n{}{mode}{copied}{paced}",
            t.line(self.expert_bytes, &bank.stats()),
            bank.io_profile().summary()
        )
    }

    /// Back to cached decoding: finish the load in flight (it writes into the blocks about to
    /// be handed back) and return them to the slot map.
    fn leave_staging(&self, bank: &mut ExpertBank) -> Result<()> {
        let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(load) = st.inflight.take() {
            bank.finish_region_load(load)?;
        }
        st.loaded = [None; STAGING_REGIONS];
        bank.leave_staging();
        Ok(())
    }

    /// Wait for the load in flight, if any, and record its region as loaded.
    fn settle_inflight(st: &mut Staging, bank: &mut ExpertBank) -> Result<()> {
        if let Some(load) = st.inflight.take() {
            let (layer, region) = (load.layer, load.region);
            bank.finish_region_load(load)?;
            st.loaded[region] = Some(layer);
        }
        Ok(())
    }

    /// The staging path: this layer's experts all sit in a region, expert `e` at slot `e`,
    /// so the gather runs over a view of exactly the layer and the indices stay expert ids.
    /// The next layer's reads start into the other region before this returns, and run while
    /// the GPU computes this layer (every chunk of it, in a layer-major prefill) and the first
    /// half of the next.
    fn route_bulk(
        &self,
        bank: &mut ExpertBank,
        layer: u16,
        inds: &Array,
        entered: std::time::Instant,
        evaluated: std::time::Instant,
    ) -> Result<Routed> {
        let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        bank.enter_staging();
        let t_wait = std::time::Instant::now();
        // The load for this layer, started by an earlier call, may still be running.
        if st.inflight.as_ref().is_some_and(|l| l.layer == layer) {
            Self::settle_inflight(&mut st, bank)?;
        }
        let mut cold = false;
        let region = match st.loaded[..bank.regions()]
            .iter()
            .position(|l| *l == Some(layer))
        {
            Some(r) => r,
            None => {
                // Nothing staged for this layer (the first of a pass, or an earlier call
                // died mid-way): read it now, into a region not holding a layer still needed.
                cold = true;
                Self::settle_inflight(&mut st, bank)?;
                let r = st.loaded[..bank.regions()]
                    .iter()
                    .position(|l| l.is_none())
                    .unwrap_or(0);
                st.loaded[r] = None;
                let load = bank.begin_region_load(r, layer)?;
                bank.finish_region_load(load)?;
                st.loaded[r] = Some(layer);
                r
            }
        };
        let waited = t_wait.elapsed().as_nanos() as u64;
        // Read the next layer into the other region now, unless an earlier call of this layer
        // already did (a prefill feeds several chunks through one layer). That region held the
        // previous layer, whose gathers finished before this call's routing readback returned.
        // With a single region there is nothing to prefetch into: the next layer's first call
        // reads it on the spot.
        if bank.regions() > 1
            && let Some(next) = bank.layer_after(layer)
        {
            let other = 1 - region;
            let queued = st.loaded[other] == Some(next)
                || st.inflight.as_ref().is_some_and(|l| l.layer == next);
            if !queued {
                Self::settle_inflight(&mut st, bank)?;
                st.loaded[other] = None;
                st.inflight = Some(bank.begin_region_load(other, next)?);
            }
        }
        drop(st);

        {
            let now = std::time::Instant::now();
            let mut t = self.timing.lock().unwrap_or_else(|p| p.into_inner());
            t.calls += 1;
            if let Some(prev) = t.last_return {
                t.build_ns += entered.duration_since(prev).as_nanos() as u64;
            }
            t.wait_ns += evaluated.duration_since(entered).as_nanos() as u64;
            t.bulk_layers += 1;
            t.bulk_cold_layers += u64::from(cold);
            t.bulk_wait_ns += waited;
            let _ = now;
            t.last_return = Some(std::time::Instant::now());
        }
        Ok(Routed {
            slot_inds: inds.clone(),
            arrays: bank.region_arrays(region)?,
        })
    }

    /// The routed ids of an evaluated, flat routing array.
    fn read_ids(flat: &Array) -> Result<Vec<u32>> {
        Ok(match flat.dtype() {
            mlx_rs::Dtype::Uint32 => flat
                .try_as_slice::<u32>()
                .map_err(|e| anyhow!("offload route: read routing: {e:?}"))?
                .to_vec(),
            mlx_rs::Dtype::Int32 => flat
                .try_as_slice::<i32>()
                .map_err(|e| anyhow!("offload route: read routing: {e:?}"))?
                .iter()
                .map(|&v| v as u32)
                .collect(),
            other => bail!("offload route: routing ids have dtype {other:?}"),
        })
    }

    /// The pool arrays by role, as the gather takes them (cheap handle clones).
    fn pool_arrays(bank: &ExpertBank) -> Vec<(String, Array)> {
        bank.roles()
            .map(|role| {
                (
                    role.to_string(),
                    bank.pool(role).expect("role has a pool").array().clone(),
                )
            })
            .collect()
    }

    /// Make the experts `inds` routes to resident and return the routing in
    /// slot numbers plus the pool arrays to gather over.
    ///
    /// Reads `inds` back to the CPU, which waits for every GPU operation the
    /// routing depends on, that is, everything before this layer. That wait is
    /// what makes it safe to rewrite slots here: the previous layer's gather has
    /// finished, so its pins are dropped first.
    pub(crate) fn route(&self, layer: u16, inds: &Array) -> Result<Routed> {
        match self.route_with(layer, inds, None)? {
            Routing::Whole(routed) => Ok(routed),
            Routing::Split(_) => bail!("offload route: a call with no resident work was split"),
        }
    }

    /// [`Self::route`] that may overlap the call's reads with GPU work (`LUMEN_MOE_OVERLAP`): when
    /// the call qualifies (see [`overlaps`]), `resident` is called with the resident entries while
    /// the missing experts are being read, what it builds is submitted, and the reads are waited
    /// for only then. Otherwise `resident` is not called and the result is [`Routing::Whole`].
    pub(crate) fn route_overlapping(
        &self,
        layer: u16,
        inds: &Array,
        resident: &mut ResidentWork<'_>,
    ) -> Result<Routing> {
        self.route_with(layer, inds, Some(resident))
    }

    fn route_with(
        &self,
        layer: u16,
        inds: &Array,
        resident: Option<&mut ResidentWork<'_>>,
    ) -> Result<Routing> {
        let entered = std::time::Instant::now();
        // A strided view (`argpartition(..)[.., k..]`) reads back in physical order;
        // a flat reshape forces the logical order.
        let flat = mlx_rs::ops::reshape(inds, &[-1]).context("offload route: flatten routing")?;
        flat.eval().context("offload route: evaluate routing")?;
        let evaluated = std::time::Instant::now();
        let ids = Self::read_ids(&flat)?;
        let k = inds.shape().last().copied().unwrap_or(1).max(1) as usize;

        let mut bank = self.bank.lock().unwrap_or_else(|p| p.into_inner());
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(prev) = pending.take() {
            prev.release(&mut bank);
        }
        let (distinct, index_of) = distinct_in_order(&ids)?;
        let hinted = self.bulk_hint.load(Ordering::Relaxed);
        let staged = takes_staging_path(hinted, distinct.len(), ids.len(), bank.experts_in(layer));
        let few_rows = ids.len() <= k * trace::DECODE_ROWS as usize;
        self.settle_ahead(&mut bank, layer, &distinct, staged || !few_rows)?;
        if staged {
            let routed = self.route_bulk(&mut bank, layer, inds, entered, evaluated)?;
            if let Some(trace) = &self.trace {
                // The call changed nothing in the pool map beyond borrowing the staging blocks
                // (done by now), so residency read here is what the call saw.
                let hits: Vec<bool> = distinct
                    .iter()
                    .map(|&e| bank.is_resident(layer, e))
                    .collect();
                trace_call(
                    trace,
                    layer,
                    k,
                    &ids,
                    &index_of,
                    &distinct,
                    &hits,
                    true,
                    hinted,
                    (entered, evaluated),
                );
            }
            return Ok(Routing::Whole(routed));
        }
        let call = PoolCall {
            layer,
            k,
            ids: &ids,
            index_of: &index_of,
            distinct: &distinct,
            hinted,
            entered,
            evaluated,
        };
        let placed = self.place_on_pool(&mut bank, &mut pending, &call, resident)?;
        let arrays = Self::pool_arrays(&bank);
        Ok(match placed {
            Placed::Whole(slot_ids) => Routing::Whole(Routed {
                slot_inds: Array::from_slice(&slot_ids, inds.shape()),
                arrays,
            }),
            Placed::Split {
                resident_out,
                parts,
            } => {
                let n = parts.missing_slots.len() as i32;
                Routing::Split(Split {
                    resident_out,
                    missing: Routed {
                        slot_inds: Array::from_slice(&parts.missing_slots, &[n]),
                        arrays,
                    },
                    missing_rows: Array::from_slice(&parts.missing_rows, &[n]),
                    order: Array::from_slice(&parts.order, &[parts.order.len() as i32]),
                })
            }
        })
    }

    /// The slot-index array a layer's gather reads when its graph is built before the routing
    /// is known, and the pool arrays to gather over. The graph holds the array; the CPU fills
    /// it in with [`Self::route_ahead`] once the routing has been read back, before the
    /// graph runs. One array per layer and call shape, made on first use. `pool` is
    /// [`Self::pool_handles`], taken once for the step: this must not wait for the bank, which
    /// another layer's call may hold through its reads.
    pub(crate) fn routed_ahead(
        &self,
        layer: u16,
        shape: &[i32],
        pool: &[(String, Array)],
    ) -> Result<(Routed, Arc<SlotIndices>)> {
        let len = shape.iter().map(|&d| d.max(0) as usize).product::<usize>();
        let slots = {
            let mut table = self.slots.lock().unwrap_or_else(|p| p.into_inner());
            match table.get(&(layer, len)) {
                Some(s) => Arc::clone(s),
                None => {
                    let s = Arc::new(SlotIndices::new(shape)?);
                    table.insert((layer, len), Arc::clone(&s));
                    s
                }
            }
        };
        let routed = Routed {
            slot_inds: slots.array().clone(),
            arrays: pool.to_vec(),
        };
        Ok((routed, slots))
    }

    /// Hold the expert reads to `gbps` GB/s from here on (`None` lets them go).
    #[cfg(test)]
    pub(crate) fn slow_reads(&self, gbps: Option<f64>) {
        self.bank
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .slow_reads(gbps);
    }

    /// The pool arrays by role, for a whole step: they are the same arrays for as long as the
    /// offload lives, only the bytes in their slots change.
    pub(crate) fn pool_handles(&self) -> Vec<(String, Array)> {
        Self::pool_arrays(&self.bank.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// The second half of [`Self::route`] for a graph built ahead (see [`Self::routed_ahead`]):
    /// wait for the routing `flat` (the flattened `[.., k]` expert ids), make those experts
    /// resident and write their slots into `slots`. Pool path only: a call that would take
    /// the staging path has a different graph and is an error here.
    pub(crate) fn route_ahead(
        &self,
        layer: u16,
        flat: &Array,
        k: usize,
        slots: &SlotIndices,
    ) -> Result<()> {
        let entered = std::time::Instant::now();
        flat.eval().context("offload route: evaluate routing")?;
        let evaluated = std::time::Instant::now();
        let ids = Self::read_ids(flat)?;

        let mut bank = self.bank.lock().unwrap_or_else(|p| p.into_inner());
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(prev) = pending.take() {
            prev.release(&mut bank);
        }
        let (distinct, index_of) = distinct_in_order(&ids)?;
        let hinted = self.bulk_hint.load(Ordering::Relaxed);
        let staged = takes_staging_path(hinted, distinct.len(), ids.len(), bank.experts_in(layer));
        let few_rows = ids.len() <= k * trace::DECODE_ROWS as usize;
        self.settle_ahead(&mut bank, layer, &distinct, staged || !few_rows)?;
        if staged {
            bail!("offload route: a call built ahead cannot take the staging path");
        }
        let call = PoolCall {
            layer,
            k,
            ids: &ids,
            index_of: &index_of,
            distinct: &distinct,
            hinted,
            entered,
            evaluated,
        };
        let Placed::Whole(slot_ids) = self.place_on_pool(&mut bank, &mut pending, &call, None)?
        else {
            bail!("offload route: a call built ahead was split");
        };
        // SAFETY: the readback above returned, so the segment that ended in this routing has
        // finished, and with it the previous gather over these slot numbers; the next graph
        // that reads them starts after this returns: it is submitted then, or behind a
        // [`QueueHold`] opened then.
        unsafe { slots.write(&slot_ids) }
    }

    /// Route a decode step's layer calls in order, as another thread builds and submits its graph
    /// ([`QueuedCall`]): each call's experts made resident, its slots written, the GPU work that
    /// reads them let go, and the next layer's likely experts queued to be read. Returns when
    /// the step has no more calls, or at the first that fails; the holds of that one and of every
    /// call after it open as they are dropped, over slot numbers that are stale but in range, and
    /// the step's result must not be used.
    pub(crate) fn route_queued(&self, calls: Receiver<Handoff<QueuedCall>>) -> Result<()> {
        for call in calls {
            let call = call.into_inner();
            await_awake(&call.flat);
            self.route_ahead(call.layer, &call.flat, call.k, &call.slots)
                .with_context(|| format!("layer {}: expert offload routing failed", call.layer))?;
            drop(call.hold);
            if let Some(p) = &call.predicted {
                self.predicted(p)
                    .with_context(|| format!("layer {}: read ahead", call.layer))?;
            }
        }
        Ok(())
    }

    /// Whether the routing trace records what each layer's gate predicts for the next.
    fn traces_predictions(&self) -> bool {
        self.trace.is_some() && trace::moe_trace_predict::get()
    }

    /// What the next layer's experts should be ranked for after a layer call of `rows` rows: the
    /// read ahead (decode steps and speculative verifies), the routing trace (single-row steps),
    /// or `None` for neither.
    pub(crate) fn wants_prediction(&self, rows: usize) -> Option<Wanted> {
        let wanted = Wanted {
            read: rows <= trace::DECODE_ROWS as usize && read_ahead::get(),
            record: rows == 1 && self.traces_predictions(),
        };
        (wanted.read || wanted.record).then_some(wanted)
    }

    /// Take the prediction for the next layer call: record it in the routing trace (single-row
    /// steps) and, with `LUMEN_MOE_READ_AHEAD`, start reading the experts it ranks highest that
    /// are not resident. Returns without waiting for the reads.
    ///
    /// Call right after the layer call whose routing readback computed `p`: that readback
    /// finished every earlier GPU use of the slots that call did not pin, which is what lets
    /// the reads take any of them (see [`ExpertBank::begin_acquire`]).
    pub(crate) fn predicted(&self, p: &Prediction) -> Result<()> {
        p.ranked
            .eval()
            .context("offload route: evaluate prediction")?;
        let ids = Self::read_ids(&p.ranked)?;
        if p.wanted.record
            && let Some(trace) = &self.trace
        {
            trace.predicted(p.layer, &best_first(&ids, p.per_row, p.per_row)?);
        }
        if p.wanted.read {
            self.read_ahead(p.layer, &best_first(&ids, p.per_row, READ_AHEAD)?)?;
        }
        Ok(())
    }

    /// Queue the first [`READ_AHEAD`] of `candidates` (experts of `layer`, best first) that are
    /// not resident to be read into slots of the pool. The next layer call settles them.
    fn read_ahead(&self, layer: u16, candidates: &[u16]) -> Result<()> {
        let mut bank = self.bank.lock().unwrap_or_else(|p| p.into_inner());
        // The staging blocks are lent out until a pool-path call takes them back: the call just
        // made was staged, so the layers are streaming through regions and nothing is guessed.
        if bank.in_staging() {
            return Ok(());
        }
        let mut ahead = self.ahead.lock().unwrap_or_else(|p| p.into_inner());
        let mut queued = 0;
        for &expert in candidates {
            if queued == READ_AHEAD {
                break;
            }
            let in_flight = |a: &Ahead| (a.layer, a.expert) == (layer, expert);
            if bank.is_resident(layer, expert) || ahead.iter().any(in_flight) {
                continue;
            }
            ahead.push(Ahead {
                acquiring: bank.begin_acquire(layer, &[expert], slot_map::CallKind::Ahead)?,
                layer,
                expert,
            });
            queued += 1;
        }
        if queued > 0 {
            let mut t = self.timing.lock().unwrap_or_else(|p| p.into_inner());
            t.ahead_calls += 1;
            t.ahead_reads += queued as u64;
        }
        Ok(())
    }

    /// Settle the guesses in flight before a call of `layer` for `distinct` plans. Those the call
    /// asks for are waited for and become ordinary resident experts, unpinned. Of the others,
    /// those not started are dropped, those already read become resident, and the rest keep their
    /// slots for a later call to settle, unless this call may need every slot there is (a staged
    /// call borrows blocks of them, a prompt chunk can ask for a layer's worth): then they are
    /// waited for too. A failed read gives its slot back and fails the call: the SSD is the same
    /// one the call reads from.
    fn settle_ahead(
        &self,
        bank: &mut ExpertBank,
        layer: u16,
        distinct: &[u16],
        every_slot: bool,
    ) -> Result<()> {
        let mut ahead = self.ahead.lock().unwrap_or_else(|p| p.into_inner());
        if ahead.is_empty() {
            return Ok(());
        }
        let (mut used, mut dropped) = (0, 0);
        let mut landing = Vec::with_capacity(ahead.len());
        for a in std::mem::take(&mut *ahead) {
            if a.layer == layer && distinct.contains(&a.expert) {
                bank.move_up(&a.acquiring);
                used += 1;
                landing.push(a.acquiring);
            } else if bank.take_back(&a.acquiring) {
                bank.abort(a.acquiring);
                dropped += 1;
            } else if every_slot || a.acquiring.reads_finished() {
                landing.push(a.acquiring);
            } else {
                ahead.push(a);
            }
        }
        let started = std::time::Instant::now();
        let mut failed = None;
        for mut acquiring in landing {
            match acquiring.wait_reads() {
                Ok(_) => {
                    let acquired = bank.commit(acquiring);
                    bank.release(acquired);
                }
                Err(e) => {
                    bank.abort(acquiring);
                    failed.get_or_insert(e);
                }
            }
        }
        {
            let mut t = self.timing.lock().unwrap_or_else(|p| p.into_inner());
            t.ahead_used += used;
            t.ahead_dropped += dropped;
            t.ahead_wait_ns += started.elapsed().as_nanos() as u64;
        }
        match failed {
            Some(e) => Err(e.context("offload: reading ahead")),
            None => Ok(()),
        }
    }

    /// The pool path of a layer call: leave staging, make the call's distinct experts resident
    /// (reading the missing ones), hold their pins until the next call, account the time, and
    /// return the slot of every routed entry. With `resident` work and a call that qualifies
    /// ([`overlaps`]), that work is built and submitted while the reads run, and the entries
    /// come back split into resident and missing ones.
    fn place_on_pool(
        &self,
        bank: &mut ExpertBank,
        pending: &mut Option<Pinned>,
        call: &PoolCall<'_>,
        resident: Option<&mut ResidentWork<'_>>,
    ) -> Result<Placed> {
        self.leave_staging(bank)?;
        // Rows, not experts: a decode step or a short verify is a few rows, a prompt chunk many.
        let rows = call.ids.len() / call.k;
        let kind = if rows <= trace::DECODE_ROWS as usize {
            slot_map::CallKind::Decode
        } else {
            slot_map::CallKind::Prefill
        };
        let mut acquiring = bank.begin_acquire(call.layer, call.distinct, kind)?;
        let misses = acquiring.loaded_experts();
        let decision = match resident {
            Some(_) => overlaps(
                rows,
                call.distinct.len() - misses,
                misses,
                self.read_ns_per_expert.load(Ordering::Relaxed),
                overlap_min_read_ns(),
            ),
            None => Decision::Plain,
        };

        // While the reads run: build the resident entries' work and submit it. It reads only
        // slots the plan pinned as hits; the slots being written are reserved, so nothing reads
        // them until the commit below.
        let mut gpu: Vec<Array> = Vec::new();
        let mut overlapped = None;
        if let (Decision::Overlap, Some(work)) = (decision, resident) {
            let mut missing = vec![false; call.distinct.len()];
            for e in acquiring.missed() {
                missing[call.index_of[&u32::from(e)]] = true;
            }
            let parts = split_entries(call.ids, call.k, call.index_of, acquiring.slots(), &missing);
            let n = parts.resident_slots.len() as i32;
            let part = Routed {
                slot_inds: Array::from_slice(&parts.resident_slots, &[n]),
                arrays: Self::pool_arrays(bank),
            };
            let part_rows = Array::from_slice(&parts.resident_rows, &[n]);
            let submitted = work(&part, &part_rows).and_then(|out| {
                // Held before submitting, so even a failed submission is waited for.
                gpu = out.clone();
                mlx_rs::transforms::async_eval(out.iter())
                    .context("offload route: submit the resident experts")?;
                Ok(out)
            });
            match submitted {
                Ok(out) => overlapped = Some((out, parts, std::time::Instant::now())),
                Err(e) => {
                    Self::settle_failed(bank, pending, acquiring, gpu);
                    return Err(e);
                }
            }
        }
        let read_time = match acquiring.wait_reads() {
            Ok(took) => took,
            Err(e) => {
                // The resident work reads slots whose pins the abort drops.
                wait_for(&gpu);
                bank.abort(acquiring);
                return Err(e);
            }
        };
        let landed = std::time::Instant::now();
        let acquired = bank.commit(acquiring);
        if let Some(trace) = &self.trace {
            let missed: Vec<u16> = acquired.missed().collect();
            let hits: Vec<bool> = call.distinct.iter().map(|e| !missed.contains(e)).collect();
            trace_call(
                trace,
                call.layer,
                call.k,
                call.ids,
                call.index_of,
                call.distinct,
                &hits,
                false,
                call.hinted,
                (call.entered, call.evaluated),
            );
        }
        let loaded = acquired.loaded_experts();
        if loaded > 0 {
            self.note_read_time(read_time, loaded);
        }
        let submitted_at = overlapped.as_ref().map(|(_, _, at)| *at);
        let placed = match overlapped {
            None => Placed::Whole(
                call.ids
                    .iter()
                    .map(|id| acquired.slots[call.index_of[id]])
                    .collect(),
            ),
            Some((resident_out, parts, _)) => Placed::Split {
                resident_out,
                parts,
            },
        };
        *pending = Some(Pinned {
            acquired,
            gpu: Handoff::new(gpu),
        });
        {
            let now = std::time::Instant::now();
            let mut t = self.timing.lock().unwrap_or_else(|p| p.into_inner());
            t.calls += 1;
            if let Some(prev) = t.last_return {
                t.build_ns += call.entered.duration_since(prev).as_nanos() as u64;
            }
            t.wait_ns += call.evaluated.duration_since(call.entered).as_nanos() as u64;
            if loaded > 0 {
                t.load_ns += now.duration_since(call.evaluated).as_nanos() as u64;
                t.loading_calls += 1;
                t.loaded_experts += loaded as u64;
            }
            if let Some(submitted) = submitted_at {
                t.overlap_calls += 1;
                t.overlap_submit_ns += submitted.duration_since(call.evaluated).as_nanos() as u64;
                t.overlap_read_ns += read_time.as_nanos() as u64;
                t.overlap_wait_ns += landed.saturating_duration_since(submitted).as_nanos() as u64;
            }
            t.overlap_short += u64::from(decision == Decision::Short);
            if t.calls.is_multiple_of(STATS_EVERY_CALLS) {
                eprintln!(
                    "{}\n[offload] {}",
                    t.line(self.expert_bytes, &bank.stats()),
                    bank.io_profile().summary()
                );
            }
            t.last_return = Some(std::time::Instant::now());
        }
        Ok(placed)
    }

    /// A call that fails after its reads were submitted: wait for them and keep what landed
    /// pinned like any call's slots, or give the slots back once the GPU work reading the
    /// resident ones is done, so no pin or reservation outlives the error.
    fn settle_failed(
        bank: &mut ExpertBank,
        pending: &mut Option<Pinned>,
        mut acquiring: Acquiring,
        gpu: Vec<Array>,
    ) {
        match acquiring.wait_reads() {
            Ok(_) => {
                *pending = Some(Pinned {
                    acquired: bank.commit(acquiring),
                    gpu: Handoff::new(gpu),
                })
            }
            Err(_) => {
                wait_for(&gpu);
                bank.abort(acquiring);
            }
        }
    }

    /// Fold one call's read time into the per-expert estimate (an average over about the last
    /// eight calls that read).
    fn note_read_time(&self, took: std::time::Duration, experts: usize) {
        let sample = (took.as_nanos() as u64 / experts.max(1) as u64).max(1);
        let old = self.read_ns_per_expert.load(Ordering::Relaxed);
        let new = if old == 0 {
            sample
        } else {
            (old * 7 + sample) / 8
        };
        self.read_ns_per_expert.store(new, Ordering::Relaxed);
    }
}

/// How a pool-path call's entries come back: every entry's slot in the routing's order, or
/// split into resident and missing parts with the resident work already submitted.
enum Placed {
    Whole(Vec<u32>),
    Split {
        resident_out: Vec<Array>,
        parts: Parts,
    },
}

/// What a pool-path layer call knows once the routing is read back.
struct PoolCall<'a> {
    layer: u16,
    /// Experts routed per row.
    k: usize,
    ids: &'a [u32],
    index_of: &'a HashMap<u32, usize>,
    distinct: &'a [u16],
    hinted: bool,
    entered: std::time::Instant,
    evaluated: std::time::Instant,
}

/// The distinct experts of `ids` in first-seen order, and each id's position among them.
fn distinct_in_order(ids: &[u32]) -> Result<(Vec<u16>, HashMap<u32, usize>)> {
    let mut distinct: Vec<u16> = Vec::with_capacity(ids.len());
    let mut index_of: HashMap<u32, usize> = HashMap::with_capacity(ids.len());
    for &id in ids {
        if let std::collections::hash_map::Entry::Vacant(v) = index_of.entry(id) {
            let e = u16::try_from(id)
                .map_err(|_| anyhow!("offload route: expert id {id} out of range"))?;
            v.insert(distinct.len());
            distinct.push(e);
        }
    }
    Ok((distinct, index_of))
}

/// A small `u32` array whose bytes the CPU rewrites between layer calls: the slot numbers one
/// layer's gather reads. A graph that holds it can be built before the routing it depends on
/// is known (see [`MoeOffload::routed_ahead`]).
///
/// Like [`slot_pool::PoolTensor`], the array is only ever an op *input* while this type holds
/// its own handle to it, so MLX never sees the buffer as donatable.
pub(crate) struct SlotIndices {
    array: Array,
    base: *mut u32,
    len: usize,
}

// SAFETY: `base` points into the buffer owned by `array`, which lives as long as the value;
// writes are serialized against GPU reads by the caller (see `write`).
unsafe impl Send for SlotIndices {}
unsafe impl Sync for SlotIndices {}

impl SlotIndices {
    fn new(shape: &[i32]) -> Result<Self> {
        let len = shape.iter().map(|&d| d.max(0) as usize).product::<usize>();
        if len == 0 {
            bail!("SlotIndices::new: empty shape {shape:?}");
        }
        let array = Array::from_slice(&vec![0u32; len], shape);
        array
            .eval()
            .map_err(|e| anyhow!("SlotIndices::new: eval: {e}"))?;
        // SAFETY: the array is evaluated, so its buffer exists.
        let base = unsafe { mlx_sys::mlx_array_data_uint8(array.as_ptr()) } as *mut u32;
        if base.is_null() {
            bail!("SlotIndices::new: evaluated array has no data pointer");
        }
        Ok(Self { array, base, len })
    }

    pub(crate) fn array(&self) -> &Array {
        &self.array
    }

    /// Overwrite the indices.
    ///
    /// # Safety
    /// No GPU work that reads this array may be running.
    unsafe fn write(&self, ids: &[u32]) -> Result<()> {
        if ids.len() != self.len {
            bail!(
                "SlotIndices::write: {} ids for an array of {}",
                ids.len(),
                self.len
            );
        }
        // SAFETY: in bounds by the length check; exclusive by the caller's promise.
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), self.base, ids.len()) };
        Ok(())
    }
}

#[cfg(test)]
mod slot_indices_tests {
    use super::*;

    #[test]
    #[ignore = "needs a Metal device"]
    fn a_graph_built_before_the_write_reads_what_was_written_after() {
        let slots = SlotIndices::new(&[1, 1, 4]).unwrap();
        let table = Array::from_slice(&[10u32, 11, 12, 13, 14, 15, 16, 17], &[8]);
        // The graph exists (lazily) before the indices do.
        let picked = mlx_rs::ops::indexing::take_axis(&table, slots.array(), 0).unwrap();
        // SAFETY: nothing has evaluated a graph over the array yet.
        unsafe { slots.write(&[7, 0, 3, 3]) }.unwrap();
        picked.eval().unwrap();
        assert_eq!(picked.as_slice::<u32>(), &[17, 10, 13, 13]);
        // Rewritten for the next call; a new graph over the same array sees the new values.
        // SAFETY: the previous graph has been evaluated and dropped.
        unsafe { slots.write(&[1, 2, 5, 6]) }.unwrap();
        let again = mlx_rs::ops::indexing::take_axis(&table, slots.array(), 0).unwrap();
        again.eval().unwrap();
        assert_eq!(again.as_slice::<u32>(), &[11, 12, 15, 16]);
        assert!(unsafe { slots.write(&[1, 2, 3]) }.is_err(), "wrong length");
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn entries_split_by_residency_and_the_order_restores_the_routing() {
        // Two rows of three: 7 5 9 | 5 2 7, with 5 and 2 missing.
        let ids = [7u32, 5, 9, 5, 2, 7];
        let (distinct, index_of) = distinct_in_order(&ids).unwrap();
        assert_eq!(distinct, [7, 5, 9, 2]);
        let slots = [70usize, 50, 90, 20];
        let missing = [false, true, false, true];
        let p = split_entries(&ids, 3, &index_of, &slots, &missing);
        assert_eq!(p.resident_slots, [70, 90, 70]);
        assert_eq!(p.resident_rows, [0, 0, 1]);
        assert_eq!(p.missing_slots, [50, 50, 20]);
        assert_eq!(p.missing_rows, [0, 1, 1]);
        assert_eq!(p.order, [0, 3, 1, 4, 5, 2]);
        let stacked: Vec<(u32, u32)> = p
            .resident_slots
            .iter()
            .zip(&p.resident_rows)
            .chain(p.missing_slots.iter().zip(&p.missing_rows))
            .map(|(&s, &r)| (s, r))
            .collect();
        for (i, &o) in p.order.iter().enumerate() {
            let want = (slots[index_of[&ids[i]]] as u32, (i / 3) as u32);
            assert_eq!(stacked[o as usize], want, "entry {i}");
        }
    }

    #[test]
    fn only_decode_sized_calls_that_hit_and_miss_with_long_reads_overlap() {
        let min = OVERLAP_MIN_READ_US * 1_000;
        assert_eq!(
            overlaps(1, 6, 4, 0, min),
            Decision::Overlap,
            "no estimate yet"
        );
        assert_eq!(overlaps(1, 6, 4, 400_000, min), Decision::Overlap);
        assert_eq!(overlaps(1, 9, 1, 400_000, min), Decision::Short);
        assert_eq!(overlaps(4, 30, 10, 400_000, min), Decision::Overlap);
        assert_eq!(overlaps(1, 9, 1, 400_000, 0), Decision::Overlap);
        assert_eq!(
            overlaps(5, 30, 10, 400_000, min),
            Decision::Plain,
            "prefill-sized"
        );
        assert_eq!(
            overlaps(1, 10, 0, 400_000, min),
            Decision::Plain,
            "nothing to read"
        );
        assert_eq!(
            overlaps(1, 0, 10, 400_000, min),
            Decision::Plain,
            "nothing resident"
        );
    }

    pub(super) fn tiny_offload() -> (MoeOffload, Vec<u16>) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4exp_tiny");
        let io = IoTuning {
            mode: IoMode::Direct,
            ..IoTuning::default()
        };
        // A budget of one byte: the smallest pool, two layers' worth (32 slots of 16 experts).
        let off = MoeOffload::open(&dir, 1, 4, io).expect("open the replica's experts");
        let layers = {
            let bank = off.bank.lock().unwrap();
            bank.store()
                .layers
                .keys()
                .copied()
                .filter(|&l| l != MTP_LAYER)
                .collect()
        };
        (off, layers)
    }

    pub(super) fn routing(ids: &[u32]) -> Array {
        Array::from_slice(ids, &[1, 1, ids.len() as i32])
    }

    fn is_available(a: &Array) -> bool {
        let mut ready = false;
        // SAFETY: a plain query on a live array.
        unsafe { mlx_sys::_mlx_array_is_available(&mut ready, a.as_ptr()) };
        ready
    }

    /// The resident work an overlapped call submits reads slots of the pool while the call has
    /// already returned. Those slots stay pinned until the next call, which waits for that work
    /// before unpinning: however many experts other calls load meanwhile, none of them is evicted.
    #[test]
    fn slots_read_by_resident_work_in_flight_stay_pinned_until_it_is_done() {
        let (off, layers) = tiny_offload();
        let (l0, l1, l2) = (layers[0], layers[1], layers[2]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));

        // Experts 0 and 1 are resident, 4 and 5 are read. The resident work gathers from the
        // pool at the resident slots and then keeps the GPU busy for a while.
        let mut seen: Vec<u32> = Vec::new();
        let mut work = |part: &Routed, _rows: &Array| -> Result<Vec<Array>> {
            part.slot_inds.eval()?;
            seen.extend_from_slice(part.slot_inds.as_slice::<u32>());
            let w = part.array("gate_proj.weight").expect("pool role");
            let picked = mlx_rs::ops::indexing::take_axis(w, &part.slot_inds, 0)?
                .as_dtype(mlx_rs::Dtype::Float32)?
                .sum(None)?;
            let m = mlx_rs::random::normal::<f32>(
                &[2048, 2048],
                None,
                None,
                &crate::test_support::key(),
            )?;
            let mut acc = m.clone();
            for _ in 0..48 {
                acc = mlx_rs::ops::matmul(&acc, &m)?;
            }
            Ok(vec![mlx_rs::ops::add(&picked, &acc.sum(None)?)?])
        };
        let routed = test_overlap::with_any_read(|| {
            off.route_overlapping(l0, &routing(&[0, 4, 1, 5]), &mut work)
        })
        .expect("overlapped call");
        let Routing::Split(split) = routed else {
            panic!("a call that hits and misses should overlap");
        };
        assert_eq!(seen.len(), 2, "two resident entries");
        let in_flight = split.resident_out[0].clone();
        eprintln!(
            "resident work still running when the call returned: {}",
            !is_available(&in_flight)
        );
        {
            let mut bank = off.bank.lock().unwrap();
            // 32 slots, 4 pinned by the overlapped call: other layers can take the other 28 ...
            let a = bank
                .acquire(l1, &(0..16).collect::<Vec<u16>>())
                .expect("16 of l1");
            let b = bank
                .acquire(l2, &(0..12).collect::<Vec<u16>>())
                .expect("12 of l2");
            // ... and nothing more, and the in-flight call's experts are all still there.
            assert!(bank.acquire(l2, &[12]).is_err(), "every slot is pinned now");
            for e in [0u16, 1, 4, 5] {
                assert!(
                    bank.is_resident(l0, e),
                    "expert {e} of the in-flight call was evicted"
                );
            }
            bank.release(a);
            bank.release(b);
            // Unpin as the next call does, but with no routing readback in between (that would
            // sync the GPU stream anyway): the release itself must wait for the work.
            let pinned = off.pending.lock().unwrap().take().expect("the call's pins");
            pinned.release(&mut bank);
            assert!(
                is_available(&in_flight),
                "the pins went before the work reading them was done"
            );
        }
        drop(off.route(l1, &routing(&[0, 1, 2, 3])).expect("next call"));
    }

    /// A call whose resident work fails to build leaves no pin and no reservation behind: once the
    /// next call has released what it kept, every slot but that call's can be taken.
    #[test]
    fn a_failed_overlapped_call_leaks_no_slot() {
        let (off, layers) = tiny_offload();
        let (l0, l1, l2, l3) = (layers[0], layers[1], layers[2], layers[3]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));
        let failed = test_overlap::with_any_read(|| {
            off.route_overlapping(l0, &routing(&[0, 6, 1, 7]), &mut |_, _| bail!("boom"))
        });
        assert!(failed.is_err());
        drop(off.route(l1, &routing(&[0, 1, 2, 3])).expect("next call"));
        let mut bank = off.bank.lock().unwrap();
        let a = bank
            .acquire(l2, &(0..16).collect::<Vec<u16>>())
            .expect("16 of l2");
        let b = bank
            .acquire(l3, &(0..12).collect::<Vec<u16>>())
            .expect("12 of l3");
        bank.release(a);
        bank.release(b);
    }
}

#[cfg(test)]
mod read_ahead_tests {
    use super::overlap_tests::{routing, tiny_offload};
    use super::*;

    /// Experts a ranking names for a call, best first: every row's best, then every row's next,
    /// each once, to the rank asked for.
    #[test]
    fn a_ranking_is_read_best_first_across_rows_and_each_expert_once() {
        // Two rows of four, best last: row 0 ranks 13 > 12 > 11 > 10, row 1 22 > 21 > 13 > 20.
        let ids = [10, 11, 12, 13, 20, 13, 21, 22];
        assert_eq!(
            best_first(&ids, 4, 4).unwrap(),
            vec![13, 22, 12, 21, 11, 10, 20]
        );
        assert_eq!(best_first(&ids, 4, 2).unwrap(), vec![13, 22, 12, 21]);
        assert_eq!(best_first(&ids[..4], 4, 9).unwrap(), vec![13, 12, 11, 10]);
        assert!(best_first(&[70_000], 1, 1).is_err(), "not an expert id");
    }

    /// Wait until every guess in flight has been read.
    fn arrived(off: &MoeOffload) {
        let ahead = off.ahead.lock().unwrap();
        while !ahead.iter().all(|a| a.acquiring.reads_finished()) {
            std::thread::yield_now();
        }
    }

    /// Queue `experts` of `layer` as guesses with the lanes held: when this returns the first is
    /// being read, the others wait, and nothing moves until the guard goes.
    fn guess_held(off: &MoeOffload, layer: u16, experts: &[u16]) -> io::Held {
        let held = off.bank.lock().unwrap().hold_reads();
        off.read_ahead(layer, experts).expect("read ahead");
        while !off.bank.lock().unwrap().guess_running() {
            std::thread::yield_now();
        }
        held
    }

    /// Let the lanes go a while after the caller has gone on to make its layer call.
    fn let_go_later(held: io::Held) {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            drop(held);
        });
    }

    /// Experts read ahead that have arrived are resident for the next call, asked for or not. The
    /// guess itself counts as neither hit nor miss, and once that call is done every slot but its
    /// own can be taken again: the read ahead keeps no pin.
    #[test]
    fn experts_read_ahead_are_resident_for_the_next_call_and_hold_no_pin() {
        let (off, layers) = tiny_offload();
        let (l0, l1, l2, l3) = (layers[0], layers[1], layers[2], layers[3]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));
        assert_eq!(off.stats(), slot_map::Stats { hits: 0, misses: 4 });

        off.read_ahead(l1, &[5, 6, 7, 8]).expect("read ahead");
        assert_eq!(
            off.stats(),
            slot_map::Stats { hits: 0, misses: 4 },
            "a guess is not a call"
        );
        arrived(&off);
        drop(off.route(l1, &routing(&[5, 6, 9, 10])).expect("next call"));
        assert_eq!(off.stats(), slot_map::Stats { hits: 2, misses: 6 });
        let report = off.report();
        assert!(
            report.contains("read ahead 4 experts on 1 calls, 50% of them used"),
            "{report}"
        );

        let mut bank = off.bank.lock().unwrap();
        assert!(
            bank.is_resident(l1, 7) && bank.is_resident(l1, 8),
            "read ahead and not asked for, still resident"
        );
        // 32 slots, 4 pinned by the last call: the other 28 are free to take, and no more.
        let a = bank
            .acquire(l2, &(0..16).collect::<Vec<u16>>())
            .expect("16 of l2");
        let b = bank
            .acquire(l3, &(0..12).collect::<Vec<u16>>())
            .expect("12 of l3");
        assert!(bank.acquire(l3, &[12]).is_err(), "every slot is pinned now");
        bank.release(a);
        bank.release(b);
    }

    /// What is resident is not read again, so the cap goes to the next experts in the ranking.
    #[test]
    fn a_read_ahead_passes_over_resident_experts_and_stops_at_its_cap() {
        let (off, layers) = tiny_offload();
        let l0 = layers[0];
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));
        let ranking: Vec<u16> = (0..16).collect();
        off.read_ahead(l0, &ranking).expect("read ahead");
        off.read_ahead(l0, &ranking[..12]).expect("the same again");
        let queued: Vec<u16> = off.ahead.lock().unwrap().iter().map(|a| a.expert).collect();
        assert_eq!(queued, (4..12).collect::<Vec<u16>>());
        drop(off.route(l0, &routing(&[4, 5, 6, 7])).expect("next call"));
        assert_eq!(off.stats(), slot_map::Stats { hits: 4, misses: 4 });
    }

    /// A call waits for no guess it does not ask for: the one being read goes on behind it, those
    /// not started are dropped, and their slots can be taken.
    #[test]
    fn a_call_neither_waits_for_nor_reads_the_wrong_guesses() {
        let (off, layers) = tiny_offload();
        let (l0, l1) = (layers[0], layers[1]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));
        let held = guess_held(&off, l1, &[5, 6, 7]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("next call"));
        let in_flight: Vec<u16> = off.ahead.lock().unwrap().iter().map(|a| a.expert).collect();
        assert_eq!(in_flight, [5], "still being read");
        let report = off.report();
        assert!(
            report.contains("read ahead 1 experts on 1 calls"),
            "{report}"
        );
        assert!(report.contains("2 more guesses dropped unread"), "{report}");

        drop(held);
        arrived(&off);
        drop(
            off.route(l0, &routing(&[0, 1, 2, 3]))
                .expect("a later call"),
        );
        assert!(off.ahead.lock().unwrap().is_empty());
        let bank = off.bank.lock().unwrap();
        assert!(bank.is_resident(l1, 5), "published once it had arrived");
        assert!(!bank.is_resident(l1, 6) && !bank.is_resident(l1, 7));
    }

    /// A guess the call asks for is waited for even when no lane had started it, and it counts as
    /// a hit: the call reads nothing twice.
    #[test]
    fn a_call_gets_the_guess_it_asks_for_from_the_back_of_the_queue() {
        let (off, layers) = tiny_offload();
        let (l0, l1) = (layers[0], layers[1]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));
        let_go_later(guess_held(&off, l1, &[5, 6, 7]));
        drop(off.route(l1, &routing(&[7, 7, 7, 7])).expect("next call"));
        assert_eq!(off.stats(), slot_map::Stats { hits: 1, misses: 4 });
        assert!(off.bank.lock().unwrap().is_resident(l1, 7));
    }

    /// A prompt chunk on the pool path may need every slot, so it leaves no guess in flight.
    #[test]
    fn a_call_of_many_rows_waits_for_every_guess() {
        let (off, layers) = tiny_offload();
        let (l0, l1) = (layers[0], layers[1]);
        drop(off.route(l0, &routing(&[0, 1, 2, 3])).expect("first call"));
        let_go_later(guess_held(&off, l1, &[5]));
        let rows = Array::from_slice(&[0u32, 1, 2, 3].repeat(5), &[1, 5, 4]);
        drop(off.route(l0, &rows).expect("five rows"));
        assert!(off.ahead.lock().unwrap().is_empty());
        assert!(off.bank.lock().unwrap().is_resident(l1, 5));
    }

    /// A staged call borrows the pool's last block. Experts read ahead into it must have landed
    /// and lost their pins first (the slot map checks that no pinned slot is borrowed), and
    /// while the block is lent out nothing is read ahead.
    #[test]
    fn a_staged_call_lands_the_read_ahead_before_borrowing_its_slots() {
        let (off, layers) = tiny_offload();
        // 32 slots, the staging block is the last 16: fill the first 16, so the read ahead
        // lands in the block.
        for &l in &layers[..4] {
            drop(off.route(l, &routing(&[0, 1, 2, 3])).expect("fill"));
        }
        let_go_later(guess_held(&off, layers[0], &[8, 9, 10]));
        off.set_bulk_hint(true);
        drop(
            off.route(layers[1], &routing(&[4, 5, 6, 7]))
                .expect("staged call"),
        );
        assert!(off.bank.lock().unwrap().in_staging());
        assert!(off.ahead.lock().unwrap().is_empty(), "every guess settled");
        off.read_ahead(layers[2], &[8, 9, 10]).expect("skipped");
        assert!(
            off.ahead.lock().unwrap().is_empty(),
            "nothing read ahead while staging"
        );
        off.set_bulk_hint(false);
        drop(
            off.route(layers[2], &routing(&[0, 1, 2, 3]))
                .expect("back to the pool"),
        );
    }
}
