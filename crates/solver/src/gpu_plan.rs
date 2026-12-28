//! Pure-CPU, read-only GPU VRAM & execution-plan analyzer for 2-player Postflop.
//!
//! Reproduces [`crate::gpu::GpuSolver::new_auto`] and `choose_layout` / `HuLayout`
//! without allocating GPU VRAM, starting CFR iterations, or rebuilding the game
//! tree. Works identically in CPU-only builds (e.g. macOS) and CUDA builds.
//!
//! Memory optimization: computes all `GpuPlan` / `HuLayout` metrics in a single
//! streaming DFS over `Spot::tree` with O(depth + 52) working memory (no per-node
//! `Vec`s, no flattened river tables, and never holding multiple plans alive).

use serde::{Deserialize, Serialize};

use crate::{
    cards::{card_to_string, permute_card},
    cfr::{Algorithm, Solver},
    game::{Dealt, Spot},
    store::Storage,
    tree::{KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, SENTINEL},
};

#[cfg(feature = "gpu")]
use crate::gpu::plan::HuLayout;

#[cfg(not(feature = "gpu"))]
#[allow(dead_code)]
#[path = "gpu/plan.rs"]
mod plan;
#[cfg(not(feature = "gpu"))]
use plan::HuLayout;

/// Safety headroom kept free on top of GPU buffers by `choose_layout` (512 MiB).
pub const GPU_SAFETY_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Floats per fit in `d_fit` (matches `gpu/mod.rs`).
const FIT_STRIDE: usize = 48;

/// Lock/fit placeholder bytes already included in `GpuPlan::table_bytes()`.
const PAYLOAD_PLACEHOLDER: u64 = (1 + FIT_STRIDE as u64 + 2) * 4;

/// Explanation distinguishing CPU storage compression, GPU grouping, and save-file compression.
pub const COMPRESSION_NOTE: &str = "CPU storage (Compressed 16-bit vs FP32) reduces host RAM only; GPU arenas always run in FP32. GPU turn/river grouping reduces device scratch VRAM without changing CFR precision. Save files use separate disk compression.";

/// Snapshot of a GPU device's memory and effective budget at planning time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceSnapshot {
    /// CUDA device name (e.g. "NVIDIA GeForce RTX 3090"), if available.
    pub name: Option<String>,
    /// Total physical GPU VRAM in bytes.
    pub total_bytes: u64,
    /// Live free GPU VRAM in bytes at snapshot time.
    pub free_bytes: u64,
    /// Effective VRAM budget in bytes passed to `GpuSolver::new_auto()`.
    pub budget_bytes: u64,
    /// Safety headroom in bytes reserved by the GPU budget check (512 MiB).
    pub headroom_bytes: u64,
}

impl GpuDeviceSnapshot {
    /// Construct a snapshot with the default 512 MiB safety headroom.
    pub fn new(
        name: Option<String>,
        total_bytes: u64,
        free_bytes: u64,
        budget_bytes: u64,
    ) -> Self {
        Self {
            name,
            total_bytes,
            free_bytes,
            budget_bytes,
            headroom_bytes: GPU_SAFETY_HEADROOM_BYTES,
        }
    }
}

/// Query CUDA device 0 for a live [`GpuDeviceSnapshot`].
///
/// Returns `None` on CPU-only builds or when CUDA is unavailable.
/// When `budget_override_bytes` is `Some(b)`, uses `b` as `budget_bytes`;
/// otherwise uses raw `free_bytes` (matching `GpuSolver::construct` when
/// `HuGpuOptions::budget_bytes` is `None`, without double-counting the
/// 512 MiB `headroom_bytes` that `choose_layout` already reserves).
pub fn query_gpu_device_snapshot(budget_override_bytes: Option<u64>) -> Option<GpuDeviceSnapshot> {
    #[cfg(feature = "gpu")]
    {
        let info = crate::gpu::device_info()?;
        let budget_bytes = budget_override_bytes.unwrap_or(info.free_bytes);
        Some(GpuDeviceSnapshot {
            name: Some(info.name),
            total_bytes: info.total_bytes,
            free_bytes: info.free_bytes,
            budget_bytes,
            headroom_bytes: GPU_SAFETY_HEADROOM_BYTES,
        })
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = budget_override_bytes;
        None
    }
}

/// Execution mode selected by `GpuSolver::new_auto()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuExecutionMode {
    FullResident,
    TerminalScratch,
    TurnGrouping,
    RiverGrouping,
    CpuFallback,
    Unavailable,
}

impl GpuExecutionMode {
    pub fn label(self) -> &'static str {
        match self {
            GpuExecutionMode::FullResident => "Full Resident",
            GpuExecutionMode::TerminalScratch => "Terminal Scratch",
            GpuExecutionMode::TurnGrouping => "Turn Grouping",
            GpuExecutionMode::RiverGrouping => "River Grouping",
            GpuExecutionMode::CpuFallback => "CPU Fallback",
            GpuExecutionMode::Unavailable => "Unavailable (CPU-only)",
        }
    }
}

/// Detailed GPU VRAM breakdown by buffer class, all in bytes.
///
/// `device_bytes()` sums the 5 device buffer classes (excluding safety headroom).
/// `total_with_headroom_bytes()` adds `safety_headroom_bytes` (matching `HuGpuBytes::total()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuMemoryBreakdown {
    /// Regret + strategy arenas (always f32 on GPU).
    pub regret_strategy_bytes: u64,
    /// Both players' reach buffers.
    pub reach_bytes: u64,
    /// Counterfactual value buffers (resident terminals + per-level scratch).
    pub cfv_bytes: u64,
    /// Read-only tables: per-node arrays, work lists, hands, river tables, lock/fit payloads.
    pub tables_bytes: u64,
    /// "Trust the read" extra buffers (read reach, free villain arenas); 0 otherwise.
    pub read_buffers_bytes: u64,
    /// Free VRAM reserved as safety headroom on top of device allocations (512 MiB).
    pub safety_headroom_bytes: u64,
}

impl GpuMemoryBreakdown {
    /// Estimated device allocation in bytes, excluding safety headroom.
    pub fn device_bytes(&self) -> u64 {
        self.regret_strategy_bytes
            + self.reach_bytes
            + self.cfv_bytes
            + self.tables_bytes
            + self.read_buffers_bytes
    }

    /// Estimated device allocation plus safety headroom (matches `HuGpuBytes::total()`).
    pub fn total_with_headroom_bytes(&self) -> u64 {
        self.device_bytes() + self.safety_headroom_bytes
    }
}

/// Grouping details when `mode` is [`GpuExecutionMode::TurnGrouping`] or
/// [`GpuExecutionMode::RiverGrouping`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuGroupingPlan {
    /// `"turn"` for flop-root trees, `"river"` for turn-root trees.
    pub street: String,
    /// Number of first-layer card groups.
    pub total_groups: usize,
    /// Total representative first-layer cards partitioned across groups.
    pub total_cards: usize,
    /// Card count in each group (e.g. `[16, 16, 15]`).
    pub cards_per_group: Vec<usize>,
    /// Exact card names in each group (e.g. `[["2c", "2d", ...], ...]`).
    pub groups: Vec<Vec<String>>,
    /// Device VRAM before grouping (Terminal Scratch resident layout, excluding headroom).
    pub before_device_bytes: u64,
    /// Total VRAM before grouping (Terminal Scratch resident layout, including headroom).
    pub before_total_bytes: u64,
    /// Device VRAM after grouping (excluding headroom).
    pub after_device_bytes: u64,
    /// Total VRAM after grouping (including headroom).
    pub after_total_bytes: u64,
    /// Device VRAM saved by grouping alone (`before_device_bytes - after_device_bytes`).
    pub saved_by_grouping_bytes: u64,
    /// Percentage of `before_device_bytes` saved by grouping alone.
    pub saved_by_grouping_pct: f64,
}

/// Host System RAM and storage/compression metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemRamInfo {
    /// Estimated CPU solver arena RAM in bytes (for active storage mode and algorithm).
    pub solver_arena_bytes: u64,
    /// Estimated tree structure RAM in bytes.
    pub tree_bytes: u64,
    /// CPU storage mode identifier: `"compressed_i16"` or `"f32"`.
    pub cpu_storage_mode: String,
    /// Human-readable CPU storage label: `"Compressed 16-bit"` or `"FP32"`.
    pub cpu_storage_label: String,
    /// GPU storage precision label (GpuSolver always uses FP32 arenas).
    pub gpu_storage_precision: String,
    /// GPU action arena packing: `"compact"` or `"full"`.
    pub gpu_arena_packing: String,
    /// Whether suit isomorphism is active for this analysis.
    pub suit_isomorphism: bool,
    /// Concise note distinguishing CPU compression, GPU grouping, and save-file compression.
    pub compression_note: String,
}

/// Complete read-only GPU memory & execution plan analysis for a 2-player postflop spot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuMemoryAnalysis {
    /// Always `true`: values are pre-solve estimates; actual plan depends on live VRAM at Solve start.
    pub estimated: bool,
    /// GPU device snapshot, or `None` when GPU/CUDA is unavailable or CPU-only build.
    pub gpu: Option<GpuDeviceSnapshot>,
    /// Execution mode selected by `GpuSolver::new_auto()`.
    pub mode: GpuExecutionMode,
    /// Human-readable mode label.
    pub mode_label: String,
    /// Whether `GpuSolver::new_auto()` admits a GPU layout (false for `cpu_fallback` / `unavailable`).
    pub fits_budget: bool,
    /// True when `gpu` is present and `planned_total_bytes > gpu.budget_bytes` (including
    /// over-budget `full_resident` admitted by legacy `new_with_budget` which omits tables).
    pub exceeds_budget: bool,
    /// Remaining budget bytes (`budget_bytes.saturating_sub(planned_total_bytes)`), or `None` if no GPU.
    pub remaining_budget_bytes: Option<u64>,
    /// Bytes over budget (`planned_total_bytes.saturating_sub(budget_bytes)`), or `None` if no GPU.
    pub over_budget_bytes: Option<u64>,
    /// Percentage over budget (`over_budget_bytes / budget_bytes * 100`), or `None` if no GPU.
    pub over_budget_pct: Option<f64>,
    /// Explicit warning message when `exceeds_budget` is `true`, else `None`.
    pub budget_warning: Option<String>,
    /// Reason for CPU fallback or unavailability, if any.
    pub fallback_reason: Option<String>,
    /// Full Resident estimated device allocation in bytes (excluding headroom).
    pub full_resident_device_bytes: u64,
    /// Full Resident total bytes including safety headroom.
    pub full_resident_total_bytes: u64,
    /// Planned layout estimated device allocation in bytes (excluding headroom).
    pub planned_device_bytes: u64,
    /// Planned layout total bytes including safety headroom.
    pub planned_total_bytes: u64,
    /// Minimum possible GPU layout estimated device allocation in bytes (excluding headroom).
    pub minimum_device_bytes: u64,
    /// Minimum possible GPU layout total bytes including safety headroom.
    pub minimum_total_bytes: u64,
    /// Safety headroom bytes reserved by the budget check (512 MiB).
    pub safety_headroom_bytes: u64,
    /// Device VRAM saved vs Full Resident (`full_resident_device_bytes - planned_device_bytes`).
    pub vram_saved_bytes: u64,
    /// Percentage of Full Resident device VRAM saved.
    pub vram_saved_pct: f64,
    /// Planned total (including headroom) as a percentage of `gpu.budget_bytes`, or `None` if no GPU.
    pub budget_usage_pct: Option<f64>,
    /// Detailed memory breakdown for the planned layout (or Full Resident when unavailable).
    pub breakdown: GpuMemoryBreakdown,
    /// Grouping plan when `mode` is `TurnGrouping` or `RiverGrouping`, else `None`.
    pub grouping: Option<GpuGroupingPlan>,
    /// Host System RAM & storage/compression metadata.
    pub system_ram: SystemRamInfo,
}

/// Solver settings needed to analyze a [`Spot`] without requiring a constructed [`Solver`].
#[derive(Clone, Debug)]
pub struct GpuAnalysisInput {
    pub storage: Storage,
    pub algo: Algorithm,
    pub use_isomorphism: bool,
    pub has_locks: bool,
    pub has_fits: bool,
    pub rnr_villain: Option<usize>,
    /// Lock + fit payload bytes beyond [`PAYLOAD_PLACEHOLDER`] (0 for a fresh spot).
    pub extra_payload_bytes: u64,
}

impl GpuAnalysisInput {
    /// Settings for a fresh spot with no node locks, fits, or "trust the read".
    pub fn for_spot(storage: Storage, algo: Algorithm, use_isomorphism: bool) -> Self {
        Self {
            storage,
            algo,
            use_isomorphism,
            has_locks: false,
            has_fits: false,
            rnr_villain: None,
            extra_payload_bytes: 0,
        }
    }

    /// Extract exact settings from a live [`Solver`].
    pub fn from_solver(solver: &Solver) -> Self {
        let lock_bytes = solver.locks.values().map(Vec::len).sum::<usize>().max(1) as u64 * 4;
        let fit_bytes = solver.fit_entries().len().max(1) as u64 * (FIT_STRIDE as u64 + 2) * 4;
        let extra_payload_bytes = (lock_bytes + fit_bytes).saturating_sub(PAYLOAD_PLACEHOLDER);
        Self {
            storage: solver.storage,
            algo: solver.algo,
            use_isomorphism: solver.use_isomorphism,
            has_locks: !solver.locks.is_empty(),
            has_fits: solver.has_fits(),
            rnr_villain: solver.rnr_active().map(|r| r.villain),
            extra_payload_bytes,
        }
    }
}

fn pct(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64 * 100.0
    }
}

fn parity_max(widths: &[usize]) -> [usize; 2] {
    let mut m = [0usize; 2];
    for (l, &w) in widths.iter().enumerate() {
        m[l % 2] = m[l % 2].max(w);
    }
    m
}

/// Exact `GpuPlan` + `HuLayout` metrics computed in ONE streaming DFS pass with
/// O(depth + 52) working memory (no per-node Vecs, no river table copies).
struct StreamedMetrics {
    nh: [usize; 2],
    nh_max: usize,
    compact_arena_elements: [usize; 2],
    reach_blocks: [usize; 2],
    cfv_blocks_resident: usize,
    cfv_blocks_scratch: usize,
    table_bytes: u64,
    /// Lightweight `HuLayout` (empty `seg`/`level`) reusing `HuLayout`'s exact
    /// `grouped_staging`, `chunks`, and `group_cards` methods.
    layout: HuLayout,
}

fn collect_plan_metrics(spot: &Spot, use_iso: bool) -> StreamedMetrics {
    let n = spot.tree.nodes.len();
    let nh = [spot.hands[0].len(), spot.hands[1].len()];
    let nh_max = nh[0].max(nh[1]);
    let iso_active = use_iso && spot.suit_perms.len() > 1;

    let mut arena_elements = [0usize; 2];
    let mut widths_res: Vec<usize> = Vec::with_capacity(32);
    let mut widths_ts: Vec<usize> = Vec::with_capacity(32);
    let mut num_terminals = 0usize;

    let mut root_owners = [0usize; 2];
    let mut root_width: Vec<usize> = Vec::with_capacity(16);
    let mut card_owners = vec![[0usize; 2]; 52];
    let mut card_width: Vec<Vec<usize>> = vec![Vec::new(); 52];
    let mut num_roots = 0usize;

    // Scalar work-list lengths for `table_bytes()`.
    let mut action_count = 0usize;
    let mut chance_node_count = 0usize;
    let mut chance_edge_count = 0usize;
    let mut fold_count = 0usize;
    let mut show_count = 0usize;
    let mut cc_len = 0usize;

    // Track distinct river table keys reached (at most 52*52 = 2704 bytes).
    let mut seen_river = vec![false; spot.river.entries.len()];

    struct Frame {
        node: u32,
        level: u32,
        seg: u8,
        seg_level: u32,
        dealt: Dealt,
        owns: [bool; 2],
    }

    let mut stack = Vec::with_capacity(64);
    stack.push(Frame {
        node: 0,
        level: 0,
        seg: 0,
        seg_level: 0,
        dealt: Dealt::default(),
        owns: [true, true], // root 0 owns reach slot 0 for both players
    });

    while let Some(it) = stack.pop() {
        let ni = it.node as usize;
        let node = &spot.tree.nodes[ni];
        let l = it.level as usize;
        let sl = it.seg_level as usize;

        if widths_ts.len() <= l {
            widths_ts.resize(l + 1, 0);
        }
        widths_ts[l] += 1;

        if it.seg == 0 {
            if root_width.len() <= sl {
                root_width.resize(sl + 1, 0);
            }
            root_width[sl] += 1;
        } else if sl == 0 {
            num_roots += 1;
        } else {
            let cw = &mut card_width[it.seg as usize - 1];
            if cw.len() <= sl {
                cw.resize(sl + 1, 0);
            }
            cw[sl] += 1;
        }

        for p in 0..2 {
            if it.owns[p] {
                if it.seg == 0 {
                    root_owners[p] += 1;
                } else {
                    card_owners[it.seg as usize - 1][p] += 1;
                }
            }
        }

        match node.kind {
            KIND_ACTION => {
                action_count += 1;
                if widths_res.len() <= l {
                    widths_res.resize(l + 1, 0);
                }
                widths_res[l] += 1;
                let actor = node.player as usize;
                arena_elements[actor] += node.num_children as usize * nh[actor];
                let child_owns = [actor == 0, actor == 1];
                let start = node.children_start as usize;
                for a in 0..node.num_children as usize {
                    let child = spot.tree.children[start + a];
                    stack.push(Frame {
                        node: child,
                        level: it.level + 1,
                        seg: it.seg,
                        seg_level: it.seg_level + 1,
                        dealt: it.dealt,
                        owns: child_owns,
                    });
                }
            }
            KIND_CHANCE => {
                chance_node_count += 1;
                if widths_res.len() <= l {
                    widths_res.resize(l + 1, 0);
                }
                widths_res[l] += 1;
                let (perm_buf, perm_len) = if iso_active {
                    spot.perms_fixing_buf(&it.dealt)
                } else {
                    let mut b = [0usize; 24];
                    b[0] = 0;
                    (b, 1)
                };
                let valid_perms = &perm_buf[..perm_len];
                let start = node.children_start as usize;
                for c in 0..52u8 {
                    let child = spot.tree.children[start + c as usize];
                    if child == SENTINEL || it.dealt.contains(c) {
                        continue;
                    }
                    cc_len += 1;
                    let mut rep = c;
                    for &k in valid_perms {
                        let pc = permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                        }
                    }
                    if c == rep {
                        chance_edge_count += 1;
                        let (child_seg, child_seg_level) = if it.seg == 0 {
                            (1 + c, 0)
                        } else {
                            (it.seg, it.seg_level + 1)
                        };
                        stack.push(Frame {
                            node: child,
                            level: it.level + 1,
                            seg: child_seg,
                            seg_level: child_seg_level,
                            dealt: it.dealt.push(c),
                            owns: [true, true], // chance edges rewrite both players' reach
                        });
                    }
                }
            }
            KIND_TERM_FOLD => {
                fold_count += 1;
                num_terminals += 1;
            }
            KIND_TERM_SHOWDOWN => {
                show_count += 1;
                num_terminals += 1;
                seen_river[spot.river.key(&it.dealt)] = true;
            }
            _ => unreachable!("unknown node kind"),
        }
    }

    // Exact 5% arena-packing threshold from `GpuPlan::build_with`.
    let full_elements = spot.tree.data_size[0] + spot.tree.data_size[1];
    let packed_elements = (arena_elements[0] + arena_elements[1]) as u64;
    if full_elements - packed_elements < full_elements / 20 {
        arena_elements = [
            spot.tree.data_size[0] as usize,
            spot.tree.data_size[1] as usize,
        ];
    }

    let mut reach_blocks = root_owners;
    for co in &card_owners {
        reach_blocks[0] += co[0];
        reach_blocks[1] += co[1];
    }

    let pm_res = parity_max(&widths_res);
    let cfv_blocks_resident = pm_res[0] + pm_res[1] + num_terminals;
    let pm_ts = parity_max(&widths_ts);
    let cfv_blocks_scratch = pm_ts[0] + pm_ts[1];

    // Exact `GpuPlan::table_bytes()` formula without materializing any device vectors.
    let n_u64 = n as u64;
    let w = |len: usize| len as u64 * 4;
    let payoff_len = if spot.icm.is_some() { 2 * n } else { n };
    let per_node = n_u64 * (4 + 4 + 8 + 4 + 4 + 4 + 8 + 8 + 4 + 16) + w(payoff_len * 3);
    let hand_perm_len0 = spot.hand_perm[0].len() * nh[0];
    let hand_perm_len1 = spot.hand_perm[1].len() * nh[1];
    let lists = w(action_count
        + chance_edge_count * 3
        + chance_node_count
        + fold_count
        + show_count
        + spot.tree.children.len()
        + cc_len * 3
        + hand_perm_len0
        + hand_perm_len1);
    let mut hands_bytes = 0u64;
    let mut river_bytes = 0u64;
    for p in 0..2 {
        hands_bytes += nh[p] as u64 * 24 + w(53 + 2 * nh[p]);
    }
    for (key, &seen) in seen_river.iter().enumerate() {
        if !seen {
            continue;
        }
        let eval = spot.river.entries[key].as_deref().expect("river eval");
        for p in 0..2 {
            let len = eval.sorted[p].len();
            // riv_off (1) + riv_cnt (1) + riv_sorted_idx (len) + riv_lower (len)
            // + riv_upper (len) + riv_card_off (53) + riv_card_pos (2 * len)
            river_bytes += w(55 + 5 * len);
        }
    }
    let scalars = w(1 + 48 + 2 + 3 + 4 * nh_max);
    let table_bytes = per_node + lists + hands_bytes + river_bytes + scalars;

    let cards: Vec<u8> = (0..52u8)
        .filter(|&c| card_owners[c as usize] != [0, 0])
        .collect();
    let layout = HuLayout {
        seg: Vec::new(),
        level: Vec::new(),
        cards,
        root_owners,
        root_width,
        card_owners,
        card_width,
        num_roots,
        nh,
        small: false,
    };

    StreamedMetrics {
        nh,
        nh_max,
        compact_arena_elements: arena_elements,
        reach_blocks,
        cfv_blocks_resident,
        cfv_blocks_scratch,
        table_bytes,
        layout,
    }
}

fn read_buffer_bytes(
    spot: &Spot,
    metrics: &StreamedMetrics,
    full_arenas: bool,
    rnr_villain: Option<usize>,
) -> u64 {
    rnr_villain.map_or(0, |v| {
        let elements = if full_arenas {
            spot.tree.data_size[v]
        } else {
            metrics.compact_arena_elements[v] as u64
        };
        (metrics.reach_blocks[v] * metrics.nh[v]) as u64 * 4 + elements * 8
    })
}

/// Analyze GPU VRAM requirements and the exact execution plan that
/// `GpuSolver::new_auto()` will choose for `solver` under `gpu`.
pub fn analyze_solver_gpu_memory(
    solver: &Solver,
    gpu: Option<GpuDeviceSnapshot>,
) -> GpuMemoryAnalysis {
    let input = GpuAnalysisInput::from_solver(solver);
    analyze_hu_gpu_memory(&solver.spot, &input, gpu)
}

/// Pure-CPU, read-only GPU VRAM & execution plan analyzer for a 2-player postflop [`Spot`].
///
/// Mirrors `GpuSolver::new_auto()` -> `new_with_budget()` -> `with_options(low_memory_options)`
/// -> `choose_layout()` / `HuLayout::group_cards()` using consistent accounting across
/// Full Resident, Planned, Minimum, and Saved VRAM without double-counting safety headroom.
pub fn analyze_hu_gpu_memory(
    spot: &Spot,
    input: &GpuAnalysisInput,
    gpu: Option<GpuDeviceSnapshot>,
) -> GpuMemoryAnalysis {
    let headroom = gpu
        .as_ref()
        .map_or(GPU_SAFETY_HEADROOM_BYTES, |g| g.headroom_bytes);
    let budget = gpu.as_ref().map_or(u64::MAX, |g| g.budget_bytes);
    let f32_store = input.storage == Storage::F32;

    // 1. Single streaming pass over the tree for both resident & terminal-scratch metrics + layout.
    let m = collect_plan_metrics(spot, input.use_isomorphism);
    let tables = m.table_bytes + input.extra_payload_bytes;
    let ds = spot.tree.data_size;
    let full_arenas_bytes = (ds[0] + ds[1]) * 8;
    let compact_arenas_bytes =
        (m.compact_arena_elements[0] + m.compact_arena_elements[1]) as u64 * 8;
    let reach_res = (m.reach_blocks[0] * m.nh[0] + m.reach_blocks[1] * m.nh[1]) as u64 * 4;
    let cfv_res = (m.cfv_blocks_resident * m.nh_max) as u64 * 4;
    let staging_res = reach_res + cfv_res;

    // Exact `choose_layout` legacy=true full-arena selection rule:
    // check_tables = 0 for legacy `new_with_budget`.
    let full_res = f32_store && staging_res + full_arenas_bytes + headroom <= budget;
    let arenas_res = if full_res {
        full_arenas_bytes
    } else {
        compact_arenas_bytes
    };
    let read_res = read_buffer_bytes(spot, &m, full_res, input.rnr_villain);

    let full_resident_bd = GpuMemoryBreakdown {
        regret_strategy_bytes: arenas_res,
        reach_bytes: reach_res,
        cfv_bytes: cfv_res,
        tables_bytes: tables,
        read_buffers_bytes: read_res,
        safety_headroom_bytes: headroom,
    };

    // Exact `new_with_budget` acceptance check (legacy_budget = true omits tables).
    let legacy_resident_need = staging_res + arenas_res + read_res + headroom;

    let low_mem_blocker = if input.has_locks {
        Some("node locks")
    } else if input.has_fits {
        Some("least-exploitable fits")
    } else if input.rnr_villain.is_some() {
        Some("trust the read")
    } else {
        None
    };

    // 2. Terminal Scratch & minimum-VRAM layout (when not blocked by locks/fits/rnr).
    let (ts_bd, ts_bd_compact, ts_full, minimum_bd) = if low_mem_blocker.is_some() {
        (None, None, false, full_resident_bd)
    } else {
        let cfv_ts = (m.cfv_blocks_scratch * m.nh_max) as u64 * 4;
        let staging_ts = reach_res + cfv_ts;

        // Exact `choose_layout` legacy=false full-arena selection rule (includes tables).
        let full_ts = f32_store && staging_ts + full_arenas_bytes + tables + headroom <= budget;
        let arenas_ts = if full_ts {
            full_arenas_bytes
        } else {
            compact_arenas_bytes
        };
        let ts_bd = GpuMemoryBreakdown {
            regret_strategy_bytes: arenas_ts,
            reach_bytes: reach_res,
            cfv_bytes: cfv_ts,
            tables_bytes: tables,
            read_buffers_bytes: 0,
            safety_headroom_bytes: headroom,
        };
        let ts_bd_compact = GpuMemoryBreakdown {
            regret_strategy_bytes: compact_arenas_bytes,
            ..ts_bd
        };

        let min_bd = if m.layout.cards.is_empty() {
            ts_bd_compact
        } else {
            let singles = m.layout.chunks(1);
            let (r_min, c_min) = m.layout.grouped_staging(&singles);
            let singles_bd = GpuMemoryBreakdown {
                regret_strategy_bytes: compact_arenas_bytes,
                reach_bytes: r_min,
                cfv_bytes: c_min,
                tables_bytes: tables,
                read_buffers_bytes: 0,
                safety_headroom_bytes: headroom,
            };
            if singles_bd.total_with_headroom_bytes() < ts_bd_compact.total_with_headroom_bytes() {
                singles_bd
            } else {
                ts_bd_compact
            }
        };
        (Some(ts_bd), Some(ts_bd_compact), full_ts, min_bd)
    };

    // 3. Select execution mode mirroring `GpuSolver::new_auto()`.
    let (mode, fits_budget, fallback_reason, planned_bd, grouping, gpu_arena_packing) =
        if gpu.is_none() {
            let reason = if input.algo == Algorithm::PcfrPlus {
                "GPU unavailable (CPU-only build or no CUDA device); PCFR+ runs on CPU"
            } else {
                "GPU unavailable (CPU-only build or no CUDA device)"
            };
            (
                GpuExecutionMode::Unavailable,
                false,
                Some(reason.to_string()),
                full_resident_bd,
                None,
                if full_res { "full" } else { "compact" },
            )
        } else if input.algo == Algorithm::PcfrPlus {
            (
                GpuExecutionMode::CpuFallback,
                false,
                Some("GPU solver supports DCFR and CFR+ only (PCFR+ runs on CPU)".to_string()),
                minimum_bd,
                None,
                "compact",
            )
        } else if legacy_resident_need <= budget {
            (
                GpuExecutionMode::FullResident,
                true,
                None,
                full_resident_bd,
                None,
                if full_res { "full" } else { "compact" },
            )
        } else if let Some(why) = low_mem_blocker {
            (
                GpuExecutionMode::CpuFallback,
                false,
                Some(format!(
                    "Full Resident needs ~{:.0} MB (budget {:.0} MB); low-memory GPU layouts are unavailable with {why}",
                    full_resident_bd.total_with_headroom_bytes() as f64 / 1e6,
                    budget as f64 / 1e6,
                )),
                full_resident_bd,
                None,
                if full_res { "full" } else { "compact" },
            )
        } else {
            let ts_bd = ts_bd.expect("ts_bd built when unblocked");
            let ts_bd_compact = ts_bd_compact.expect("ts_bd_compact built when unblocked");
            if ts_bd.total_with_headroom_bytes() <= budget {
                (
                    GpuExecutionMode::TerminalScratch,
                    true,
                    None,
                    ts_bd,
                    None,
                    if ts_full { "full" } else { "compact" },
                )
            } else if m.layout.cards.is_empty() {
                (
                    GpuExecutionMode::CpuFallback,
                    false,
                    Some(format!(
                        "Minimum GPU layout needs ~{:.0} MB (budget {:.0} MB); river trees have no chance layer to group",
                        minimum_bd.total_with_headroom_bytes() as f64 / 1e6,
                        budget as f64 / 1e6,
                    )),
                    minimum_bd,
                    None,
                    "compact",
                )
            } else {
                let fixed =
                    ts_bd_compact.regret_strategy_bytes + ts_bd_compact.tables_bytes + headroom;
                let singles = m.layout.chunks(1);
                let grouped_cards = budget
                    .checked_sub(fixed)
                    .and_then(|scratch| m.layout.group_cards(scratch))
                    .or_else(|| {
                        let (r, c) = m.layout.grouped_staging(&singles);
                        (fixed + r + c <= budget).then_some(singles)
                    });
                if let Some(groups) = grouped_cards {
                    let (r_g, c_g) = m.layout.grouped_staging(&groups);
                    let grouped_bd = GpuMemoryBreakdown {
                        regret_strategy_bytes: ts_bd_compact.regret_strategy_bytes,
                        reach_bytes: r_g,
                        cfv_bytes: c_g,
                        tables_bytes: ts_bd_compact.tables_bytes,
                        read_buffers_bytes: 0,
                        safety_headroom_bytes: headroom,
                    };
                    let is_flop = spot.board.len() == 3;
                    let exec_mode = if is_flop {
                        GpuExecutionMode::TurnGrouping
                    } else {
                        GpuExecutionMode::RiverGrouping
                    };
                    let street = if is_flop { "turn" } else { "river" };
                    let cards_per_group: Vec<usize> = groups.iter().map(Vec::len).collect();
                    let total_cards: usize = cards_per_group.iter().sum();
                    let group_names: Vec<Vec<String>> = groups
                        .iter()
                        .map(|g| g.iter().map(|&c| card_to_string(c)).collect())
                        .collect();
                    let before_dev = ts_bd_compact.device_bytes();
                    let after_dev = grouped_bd.device_bytes();
                    let saved_grp = before_dev.saturating_sub(after_dev);
                    let grouping_plan = GpuGroupingPlan {
                        street: street.to_string(),
                        total_groups: groups.len(),
                        total_cards,
                        cards_per_group,
                        groups: group_names,
                        before_device_bytes: before_dev,
                        before_total_bytes: ts_bd_compact.total_with_headroom_bytes(),
                        after_device_bytes: after_dev,
                        after_total_bytes: grouped_bd.total_with_headroom_bytes(),
                        saved_by_grouping_bytes: saved_grp,
                        saved_by_grouping_pct: pct(saved_grp, before_dev),
                    };
                    (
                        exec_mode,
                        true,
                        None,
                        grouped_bd,
                        Some(grouping_plan),
                        "compact",
                    )
                } else {
                    (
                        GpuExecutionMode::CpuFallback,
                        false,
                        Some(format!(
                            "Minimum GPU layout needs ~{:.0} MB (budget {:.0} MB) even one card at a time",
                            minimum_bd.total_with_headroom_bytes() as f64 / 1e6,
                            budget as f64 / 1e6,
                        )),
                        minimum_bd,
                        None,
                        "compact",
                    )
                }
            }
        };

    // 4. Assemble consistent top-level accounting (headroom counted ONCE).
    let full_resident_device_bytes = full_resident_bd.device_bytes();
    let full_resident_total_bytes = full_resident_bd.total_with_headroom_bytes();
    let planned_device_bytes = planned_bd.device_bytes();
    let planned_total_bytes = planned_bd.total_with_headroom_bytes();
    let minimum_device_bytes = minimum_bd.device_bytes();
    let minimum_total_bytes = minimum_bd.total_with_headroom_bytes();

    let vram_saved_bytes = full_resident_device_bytes.saturating_sub(planned_device_bytes);
    let vram_saved_pct = pct(vram_saved_bytes, full_resident_device_bytes);

    let (
        exceeds_budget,
        remaining_budget_bytes,
        over_budget_bytes,
        over_budget_pct,
        budget_usage_pct,
        budget_warning,
    ) = match &gpu {
        None => (false, None, None, None, None, None),
        Some(g) => {
            let exceeds = planned_total_bytes > g.budget_bytes;
            let remaining = g.budget_bytes.saturating_sub(planned_total_bytes);
            let over = planned_total_bytes.saturating_sub(g.budget_bytes);
            let usage_pct = if g.budget_bytes == 0 {
                None
            } else {
                Some(planned_total_bytes as f64 / g.budget_bytes as f64 * 100.0)
            };
            let over_pct = if g.budget_bytes == 0 {
                None
            } else {
                Some(over as f64 / g.budget_bytes as f64 * 100.0)
            };
            let warning = if exceeds {
                if mode == GpuExecutionMode::FullResident {
                    Some(
                        "Estimated memory exceeds the available budget (legacy Full Resident admission omits read-only tables). Actual GPU allocation may fail."
                            .to_string(),
                    )
                } else {
                    Some(
                        "Estimated memory exceeds the available budget. Actual GPU allocation may fail."
                            .to_string(),
                    )
                }
            } else {
                None
            };
            (
                exceeds,
                Some(remaining),
                Some(over),
                over_pct,
                usage_pct,
                warning,
            )
        }
    };

    let (cpu_storage_mode, cpu_storage_label) = match input.storage {
        Storage::Compressed => ("compressed_i16", "Compressed 16-bit"),
        Storage::F32 => ("f32", "FP32"),
    };

    let system_ram = SystemRamInfo {
        solver_arena_bytes: spot.arena_bytes_for_algo(input.storage, input.algo),
        tree_bytes: spot.tree_bytes(),
        cpu_storage_mode: cpu_storage_mode.to_string(),
        cpu_storage_label: cpu_storage_label.to_string(),
        gpu_storage_precision: "FP32".to_string(),
        gpu_arena_packing: gpu_arena_packing.to_string(),
        suit_isomorphism: input.use_isomorphism,
        compression_note: COMPRESSION_NOTE.to_string(),
    };

    GpuMemoryAnalysis {
        estimated: true,
        gpu,
        mode,
        mode_label: mode.label().to_string(),
        fits_budget,
        exceeds_budget,
        remaining_budget_bytes,
        over_budget_bytes,
        over_budget_pct,
        budget_warning,
        fallback_reason,
        full_resident_device_bytes,
        full_resident_total_bytes,
        planned_device_bytes,
        planned_total_bytes,
        minimum_device_bytes,
        minimum_total_bytes,
        safety_headroom_bytes: headroom,
        vram_saved_bytes,
        vram_saved_pct,
        budget_usage_pct,
        breakdown: planned_bd,
        grouping,
        system_ram,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        parse_sizes, query::PostflopStats, tree::LineOp, LockMode, PathStep, SpotConfig,
        StreetSizing, TreeConfig,
    };

    #[cfg(feature = "gpu")]
    use crate::gpu::plan::{GpuPlan, PlanOptions};
    #[cfg(not(feature = "gpu"))]
    use super::plan::{GpuPlan, PlanOptions};

    fn test_spot(board: &str, stack: f64) -> Spot {
        let sizing = || StreetSizing {
            bet: parse_sizes("33,75").unwrap(),
            raise: parse_sizes("2.5x").unwrap(),
            donk: vec![],
        };
        Spot::new(SpotConfig {
            board: board.into(),
            range_oop: "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,AKo,AQo"
                .into(),
            range_ip:
                "AA,KK,QQ,JJ,TT,99,88,77,66,55,AKs,AQs,AJs,KQs,KJs,QJs,JTs,T9s,98s,87s,AKo,AQo"
                    .into(),
            tree: TreeConfig {
                starting_pot: 10.0,
                effective_stack: stack,
                oop: [sizing(), sizing(), sizing()],
                ip: [sizing(), sizing(), sizing()],
                ..Default::default()
            },
        })
        .unwrap()
    }

    fn mock_gpu(budget_bytes: u64) -> GpuDeviceSnapshot {
        GpuDeviceSnapshot {
            name: Some("Mock RTX 3090".into()),
            total_bytes: 24 * 1024 * 1024 * 1024,
            free_bytes: budget_bytes.saturating_add(GPU_SAFETY_HEADROOM_BYTES),
            budget_bytes,
            headroom_bytes: GPU_SAFETY_HEADROOM_BYTES,
        }
    }

    fn assert_accounting_invariants(a: &GpuMemoryAnalysis) {
        assert!(a.estimated);
        assert_eq!(a.breakdown.safety_headroom_bytes, a.safety_headroom_bytes);
        assert_eq!(a.breakdown.device_bytes(), a.planned_device_bytes);
        assert_eq!(
            a.breakdown.total_with_headroom_bytes(),
            a.planned_total_bytes
        );
        assert_eq!(
            a.full_resident_device_bytes + a.safety_headroom_bytes,
            a.full_resident_total_bytes
        );
        assert_eq!(
            a.planned_device_bytes + a.safety_headroom_bytes,
            a.planned_total_bytes
        );
        assert_eq!(
            a.minimum_device_bytes + a.safety_headroom_bytes,
            a.minimum_total_bytes
        );
        assert_eq!(
            a.vram_saved_bytes,
            a.full_resident_device_bytes
                .saturating_sub(a.planned_device_bytes)
        );
        assert!(a.planned_device_bytes <= a.full_resident_device_bytes);
        assert!(a.minimum_device_bytes <= a.full_resident_device_bytes);
        assert!(a.vram_saved_pct >= 0.0 && a.vram_saved_pct <= 100.0);

        match &a.gpu {
            None => {
                assert!(!a.exceeds_budget);
                assert!(a.remaining_budget_bytes.is_none());
                assert!(a.over_budget_bytes.is_none());
                assert!(a.over_budget_pct.is_none());
                assert!(a.budget_usage_pct.is_none());
                assert!(a.budget_warning.is_none());
            }
            Some(g) => {
                let exceeds = a.planned_total_bytes > g.budget_bytes;
                assert_eq!(a.exceeds_budget, exceeds);
                assert_eq!(
                    a.remaining_budget_bytes,
                    Some(g.budget_bytes.saturating_sub(a.planned_total_bytes))
                );
                assert_eq!(
                    a.over_budget_bytes,
                    Some(a.planned_total_bytes.saturating_sub(g.budget_bytes))
                );
                assert_eq!(a.budget_warning.is_some(), exceeds);
                if g.budget_bytes > 0 {
                    let usage = a.budget_usage_pct.unwrap();
                    let over_pct = a.over_budget_pct.unwrap();
                    if exceeds {
                        assert!(usage > 100.0);
                        assert!(((usage - 100.0) - over_pct).abs() < 1e-9);
                    } else {
                        assert!(usage <= 100.0);
                        assert_eq!(over_pct, 0.0);
                    }
                }
            }
        }

        if let Some(g) = &a.grouping {
            assert_eq!(g.total_groups, g.groups.len());
            assert_eq!(g.total_groups, g.cards_per_group.len());
            assert_eq!(g.total_cards, g.cards_per_group.iter().sum::<usize>());
            for (cnt, cards) in g.cards_per_group.iter().zip(&g.groups) {
                assert_eq!(*cnt, cards.len());
                for card in cards {
                    assert_eq!(card.len(), 2, "card name should be 2 chars: {card}");
                }
            }
            assert_eq!(g.after_device_bytes, a.planned_device_bytes);
            assert_eq!(g.after_total_bytes, a.planned_total_bytes);
            assert_eq!(
                g.saved_by_grouping_bytes,
                g.before_device_bytes.saturating_sub(g.after_device_bytes)
            );
            assert_eq!(
                g.before_device_bytes + a.safety_headroom_bytes,
                g.before_total_bytes
            );
        }
    }

    #[test]
    fn small_tree_selects_full_resident() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let a = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        assert_accounting_invariants(&a);
        assert_eq!(a.mode, GpuExecutionMode::FullResident);
        assert_eq!(a.mode_label, "Full Resident");
        assert!(a.fits_budget);
        assert!(!a.exceeds_budget);
        assert!(a.remaining_budget_bytes.unwrap() > 0);
        assert_eq!(a.over_budget_bytes, Some(0));
        assert_eq!(a.over_budget_pct, Some(0.0));
        assert!(a.budget_warning.is_none());
        assert!(a.fallback_reason.is_none());
        assert!(a.grouping.is_none());
        assert_eq!(a.vram_saved_bytes, 0);
        assert_eq!(a.vram_saved_pct, 0.0);
        assert_eq!(a.system_ram.cpu_storage_mode, "compressed_i16");
        assert_eq!(a.system_ram.cpu_storage_label, "Compressed 16-bit");
        assert_eq!(a.system_ram.gpu_storage_precision, "FP32");
        assert_eq!(a.system_ram.gpu_arena_packing, "compact");
        assert!(a.budget_usage_pct.unwrap() > 0.0 && a.budget_usage_pct.unwrap() < 100.0);
    }

    #[test]
    fn over_budget_full_resident_flags_exceeds_budget_and_warning() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let ref_a = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        let legacy_need = ref_a.breakdown.regret_strategy_bytes
            + ref_a.breakdown.reach_bytes
            + ref_a.breakdown.cfv_bytes
            + ref_a.safety_headroom_bytes;
        assert!(
            ref_a.full_resident_total_bytes > legacy_need,
            "tables must be non-zero"
        );

        // Budget == legacy_need: legacy `new_with_budget` admits Full Resident,
        // but total (including tables) exceeds budget!
        let over = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(legacy_need)));
        assert_accounting_invariants(&over);
        assert_eq!(over.mode, GpuExecutionMode::FullResident);
        assert!(over.fits_budget);
        assert!(over.exceeds_budget);
        assert_eq!(over.remaining_budget_bytes, Some(0));
        assert_eq!(over.over_budget_bytes, Some(over.breakdown.tables_bytes));
        assert!(over.over_budget_pct.unwrap() > 0.0);
        assert!(over.budget_usage_pct.unwrap() > 100.0);
        assert!(over
            .budget_warning
            .as_deref()
            .unwrap()
            .contains("exceeds the available budget"));

        // Exact 100.0% boundary: budget == full_resident_total_bytes -> NOT over budget.
        let exact =
            analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(ref_a.full_resident_total_bytes)));
        assert_accounting_invariants(&exact);
        assert_eq!(exact.mode, GpuExecutionMode::FullResident);
        assert!(!exact.exceeds_budget);
        assert_eq!(exact.remaining_budget_bytes, Some(0));
        assert_eq!(exact.over_budget_bytes, Some(0));
        assert!((exact.budget_usage_pct.unwrap() - 100.0).abs() < 1e-9);
        assert!(exact.budget_warning.is_none());

        // 1 byte below full_resident_total_bytes (still >= legacy_need) -> over budget by 1 byte.
        let one_short = analyze_hu_gpu_memory(
            &spot,
            &input,
            Some(mock_gpu(ref_a.full_resident_total_bytes - 1)),
        );
        assert_accounting_invariants(&one_short);
        assert_eq!(one_short.mode, GpuExecutionMode::FullResident);
        assert!(one_short.exceeds_budget);
        assert_eq!(one_short.over_budget_bytes, Some(1));
    }

    #[test]
    fn over_full_budget_selects_terminal_scratch() {
        let spot = test_spot("Qs7h2dKh", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let full = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        let legacy_need = full.breakdown.regret_strategy_bytes
            + full.breakdown.reach_bytes
            + full.breakdown.cfv_bytes
            + full.safety_headroom_bytes;

        let ts = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(legacy_need - 1)));
        assert_accounting_invariants(&ts);
        assert_eq!(ts.mode, GpuExecutionMode::TerminalScratch);
        assert_eq!(ts.mode_label, "Terminal Scratch");
        assert!(ts.fits_budget);
        assert!(!ts.exceeds_budget);
        assert!(ts.grouping.is_none());
        assert!(ts.planned_device_bytes < full.full_resident_device_bytes);
        assert!(ts.vram_saved_bytes > 0);
        assert!(ts.vram_saved_pct > 0.0);
        assert!(ts.breakdown.cfv_bytes < full.breakdown.cfv_bytes);
    }

    #[test]
    fn over_terminal_scratch_selects_turn_grouping_on_flop() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let full = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        let legacy_need = full.breakdown.regret_strategy_bytes
            + full.breakdown.reach_bytes
            + full.breakdown.cfv_bytes
            + full.safety_headroom_bytes;
        let below_full = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(legacy_need - 1)));
        let grouped_budget = if below_full.mode == GpuExecutionMode::TerminalScratch {
            below_full.planned_total_bytes - 1
        } else {
            legacy_need - 1
        };

        let grouped = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(grouped_budget)));
        assert_accounting_invariants(&grouped);
        assert_eq!(grouped.mode, GpuExecutionMode::TurnGrouping);
        assert_eq!(grouped.mode_label, "Turn Grouping");
        assert!(grouped.fits_budget);
        assert!(!grouped.exceeds_budget);
        let g = grouped.grouping.as_ref().expect("grouping details present");
        assert_eq!(g.street, "turn");
        assert!(g.total_groups >= 2);
        assert!(g.total_cards > 0);
        assert!(g.saved_by_grouping_bytes > 0);
        assert!(grouped.planned_total_bytes <= grouped_budget);
    }

    #[test]
    fn over_terminal_scratch_selects_river_grouping_on_turn() {
        let spot = test_spot("Qs7h2dKh", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let full = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        let legacy_need = full.breakdown.regret_strategy_bytes
            + full.breakdown.reach_bytes
            + full.breakdown.cfv_bytes
            + full.safety_headroom_bytes;
        let ts = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(legacy_need - 1)));
        assert_eq!(ts.mode, GpuExecutionMode::TerminalScratch);

        let grouped =
            analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(ts.planned_total_bytes - 1)));
        assert_accounting_invariants(&grouped);
        assert_eq!(grouped.mode, GpuExecutionMode::RiverGrouping);
        assert_eq!(grouped.mode_label, "River Grouping");
        assert!(grouped.fits_budget);
        assert!(!grouped.exceeds_budget);
        let g = grouped.grouping.as_ref().expect("grouping details present");
        assert_eq!(g.street, "river");
        assert!(g.total_groups >= 2);
        assert!(g.total_cards > 0);
        assert!(g.saved_by_grouping_bytes > 0);
    }

    #[test]
    fn below_minimum_selects_cpu_fallback() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let full = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));

        let at_min = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(full.minimum_total_bytes)));
        assert_accounting_invariants(&at_min);
        assert_eq!(at_min.mode, GpuExecutionMode::TurnGrouping);
        assert!(at_min.fits_budget);
        assert!(!at_min.exceeds_budget);

        let fb = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(full.minimum_total_bytes - 1)));
        assert_accounting_invariants(&fb);
        assert_eq!(fb.mode, GpuExecutionMode::CpuFallback);
        assert_eq!(fb.mode_label, "CPU Fallback");
        assert!(!fb.fits_budget);
        assert!(fb.exceeds_budget);
        assert!(fb.grouping.is_none());
        assert!(fb
            .fallback_reason
            .as_deref()
            .unwrap()
            .contains("one card at a time"));
        assert_eq!(fb.planned_total_bytes, fb.minimum_total_bytes);
        assert!(fb.budget_usage_pct.unwrap() > 100.0);
    }

    #[test]
    fn unavailable_gpu_snapshot_none() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::F32, Algorithm::Dcfr, true);
        let a = analyze_hu_gpu_memory(&spot, &input, None);
        assert_accounting_invariants(&a);
        assert_eq!(a.mode, GpuExecutionMode::Unavailable);
        assert_eq!(a.mode_label, "Unavailable (CPU-only)");
        assert!(!a.fits_budget);
        assert!(!a.exceeds_budget);
        assert!(a.gpu.is_none());
        assert!(a.budget_usage_pct.is_none());
        assert!(a.grouping.is_none());
        assert!(a.fallback_reason.is_some());
        assert_eq!(a.system_ram.cpu_storage_mode, "f32");
        assert_eq!(a.system_ram.cpu_storage_label, "FP32");
        assert_eq!(a.system_ram.gpu_arena_packing, "full");
        assert!(a.full_resident_device_bytes > 0);
        assert!(a.minimum_device_bytes < a.full_resident_device_bytes);
    }

    #[test]
    fn locked_solver_disallows_low_memory_and_falls_back_to_cpu() {
        let spot = Arc::new(test_spot("KsQs2d", 40.0));
        let mut solver = Solver::with_storage(spot, Storage::Compressed);
        solver
            .lock_node(&[], LockMode::Freeze, "root".into())
            .unwrap();

        let full = analyze_solver_gpu_memory(&solver, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        assert_accounting_invariants(&full);
        assert_eq!(full.mode, GpuExecutionMode::FullResident);
        assert_eq!(full.minimum_total_bytes, full.full_resident_total_bytes);

        let legacy_need = full.breakdown.regret_strategy_bytes
            + full.breakdown.reach_bytes
            + full.breakdown.cfv_bytes
            + full.safety_headroom_bytes;
        let fb = analyze_solver_gpu_memory(&solver, Some(mock_gpu(legacy_need - 1)));
        assert_accounting_invariants(&fb);
        assert_eq!(fb.mode, GpuExecutionMode::CpuFallback);
        assert!(!fb.fits_budget);
        assert!(fb.fallback_reason.as_deref().unwrap().contains("node locks"));
    }

    #[test]
    fn pcfr_plus_falls_back_to_cpu() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::PcfrPlus, true);
        let a = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        assert_accounting_invariants(&a);
        assert_eq!(a.mode, GpuExecutionMode::CpuFallback);
        assert!(!a.fits_budget);
        assert!(a.fallback_reason.as_deref().unwrap().contains("PCFR+"));
    }

    #[test]
    fn river_tree_has_no_grouping_and_falls_back_below_terminal_scratch() {
        let spot = test_spot("KsQs2dJd7c", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let full = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        assert_accounting_invariants(&full);
        assert_eq!(full.mode, GpuExecutionMode::FullResident);

        let legacy_need = full.breakdown.regret_strategy_bytes
            + full.breakdown.reach_bytes
            + full.breakdown.cfv_bytes
            + full.safety_headroom_bytes;
        let below_all = legacy_need.min(full.minimum_total_bytes) - 1;
        let fb = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(below_all)));
        assert_accounting_invariants(&fb);
        assert_eq!(fb.mode, GpuExecutionMode::CpuFallback);
        assert!(fb.grouping.is_none());
        assert!(fb.fallback_reason.as_deref().unwrap().contains("river"));
    }

    #[test]
    fn json_serialization_round_trip() {
        let spot = test_spot("KsQs2d", 40.0);
        let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let a = analyze_hu_gpu_memory(&spot, &input, Some(mock_gpu(20 * 1024 * 1024 * 1024)));
        let json = serde_json::to_string(&a).unwrap();
        let back: GpuMemoryAnalysis = serde_json::from_str(&json).unwrap();
        assert_eq!(a, back);
    }

    // -----------------------------------------------------------------------
    // Independent Parity Verification Suite (Part 3)
    // Compares our streaming `analyze_hu_gpu_memory` directly against the
    // ORIGINAL `GpuPlan::build_with`, `HuLayout::from_plan`, `group_cards`,
    // `grouped_staging`, and `new_auto` / `choose_layout` rules across all
    // 13 fields and exact (threshold - 1, threshold, threshold + 1) boundaries.
    // -----------------------------------------------------------------------

    #[derive(Debug, PartialEq, Eq)]
    struct ReferencePlan13 {
        mode: GpuExecutionMode,
        regret_strategy: u64,
        reach: u64,
        cfv: u64,
        tables: u64,
        read_buffers: u64,
        headroom: u64,
        total_device: u64,
        minimum_total: u64,
        group_count: usize,
        cards_per_group: Vec<usize>,
        exact_groups: Vec<Vec<String>>,
        fits_budget: bool,
    }

    /// Independent reference built strictly from ORIGINAL `GpuPlan::build_with`
    /// and `HuLayout::from_plan` (no shared streaming code).
    fn reference_from_original_gpu_plan(
        spot: &Spot,
        input: &GpuAnalysisInput,
        budget: u64,
    ) -> ReferencePlan13 {
        let headroom = GPU_SAFETY_HEADROOM_BYTES;
        let f32_store = input.storage == Storage::F32;

        // Original `GpuPlan::build_with(..., terminal_scratch = false)`
        let plan_res = GpuPlan::build_with(
            spot,
            input.use_isomorphism,
            &PlanOptions {
                terminal_scratch: false,
                ..Default::default()
            },
        );
        let tables_res = plan_res.table_bytes() + input.extra_payload_bytes;
        let ds = spot.tree.data_size;
        let full_arenas = (ds[0] + ds[1]) * 8;
        let compact_res = (plan_res.arena_elements[0] + plan_res.arena_elements[1]) as u64 * 8;
        let reach_res = (plan_res.reach_blocks[0] * plan_res.nh[0]
            + plan_res.reach_blocks[1] * plan_res.nh[1]) as u64
            * 4;
        let cfv_res = (plan_res.cfv_blocks * plan_res.nh_max) as u64 * 4;
        let full_res = f32_store && (reach_res + cfv_res + full_arenas + headroom <= budget);
        let arenas_res = if full_res { full_arenas } else { compact_res };
        let read_res = input.rnr_villain.map_or(0, |v| {
            let el = if full_res {
                ds[v]
            } else {
                plan_res.arena_elements[v] as u64
            };
            (plan_res.reach_blocks[v] * plan_res.nh[v]) as u64 * 4 + el * 8
        });
        let legacy_need = reach_res + cfv_res + arenas_res + read_res + headroom;
        let res_dev = arenas_res + reach_res + cfv_res + tables_res + read_res;

        let blocked = input.has_locks || input.has_fits || input.rnr_villain.is_some();

        // Original `GpuPlan::build_with(..., terminal_scratch = true)` + `HuLayout::from_plan`
        let (ts_arenas, ts_compact, ts_reach, ts_cfv, ts_tables, layout_opt, min_total) = if blocked
        {
            (0, 0, 0, 0, 0, None, res_dev + headroom)
        } else {
            let plan_ts = GpuPlan::build_with(
                spot,
                input.use_isomorphism,
                &PlanOptions {
                    terminal_scratch: true,
                    ..Default::default()
                },
            );
            let ts_tables = plan_ts.table_bytes() + input.extra_payload_bytes;
            let ts_compact = (plan_ts.arena_elements[0] + plan_ts.arena_elements[1]) as u64 * 8;
            let ts_reach = (plan_ts.reach_blocks[0] * plan_ts.nh[0]
                + plan_ts.reach_blocks[1] * plan_ts.nh[1]) as u64
                * 4;
            let ts_cfv = (plan_ts.cfv_blocks * plan_ts.nh_max) as u64 * 4;
            let full_ts =
                f32_store && (ts_reach + ts_cfv + full_arenas + ts_tables + headroom <= budget);
            let ts_arenas = if full_ts { full_arenas } else { ts_compact };
            let layout = HuLayout::from_plan(spot, &plan_ts);
            let ts_compact_total = ts_compact + ts_reach + ts_cfv + ts_tables + headroom;
            let min_total = if layout.cards.is_empty() {
                ts_compact_total
            } else {
                let singles = layout.chunks(1);
                let (r_min, c_min) = layout.grouped_staging(&singles);
                let s_total = ts_compact + r_min + c_min + ts_tables + headroom;
                s_total.min(ts_compact_total)
            };
            (
                ts_arenas,
                ts_compact,
                ts_reach,
                ts_cfv,
                ts_tables,
                Some(layout),
                min_total,
            )
        };

        let make = |mode, a, r, c, t, rd, groups: Vec<Vec<u8>>, fits| {
            let exact_groups: Vec<Vec<String>> = groups
                .iter()
                .map(|g| g.iter().map(|&card| card_to_string(card)).collect())
                .collect();
            let cards_per_group: Vec<usize> = groups.iter().map(Vec::len).collect();
            ReferencePlan13 {
                mode,
                regret_strategy: a,
                reach: r,
                cfv: c,
                tables: t,
                read_buffers: rd,
                headroom,
                total_device: a + r + c + t + rd,
                minimum_total: min_total,
                group_count: groups.len(),
                cards_per_group,
                exact_groups,
                fits_budget: fits,
            }
        };

        if input.algo == Algorithm::PcfrPlus {
            // Mirrors fallback to minimum breakdown
            let (a, r, c, t, rd) = if blocked {
                (arenas_res, reach_res, cfv_res, tables_res, read_res)
            } else {
                let layout = layout_opt.unwrap();
                let ts_compact_total = ts_compact + ts_reach + ts_cfv + ts_tables + headroom;
                if layout.cards.is_empty() {
                    (ts_compact, ts_reach, ts_cfv, ts_tables, 0)
                } else {
                    let (r_min, c_min) = layout.grouped_staging(&layout.chunks(1));
                    if ts_compact + r_min + c_min + ts_tables + headroom < ts_compact_total {
                        (ts_compact, r_min, c_min, ts_tables, 0)
                    } else {
                        (ts_compact, ts_reach, ts_cfv, ts_tables, 0)
                    }
                }
            };
            return make(GpuExecutionMode::CpuFallback, a, r, c, t, rd, vec![], false);
        }

        if legacy_need <= budget {
            return make(
                GpuExecutionMode::FullResident,
                arenas_res,
                reach_res,
                cfv_res,
                tables_res,
                read_res,
                vec![],
                true,
            );
        }
        if blocked {
            return make(
                GpuExecutionMode::CpuFallback,
                arenas_res,
                reach_res,
                cfv_res,
                tables_res,
                read_res,
                vec![],
                false,
            );
        }
        if ts_arenas + ts_reach + ts_cfv + ts_tables + headroom <= budget {
            return make(
                GpuExecutionMode::TerminalScratch,
                ts_arenas,
                ts_reach,
                ts_cfv,
                ts_tables,
                0,
                vec![],
                true,
            );
        }
        let layout = layout_opt.unwrap();
        if !layout.cards.is_empty() {
            let fixed = ts_compact + ts_tables + headroom;
            let singles = layout.chunks(1);
            let chosen = budget
                .checked_sub(fixed)
                .and_then(|scratch| layout.group_cards(scratch))
                .or_else(|| {
                    let (r, c) = layout.grouped_staging(&singles);
                    (fixed + r + c <= budget).then_some(singles)
                });
            if let Some(groups) = chosen {
                let (r_g, c_g) = layout.grouped_staging(&groups);
                let mode = if spot.board.len() == 3 {
                    GpuExecutionMode::TurnGrouping
                } else {
                    GpuExecutionMode::RiverGrouping
                };
                return make(mode, ts_compact, r_g, c_g, ts_tables, 0, groups, true);
            }
        }

        // CpuFallback with smallest layout tried
        let ts_compact_total = ts_compact + ts_reach + ts_cfv + ts_tables + headroom;
        let (a, r, c, t) = if layout.cards.is_empty() {
            (ts_compact, ts_reach, ts_cfv, ts_tables)
        } else {
            let (r_min, c_min) = layout.grouped_staging(&layout.chunks(1));
            if ts_compact + r_min + c_min + ts_tables + headroom < ts_compact_total {
                (ts_compact, r_min, c_min, ts_tables)
            } else {
                (ts_compact, ts_reach, ts_cfv, ts_tables)
            }
        };
        make(GpuExecutionMode::CpuFallback, a, r, c, t, 0, vec![], false)
    }

    fn assert_parity_13(spot: &Spot, input: &GpuAnalysisInput, budget: u64, label: &str) {
        let actual = analyze_hu_gpu_memory(spot, input, Some(mock_gpu(budget)));
        assert_accounting_invariants(&actual);
        let expected = reference_from_original_gpu_plan(spot, input, budget);
        let got = ReferencePlan13 {
            mode: actual.mode,
            regret_strategy: actual.breakdown.regret_strategy_bytes,
            reach: actual.breakdown.reach_bytes,
            cfv: actual.breakdown.cfv_bytes,
            tables: actual.breakdown.tables_bytes,
            read_buffers: actual.breakdown.read_buffers_bytes,
            headroom: actual.breakdown.safety_headroom_bytes,
            total_device: actual.planned_device_bytes,
            minimum_total: actual.minimum_total_bytes,
            group_count: actual.grouping.as_ref().map_or(0, |g| g.total_groups),
            cards_per_group: actual
                .grouping
                .as_ref()
                .map_or_else(Vec::new, |g| g.cards_per_group.clone()),
            exact_groups: actual
                .grouping
                .as_ref()
                .map_or_else(Vec::new, |g| g.groups.clone()),
            fits_budget: actual.fits_budget,
        };
        assert_eq!(got, expected, "parity mismatch on {label} (budget={budget})");
    }

    #[test]
    fn independent_parity_across_boards_storages_iso_sizings_and_boundaries() {
        let make_spot = |board: &str, pot: f64, stack: f64, bet: &str, raise: &str| {
            let s = || StreetSizing {
                bet: parse_sizes(bet).unwrap(),
                raise: if raise.is_empty() {
                    vec![]
                } else {
                    parse_sizes(raise).unwrap()
                },
                donk: vec![],
            };
            Spot::new(SpotConfig {
                board: board.into(),
                range_oop: "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,KQs,QJs,JTs,T9s,AKo".into(),
                range_ip: "AA,KK,QQ,JJ,TT,88,77,AKs,AQs,KJs,QJs,JTs,98s,AQo".into(),
                tree: TreeConfig {
                    starting_pot: pot,
                    effective_stack: stack,
                    oop: [s(), s(), s()],
                    ip: [s(), s(), s()],
                    ..Default::default()
                },
            })
            .unwrap()
        };

        let cases = [
            ("rainbow flop", make_spot("Ks7h2d", 10.0, 35.0, "50", "2.5x")),
            ("two-tone flop", make_spot("KsQs2d", 20.0, 60.0, "33,75", "2.5x")),
            ("monotone flop", make_spot("KsQs2s", 15.0, 45.0, "66", "3x")),
            ("turn board", make_spot("Qs7h2dKh", 10.0, 40.0, "33,75", "2.5x")),
            ("river board", make_spot("KsQs2dJd7c", 10.0, 40.0, "50,100", "2.5x")),
        ];

        for (name, spot) in &cases {
            for storage in [Storage::Compressed, Storage::F32] {
                for iso in [true, false] {
                    let input = GpuAnalysisInput::for_spot(storage, Algorithm::Dcfr, iso);
                    let huge = 20 * 1024 * 1024 * 1024;
                    let full = analyze_hu_gpu_memory(spot, &input, Some(mock_gpu(huge)));
                    let legacy_need = full.breakdown.regret_strategy_bytes
                        + full.breakdown.reach_bytes
                        + full.breakdown.cfv_bytes
                        + full.safety_headroom_bytes;

                    // Test exact boundaries (threshold - 1, threshold, threshold + 1)
                    // for Full Resident, Terminal Scratch, and Minimum VRAM transitions.
                    let mut budgets = vec![
                        huge,
                        legacy_need.saturating_sub(1),
                        legacy_need,
                        legacy_need + 1,
                        full.full_resident_total_bytes.saturating_sub(1),
                        full.full_resident_total_bytes,
                        full.minimum_total_bytes.saturating_sub(1),
                        full.minimum_total_bytes,
                        full.minimum_total_bytes + 1,
                    ];
                    let below_full =
                        analyze_hu_gpu_memory(spot, &input, Some(mock_gpu(legacy_need - 1)));
                    if below_full.mode == GpuExecutionMode::TerminalScratch {
                        let ts_t = below_full.planned_total_bytes;
                        budgets.extend([ts_t.saturating_sub(1), ts_t, ts_t + 1]);
                    }
                    for b in budgets {
                        assert_parity_13(
                            spot,
                            &input,
                            b,
                            &format!("{name} storage={storage:?} iso={iso}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn independent_parity_locks_fits_rnr_and_edit_lines_pruned_tree() {
        // 1. Node lock, Least-Exploitable Fit, Trust the Read
        let base_spot = Arc::new(test_spot("KsQs2d", 30.0));
        let mut locked = Solver::with_storage(base_spot.clone(), Storage::Compressed);
        locked
            .lock_node(&[], LockMode::Freeze, "root".into())
            .unwrap();
        let locked_in = GpuAnalysisInput::from_solver(&locked);

        let mut fitted = Solver::with_storage(base_spot.clone(), Storage::F32);
        let root_view = fitted.node_view(&[]).unwrap();
        let na = root_view.actions.len();
        let target = vec![1.0 / na as f32; na];
        fitted.add_fit(&[], &target, "root fit".into()).unwrap();
        fitted.prepare_fits();
        let fitted_in = GpuAnalysisInput::from_solver(&fitted);

        let mut rnr_solver = Solver::with_storage(base_spot.clone(), Storage::Compressed);
        for _ in 0..5 {
            rnr_solver.iterate();
        }
        let profile = PostflopStats {
            fold_to_pot: Default::default(),
            contextual_betting: None,
            cbet: [60.0, 55.0, 50.0],
            fold_to_bet: [60.0, 60.0, 65.0],
            raise_bet: 10.0,
            donk: 20.0,
            lead: None,
            stab: None,
            bet_size: "min".into(),
            bet_pct: None,
        };
        rnr_solver.lock_profile(1, &profile, None).unwrap();
        rnr_solver.set_trust(Some(0.5)).unwrap();
        let rnr_in = GpuAnalysisInput::from_solver(&rnr_solver);
        assert!(rnr_in.rnr_villain.is_some());

        for (label, input) in [
            ("node_lock", locked_in),
            ("least_exploitable_fit", fitted_in),
            ("trust_the_read", rnr_in),
        ] {
            let full = analyze_hu_gpu_memory(
                &base_spot,
                &input,
                Some(mock_gpu(20 * 1024 * 1024 * 1024)),
            );
            let legacy_need = full.breakdown.regret_strategy_bytes
                + full.breakdown.reach_bytes
                + full.breakdown.cfv_bytes
                + full.breakdown.read_buffers_bytes
                + full.safety_headroom_bytes;
            for b in [
                20 * 1024 * 1024 * 1024,
                legacy_need.saturating_sub(1),
                legacy_need,
                legacy_need + 1,
            ] {
                assert_parity_13(&base_spot, &input, b, label);
            }
        }

        // 2. Tree pruned via Edit Lines (`LineOp::Remove`)
        let s50 = || StreetSizing {
            bet: parse_sizes("50,100").unwrap(),
            raise: parse_sizes("2.5x").unwrap(),
            donk: vec![],
        };
        let unpruned_cfg = SpotConfig {
            board: "KsQs2d".into(),
            range_oop: "AA,KK,QQ,JJ,TT,99,AKs,AQs,JTs,AKo".into(),
            range_ip: "AA,QQ,TT,88,AQs,KQs,QJs,98s,AQo".into(),
            tree: TreeConfig {
                starting_pot: 100.0,
                effective_stack: 300.0,
                oop: [s50(), s50(), s50()],
                ip: [s50(), s50(), s50()],
                ..Default::default()
            },
        };
        let unpruned_spot = Spot::new(unpruned_cfg.clone()).unwrap();
        let pruned_spot = Spot::new_with_lines(unpruned_cfg, &[LineOp::Remove(vec![50])], None)
            .expect("pruned spot");
        assert!(
            pruned_spot.tree.nodes.len() < unpruned_spot.tree.nodes.len(),
            "Edit Lines should prune the tree"
        );
        let pruned_in = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
        let full = analyze_hu_gpu_memory(
            &pruned_spot,
            &pruned_in,
            Some(mock_gpu(20 * 1024 * 1024 * 1024)),
        );
        let legacy_need = full.breakdown.regret_strategy_bytes
            + full.breakdown.reach_bytes
            + full.breakdown.cfv_bytes
            + full.safety_headroom_bytes;
        for b in [
            20 * 1024 * 1024 * 1024,
            legacy_need - 1,
            legacy_need,
            full.minimum_total_bytes - 1,
            full.minimum_total_bytes,
            full.minimum_total_bytes + 1,
        ] {
            assert_parity_13(&pruned_spot, &pruned_in, b, "edit_lines_pruned");
        }
        // Also verify PathStep import used cleanly if needed
        let _ = PathStep::Action { index: 0 };
    }
}
