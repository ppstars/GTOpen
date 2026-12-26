//! Save/load of solved spots:
//! - Legacy `GTOSOLVE2\n` / `GTOSOLVE3\n`: JSON header line followed by raw f32 arenas.
//! - Native v4 `GTOSOLVE4\n`: JSON header line followed by a zstd-compressed stream of
//!   either quantized 16-bit canonical action-node arenas (`SaveMode::Full` / `SaveMode::Small`),
//!   or strategy-only Compact arenas, with optional Turn-leaf CFVs.

use std::{
    collections::HashMap,
    io::{BufReader, BufWriter, Read, Write},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    cfr::{Algorithm, Solver},
    game::{Dealt, Spot, SpotConfig},
    scratch::Buf,
    store::{decode_i16, decode_u16, encode_i16, encode_u16, Storage, Store},
    tree::{KIND_ACTION, KIND_CHANCE, SENTINEL},
};

const MAGIC: &[u8] = b"GTOSOLVE2\n";
/// Tournament (ICM) saves: older binaries refuse them instead of continuing
/// the arenas as a chip-EV game.
const MAGIC_ICM: &[u8] = b"GTOSOLVE3\n";
/// Compact v4 saves: quantized 16-bit canonical arenas + streaming zstd,
/// supporting both Full and Small (no river arenas + turn-leaf EVs) modes.
const MAGIC_V4: &[u8] = b"GTOSOLVE4\n";

/// Reach threshold below which a hand is treated as unreached on the River
/// in `SaveMode::Compact`.
const COMPACT_ZERO_REACH_EPS: f32 = 1e-7;

/// Save mode for native `GTOSOLVE4` saves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SaveMode {
    /// Flop + Turn + River canonical action-node arenas (quantized + zstd).
    Full,
    /// Flop + Turn canonical action-node arenas (quantized + zstd) plus
    /// Turn-leaf CFVs; River action arenas are omitted and re-solved on demand.
    Small,
    /// Maximum-compression full tree (strategy-only, no regrets): omits Action 0,
    /// uses u16 on Flop/Turn and u8 + zero-reach pruning on River, with zstd level 6.
    Compact,
    /// Flop/Turn Compact strategies and Turn-leaf CFVs. River arenas and regrets are omitted.
    SmallCompact,
}

impl SaveMode {
    fn is_small(self) -> bool {
        matches!(self, Self::Small | Self::SmallCompact)
    }

    fn is_compact(self) -> bool {
        matches!(self, Self::Compact | Self::SmallCompact)
    }
}

/// Streaming progress reported during `Solver::save_v4`.
#[derive(Debug, Clone)]
pub struct SaveProgress {
    pub phase: &'static str,
    pub bytes_written: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
}

/// Streaming progress reported during `Solver::load_with_storage_progress`.
#[derive(Debug, Clone)]
pub struct LoadProgress {
    pub phase: &'static str,
    pub bytes_read: u64,
    pub bytes_total: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
}

#[derive(Serialize, Deserialize)]
struct Header {
    config: SpotConfig,
    iteration: u32,
    // The algorithm and isomorphism switch are runtime settings, not tree
    // shape, but they decide how the arenas are updated: resuming a CFR+ or
    // non-isomorphic solve in a process with different defaults silently
    // continues the wrong update. `None` marks a save from before the fields
    // existed, which ran dcfr with isomorphism on.
    #[serde(default)]
    algo: Option<String>,
    #[serde(default)]
    use_isomorphism: Option<bool>,
    // Locked sigmas live only in the solver's maps (CFR freezes the arenas at
    // locked nodes), so they must ride along. serde defaults keep pre-lock
    // saves loading, and old readers ignore the extra fields.
    #[serde(default)]
    locks: Vec<(u32, Vec<f32>)>,
    #[serde(default)]
    lock_labels: Vec<(u32, String)>,
    // The players' position names (labels only). Left out when unknown, so a
    // save without names keeps the header it always had.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    positions: Option<[String; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lines: Vec<crate::tree::LineOp>,
    // Written (as `true`) only on a board where a suit symmetry moves board
    // cards (the two suits of a pair, the three of trips). A save of such a
    // board without it comes from a solver that did not use those swaps, so
    // its locks were never held to them. Every other board keeps the header
    // it always had.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    board_swaps: Option<bool>,
    // Written (as `true`) only when the locks changed after the last solve
    // step, so that the next solve of the loaded spot restarts for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    locks_moved: Option<bool>,
}

#[derive(Serialize, Deserialize)]
struct HeaderV4 {
    config: SpotConfig,
    iteration: u32,
    #[serde(default)]
    algo: Option<String>,
    #[serde(default)]
    use_isomorphism: Option<bool>,
    /// True when only canonical/representative suit-isomorphism branches are
    /// serialized in the payload.
    #[serde(default)]
    iso_folded: bool,
    mode: SaveMode,
    #[serde(default)]
    locks: Vec<(u32, Vec<f32>)>,
    #[serde(default)]
    lock_labels: Vec<(u32, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    positions: Option<[String; 2]>,
    #[serde(default)]
    has_turn_leaf_evs: bool,
    /// Compact payload format version (`0` for Full/Small, `1` for Compact).
    #[serde(default)]
    compact_format: u8,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lines: Vec<crate::tree::LineOp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    board_swaps: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    locks_moved: Option<bool>,
}

struct CountingWriter<W> {
    inner: W,
    count: Arc<AtomicU64>,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.count.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct CountingReader<R> {
    inner: R,
    count: Arc<AtomicU64>,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.count.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

/// Validate saved lock entries against the tree a [`Spot`] built.
///
/// Every consumer of `Solver::locks` assumes the exact shape — `sigma` copied
/// with `copy_from_slice`, indexed unchecked as `l[a * nh + j]`, the node
/// index used to address per-node offset tables — so a malformed entry that
/// reaches a live solver panics at the first query or solve step, under the
/// session mutex. Checks, per `(node_idx, sigma)` entry: the index is in
/// range, the node is an action node, `sigma.len()` is exactly
/// `num_children * num_hands(actor)`, and every value is finite and >= 0.
///
/// `load_with_storage` runs this before installing the locks, but callers
/// that vet a save file BEFORE discarding existing state (the server's
/// peek-then-swap load path) should also run it on the peeked header's lock
/// entries with the rebuilt spot, since a load-time error still fires after
/// the old session is gone.
pub fn validate_locks(spot: &Spot, locks: &[(u32, Vec<f32>)]) -> Result<(), String> {
    for (idx, sigma) in locks {
        let node = spot.tree.nodes.get(*idx as usize).ok_or_else(|| {
            format!(
                "lock at node {idx}: index out of range (tree has {} nodes)",
                spot.tree.nodes.len()
            )
        })?;
        if node.kind != KIND_ACTION {
            return Err(format!("lock at node {idx}: not an action node"));
        }
        let na = node.num_children as usize;
        let nh = spot.hands[node.player as usize].len();
        if sigma.len() != na * nh {
            return Err(format!(
                "lock at node {idx}: sigma has {} entries, expected {na} actions x {nh} hands = {}",
                sigma.len(),
                na * nh
            ));
        }
        if let Some(v) = sigma.iter().find(|v| !v.is_finite() || **v < 0.0) {
            return Err(format!(
                "lock at node {idx}: invalid frequency {v} (must be finite and >= 0)"
            ));
        }
    }
    Ok(())
}

/// Collect canonical (orbit-representative) action node indices in deterministic
/// DFS order. Small saves skip River action nodes.
fn collect_canonical_action_nodes(
    spot: &Spot,
    iso_folded: bool,
    mode: SaveMode,
) -> Vec<u32> {
    let mut out = Vec::new();
    fn dfs(
        spot: &Spot,
        node_idx: u32,
        dealt: Dealt,
        iso_folded: bool,
        mode: SaveMode,
        out: &mut Vec<u32>,
    ) {
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                if !mode.is_small() || node.street < 2 {
                    out.push(node_idx);
                }
                if mode.is_small() && node.street >= 2 {
                    return;
                }
                for a in 0..node.num_children as usize {
                    let child = spot.tree.children[node.children_start as usize + a];
                    dfs(spot, child, dealt, iso_folded, mode, out);
                }
            }
            KIND_CHANCE => {
                if mode.is_small() && node.street == 2 {
                    return;
                }
                let valid_perms = if iso_folded {
                    spot.perms_fixing(&dealt)
                } else {
                    Vec::new()
                };
                for c in 0..52u8 {
                    let child = spot.tree.children[node.children_start as usize + c as usize];
                    if child == SENTINEL || dealt.contains(c) {
                        continue;
                    }
                    if iso_folded {
                        let mut rep = c;
                        for &k in &valid_perms {
                            let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                            if pc < rep {
                                rep = pc;
                            }
                        }
                        if c != rep {
                            continue;
                        }
                    }
                    dfs(spot, child, dealt.push(c), iso_folded, mode, out);
                }
            }
            _ => {}
        }
    }
    dfs(spot, 0, Dealt::default(), iso_folded, mode, &mut out);
    out
}

/// Count canonical (orbit-representative) action nodes across all streets
/// without allocating an index vector.
fn count_canonical_action_nodes(spot: &Spot, iso_folded: bool) -> u64 {
    fn dfs(spot: &Spot, node_idx: u32, dealt: Dealt, iso_folded: bool, count: &mut u64) {
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                *count += 1;
                for a in 0..node.num_children as usize {
                    let child = spot.tree.children[node.children_start as usize + a];
                    dfs(spot, child, dealt, iso_folded, count);
                }
            }
            KIND_CHANCE => {
                let valid_perms = if iso_folded {
                    spot.perms_fixing(&dealt)
                } else {
                    Vec::new()
                };
                for c in 0..52u8 {
                    let child = spot.tree.children[node.children_start as usize + c as usize];
                    if child == SENTINEL || dealt.contains(c) {
                        continue;
                    }
                    if iso_folded {
                        let mut rep = c;
                        for &k in &valid_perms {
                            let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                            if pc < rep {
                                rep = pc;
                            }
                        }
                        if c != rep {
                            continue;
                        }
                    }
                    dfs(spot, child, dealt.push(c), iso_folded, count);
                }
            }
            _ => {}
        }
    }
    let mut count = 0u64;
    dfs(spot, 0, Dealt::default(), iso_folded, &mut count);
    count
}

/// Compute counterfactual value vectors `[cfv_oop, cfv_ip]` at every canonical
/// Turn->River chance node (`KIND_CHANCE`, `street == 2`, non-allin) so a loaded
/// Small Save can display exact Flop and Turn EVs immediately.
fn compute_turn_leaf_evs(solver: &Solver, iso_folded: bool) -> Vec<(u32, [Vec<f32>; 2])> {
    let spot = &*solver.spot;
    let mut leaves: Vec<(u32, [Vec<f32>; 2], Dealt)> = Vec::new();

    fn collect_leaves(
        solver: &Solver,
        node_idx: u32,
        reach: &[Vec<f32>; 2],
        dealt: Dealt,
        iso_folded: bool,
        leaves: &mut Vec<(u32, [Vec<f32>; 2], Dealt)>,
    ) {
        let spot = &*solver.spot;
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                if node.street >= 2 {
                    return;
                }
                let p = node.player as usize;
                let na = node.num_children as usize;
                let nh = spot.hands[p].len();
                let sigma = solver.average_strategy(node_idx, node);
                let mut child_reach = reach.clone();
                for a in 0..na {
                    let sig = &sigma[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        child_reach[p][i] = reach[p][i] * sig[i];
                    }
                    let child = spot.tree.children[node.children_start as usize + a];
                    collect_leaves(solver, child, &child_reach, dealt, iso_folded, leaves);
                }
            }
            KIND_CHANCE => {
                if node.street == 2 {
                    if !solver.action_free_runout(node) {
                        leaves.push((node_idx, reach.clone(), dealt));
                    }
                    return;
                }
                let valid_perms = if iso_folded {
                    spot.perms_fixing(&dealt)
                } else {
                    Vec::new()
                };
                for c in 0..52u8 {
                    let child = spot.tree.children[node.children_start as usize + c as usize];
                    if child == SENTINEL || dealt.contains(c) {
                        continue;
                    }
                    if iso_folded {
                        let mut rep = c;
                        for &k in &valid_perms {
                            let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                            if pc < rep {
                                rep = pc;
                            }
                        }
                        if c != rep {
                            continue;
                        }
                    }
                    let cm = 1u64 << c;
                    let mut child_reach = reach.clone();
                    for p in 0..2 {
                        for (i, h) in spot.hands[p].iter().enumerate() {
                            if h.mask & cm != 0 {
                                child_reach[p][i] = 0.0;
                            }
                        }
                    }
                    collect_leaves(
                        solver,
                        child,
                        &child_reach,
                        dealt.push(c),
                        iso_folded,
                        leaves,
                    );
                }
            }
            _ => {}
        }
    }

    let root_reach = [spot.weights[0].clone(), spot.weights[1].clone()];
    collect_leaves(solver, 0, &root_reach, Dealt::default(), iso_folded, &mut leaves);

    // If re-saving an already-loaded Small Save, reuse its stored turn_leaf_evs.
    if solver.is_small_save {
        if let Some(existing) = &solver.turn_leaf_evs {
            let mut out: Vec<(u32, [Vec<f32>; 2])> = leaves
                .iter()
                .filter_map(|(idx, _, _)| existing.get(idx).map(|v| (*idx, v.clone())))
                .collect();
            out.sort_unstable_by_key(|(idx, _)| *idx);
            return out;
        }
        return Vec::new();
    }

    let mut out: Vec<(u32, [Vec<f32>; 2])> = leaves
        .par_iter()
        .map(|(idx, reach, dealt)| {
            let cfv0 = solver.traverse_avg(*idx, 0, &reach[1], *dealt);
            let cfv1 = solver.traverse_avg(*idx, 1, &reach[0], *dealt);
            (*idx, [cfv0, cfv1])
        })
        .collect();
    out.sort_unstable_by_key(|(idx, _)| *idx);
    out
}

/// Symmetrize Flop/Turn (`street < 2`) action arenas and Turn-leaf EVs from
/// canonical turn branches onto their isomorphic turn siblings (without touching
/// omitted river nodes).
fn symmetrize_small_save(
    solver: &mut Solver,
    turn_evs: &mut Option<HashMap<u32, [Vec<f32>; 2]>>,
) {
    if !solver.use_isomorphism || solver.spot.suit_perms.len() < 2 {
        return;
    }
    let spot = solver.spot.clone();

    fn copy_turn_branch(
        solver: &mut Solver,
        spot: &Spot,
        src_idx: u32,
        dst_idx: u32,
        k: usize,
        turn_evs: &mut Option<HashMap<u32, [Vec<f32>; 2]>>,
    ) {
        let src = &spot.tree.nodes[src_idx as usize];
        let dst = &spot.tree.nodes[dst_idx as usize];
        debug_assert_eq!(src.kind, dst.kind);
        match src.kind {
            KIND_ACTION => {
                if src.street >= 2 {
                    return;
                }
                let p = src.player as usize;
                let nh = spot.hands[p].len();
                let na = src.num_children as usize;
                let n = na * nh;
                let tbl = &spot.hand_perm[p][k];
                let lock = solver.locks.get(&src_idx).cloned();
                let mut src_r = Buf::zeroed(n);
                let mut src_s = Buf::zeroed(n);
                unsafe {
                    solver.regrets[p].read_f32(src_idx, src.data_offset, n, &mut src_r);
                    solver.strat[p].read_f32(src_idx, src.data_offset, n, &mut src_s);
                }
                let mut dst_r = Buf::zeroed(n);
                let mut dst_s = Buf::zeroed(n);
                for a in 0..na {
                    for i in 0..nh {
                        let j = tbl[i] as usize;
                        dst_r[a * nh + i] = src_r[a * nh + j];
                        dst_s[a * nh + i] = match &lock {
                            Some(l) => l[a * nh + j],
                            None => src_s[a * nh + j],
                        };
                    }
                }
                unsafe {
                    solver.regrets[p].write_f32(dst_idx, dst.data_offset, n, &dst_r);
                    solver.strat[p].write_f32(dst_idx, dst.data_offset, n, &dst_s);
                }
                for a in 0..na {
                    let sc = spot.tree.children[src.children_start as usize + a];
                    let dc = spot.tree.children[dst.children_start as usize + a];
                    copy_turn_branch(solver, spot, sc, dc, k, turn_evs);
                }
            }
            KIND_CHANCE => {
                if src.street == 2 {
                    // Permute turn-leaf EVs from src_idx -> dst_idx.
                    if let Some(map) = turn_evs.as_mut() {
                        if let Some(src_ev) = map.get(&src_idx).cloned() {
                            let mut dst_ev = [
                                vec![0f32; spot.hands[0].len()],
                                vec![0f32; spot.hands[1].len()],
                            ];
                            for p in 0..2 {
                                let tbl = &spot.hand_perm[p][k];
                                for i in 0..spot.hands[p].len() {
                                    dst_ev[p][i] = src_ev[p][tbl[i] as usize];
                                }
                            }
                            map.insert(dst_idx, dst_ev);
                        }
                    }
                    return;
                }
                for x in 0..52u8 {
                    let dc = spot.tree.children[dst.children_start as usize + x as usize];
                    if dc == SENTINEL {
                        continue;
                    }
                    let sx = crate::cards::permute_card(x, &spot.suit_perms[k]);
                    let sc = spot.tree.children[src.children_start as usize + sx as usize];
                    copy_turn_branch(solver, spot, sc, dc, k, turn_evs);
                }
            }
            _ => {}
        }
    }

    fn walk(
        solver: &mut Solver,
        spot: &Spot,
        node_idx: u32,
        dealt: Dealt,
        turn_evs: &mut Option<HashMap<u32, [Vec<f32>; 2]>>,
    ) {
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                if node.street >= 2 {
                    return;
                }
                for a in 0..node.num_children as usize {
                    let child = spot.tree.children[node.children_start as usize + a];
                    walk(solver, spot, child, dealt, turn_evs);
                }
            }
            KIND_CHANCE => {
                if node.street == 2 {
                    return;
                }
                let valid = spot.perms_fixing(&dealt);
                let mut orbit: Vec<(u8, u8, usize)> = Vec::new();
                for c in 0..52u8 {
                    if spot.tree.children[node.children_start as usize + c as usize] == SENTINEL
                        || dealt.contains(c)
                    {
                        continue;
                    }
                    let mut rep = c;
                    let mut k_rep = 0usize;
                    for &k in &valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    orbit.push((c, rep, k_rep));
                }
                for &(c, rep, _) in &orbit {
                    if c == rep {
                        let child = spot.tree.children[node.children_start as usize + c as usize];
                        walk(solver, spot, child, dealt.push(c), turn_evs);
                    }
                }
                for &(c, rep, k) in &orbit {
                    if c != rep {
                        let src = spot.tree.children[node.children_start as usize + rep as usize];
                        let dst = spot.tree.children[node.children_start as usize + c as usize];
                        copy_turn_branch(solver, spot, src, dst, k, turn_evs);
                    }
                }
            }
            _ => {}
        }
    }

    walk(solver, &spot, 0, Dealt::default(), turn_evs);
}

impl Solver {
    /// Decode one whole arena (player `p`'s action-node blocks) to f32.
    pub(crate) fn arena_to_f32(&self, store: &Store, p: usize) -> Vec<f32> {
        let len = self.spot.tree.data_size[p] as usize;
        let nh = self.spot.hands[p].len();
        let mut buf = vec![0f32; len];
        for (idx, node) in self.spot.tree.nodes.iter().enumerate() {
            if node.kind == KIND_ACTION && node.player as usize == p {
                let n = node.num_children as usize * nh;
                let off = node.data_offset as usize;
                self.read_node_f32(store, idx as u32, node, &mut buf[off..off + n]);
            }
        }
        buf
    }

    /// Write the solved spot to `path`.
    ///
    /// Takes `&self` and does NOT call `ensure_symmetric()`: suit isomorphism
    /// is preserved by serializing only canonical/representative branches.
    /// Uses `zstd` level 6 for Compact modes and level 3 for `Full`/`Small`.
    /// Returns the total compressed file size in bytes.
    pub fn save_v4<F: FnMut(SaveProgress)>(
        &self,
        path: &str,
        mode: SaveMode,
        on_progress: F,
    ) -> Result<u64, String> {
        let level = if mode.is_compact() { 6 } else { 3 };
        self.save_v4_with_level(path, mode, level, on_progress)
    }

    /// Write the solved spot in `GTOSOLVE4\n` format with an explicit `zstd`
    /// compression level and streaming progress callbacks.
    pub fn save_v4_with_level<F: FnMut(SaveProgress)>(
        &self,
        path: &str,
        mode: SaveMode,
        zstd_level: i32,
        mut on_progress: F,
    ) -> Result<u64, String> {
        let tmp = format!("{path}.tmp");
        let res = self
            .write_save_v4(&tmp, mode, zstd_level, &mut on_progress)
            .and_then(|bytes| {
                std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
                Ok(bytes)
            });
        if res.is_err() {
            std::fs::remove_file(&tmp).ok();
        }
        res
    }

    fn write_save_v4<F: FnMut(SaveProgress)>(
        &self,
        path: &str,
        mode: SaveMode,
        zstd_level: i32,
        on_progress: &mut F,
    ) -> Result<u64, String> {
        let spot = &*self.spot;
        let iso_folded = self.use_isomorphism && spot.suit_perms.len() > 1;
        let (action_nodes, nodes_total) = if mode == SaveMode::Compact {
            (Vec::new(), count_canonical_action_nodes(spot, iso_folded))
        } else {
            let nodes = collect_canonical_action_nodes(spot, iso_folded, mode);
            let total = nodes.len() as u64;
            (nodes, total)
        };

        // For Small Save, precompute Turn-leaf CFVs so Flop/Turn EVs are exact on load.
        let turn_leaf_evs = if mode.is_small() {
            on_progress(SaveProgress {
                phase: "turn_evs",
                bytes_written: 0,
                nodes_done: 0,
                nodes_total,
            });
            let evs = compute_turn_leaf_evs(self, iso_folded);
            if evs.is_empty() {
                None
            } else {
                Some(evs)
            }
        } else {
            None
        };

        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let bytes_counter = Arc::new(AtomicU64::new(0));
        let mut cw = CountingWriter {
            inner: BufWriter::with_capacity(1024 * 1024, file),
            count: Arc::clone(&bytes_counter),
        };

        on_progress(SaveProgress {
            phase: "header",
            bytes_written: 0,
            nodes_done: 0,
            nodes_total,
        });

        cw.write_all(MAGIC_V4).map_err(|e| e.to_string())?;
        let mut locks: Vec<(u32, Vec<f32>)> =
            self.locks.iter().map(|(k, v)| (*k, v.clone())).collect();
        locks.sort_unstable_by_key(|(idx, _)| *idx);
        let mut lock_labels: Vec<(u32, String)> = self
            .lock_labels
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        lock_labels.sort_unstable_by_key(|(idx, _)| *idx);

        let header = HeaderV4 {
            config: spot.config.clone(),
            iteration: self.iteration,
            algo: Some(self.algo.name().to_string()),
            use_isomorphism: Some(self.use_isomorphism),
            iso_folded,
            mode,
            locks,
            lock_labels,
            positions: self.positions.clone(),
            has_turn_leaf_evs: turn_leaf_evs.is_some(),
            compact_format: if mode.is_compact() { 1 } else { 0 },
            lines: spot.lines.clone(),
            board_swaps: spot.symmetry_moves_board().then_some(true),
            locks_moved: self.locks_moved().then_some(true),
        };
        let hjson = serde_json::to_string(&header).map_err(|e| e.to_string())?;
        cw.write_all(hjson.as_bytes()).map_err(|e| e.to_string())?;
        cw.write_all(b"\n").map_err(|e| e.to_string())?;
        cw.flush().map_err(|e| e.to_string())?;

        on_progress(SaveProgress {
            phase: "arenas",
            bytes_written: bytes_counter.load(Ordering::Relaxed),
            nodes_done: 0,
            nodes_total,
        });

        let mut enc =
            zstd::stream::write::Encoder::new(cw, zstd_level).map_err(|e| e.to_string())?;
        let mt_workers = std::thread::available_parallelism()
            .map(|n| n.get().min(16) as u32)
            .unwrap_or(4);
        if mt_workers > 1 {
            let _ = enc.multithread(mt_workers);
        }

        if mode.is_compact() {
            self.write_compact_stream(
                &mut enc,
                iso_folded,
                mode.is_small(),
                nodes_total,
                &bytes_counter,
                on_progress,
            )?;
        } else {
            enc.write_all(&nodes_total.to_le_bytes())
                .map_err(|e| e.to_string())?;

            let mut tmp_i16: Vec<i16> = Vec::new();
            let mut tmp_u16: Vec<u16> = Vec::new();
            let mut tmp_f32: Vec<f32> = Vec::new();

            for (done_idx, &node_idx) in action_nodes.iter().enumerate() {
                let node = &spot.tree.nodes[node_idx as usize];
                let p = node.player as usize;
                let nh = spot.hands[p].len();
                let n = node.num_children as usize * nh;

                enc.write_all(&node_idx.to_le_bytes())
                    .map_err(|e| e.to_string())?;

                match self.resolve_store_node(node_idx, node) {
                    None => {
                        // Forced single-action node skipped under CompactIso.
                        tmp_i16.resize(n, 0);
                        tmp_i16[..n].fill(0);
                        enc.write_all(&0.0f32.to_le_bytes())
                            .map_err(|e| e.to_string())?;
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(tmp_i16.as_ptr() as *const u8, n * 2)
                        };
                        enc.write_all(bytes).map_err(|e| e.to_string())?;
                        tmp_u16.resize(n, 0);
                        tmp_u16[..n].fill(0);
                        enc.write_all(&0.0f32.to_le_bytes())
                            .map_err(|e| e.to_string())?;
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(tmp_u16.as_ptr() as *const u8, n * 2)
                        };
                        enc.write_all(bytes).map_err(|e| e.to_string())?;
                    }
                    Some((src_idx, off, None)) => {
                        // Regrets: write native i16 + scale directly, or quantize f32 on-the-fly.
                        match &self.regrets[p] {
                            Store::I16 { q, scale } => {
                                let sc = unsafe { scale.read_at(src_idx as usize) };
                                let qs = unsafe { q.read_slice(off, n) };
                                enc.write_all(&sc.to_le_bytes()).map_err(|e| e.to_string())?;
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(qs.as_ptr() as *const u8, n * 2)
                                };
                                enc.write_all(bytes).map_err(|e| e.to_string())?;
                            }
                            Store::F32(b) => {
                                tmp_i16.resize(n, 0);
                                let src = unsafe { b.read_slice(off, n) };
                                let sc = encode_i16(src, &mut tmp_i16);
                                enc.write_all(&sc.to_le_bytes()).map_err(|e| e.to_string())?;
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(
                                        tmp_i16.as_ptr() as *const u8,
                                        n * 2,
                                    )
                                };
                                enc.write_all(bytes).map_err(|e| e.to_string())?;
                            }
                            Store::U16 { .. } => unreachable!("regrets store cannot be U16"),
                        }

                        // Strategy sums: write native u16 + scale directly, or quantize f32 on-the-fly.
                        match &self.strat[p] {
                            Store::U16 { q, scale } => {
                                let sc = unsafe { scale.read_at(src_idx as usize) };
                                let qs = unsafe { q.read_slice(off, n) };
                                enc.write_all(&sc.to_le_bytes()).map_err(|e| e.to_string())?;
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(qs.as_ptr() as *const u8, n * 2)
                                };
                                enc.write_all(bytes).map_err(|e| e.to_string())?;
                            }
                            Store::F32(b) => {
                                tmp_u16.resize(n, 0);
                                let src = unsafe { b.read_slice(off, n) };
                                let sc = encode_u16(src, &mut tmp_u16);
                                enc.write_all(&sc.to_le_bytes()).map_err(|e| e.to_string())?;
                                let bytes: &[u8] = unsafe {
                                    std::slice::from_raw_parts(
                                        tmp_u16.as_ptr() as *const u8,
                                        n * 2,
                                    )
                                };
                                enc.write_all(bytes).map_err(|e| e.to_string())?;
                            }
                            Store::I16 { .. } => unreachable!("strat store cannot be I16"),
                        }
                    }
                    Some((_, _, Some(_))) => {
                        // Mirrored twin node in CompactIso mode: decode + permute on demand.
                        tmp_f32.resize(n, 0.0);
                        self.read_node_f32(&self.regrets[p], node_idx, node, &mut tmp_f32[..n]);
                        tmp_i16.resize(n, 0);
                        let sc = encode_i16(&tmp_f32[..n], &mut tmp_i16);
                        enc.write_all(&sc.to_le_bytes()).map_err(|e| e.to_string())?;
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(tmp_i16.as_ptr() as *const u8, n * 2)
                        };
                        enc.write_all(bytes).map_err(|e| e.to_string())?;

                        self.read_node_f32(&self.strat[p], node_idx, node, &mut tmp_f32[..n]);
                        tmp_u16.resize(n, 0);
                        let sc = encode_u16(&tmp_f32[..n], &mut tmp_u16);
                        enc.write_all(&sc.to_le_bytes()).map_err(|e| e.to_string())?;
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(tmp_u16.as_ptr() as *const u8, n * 2)
                        };
                        enc.write_all(bytes).map_err(|e| e.to_string())?;
                    }
                }

                let done = (done_idx + 1) as u64;
                if done % 64 == 0 || done == nodes_total {
                    on_progress(SaveProgress {
                        phase: "arenas",
                        bytes_written: bytes_counter.load(Ordering::Relaxed),
                        nodes_done: done,
                        nodes_total,
                    });
                }
            }
        }

        // Turn-leaf EVs follow the arenas in both Small formats.
        if let Some(evs) = &turn_leaf_evs {
            enc.write_all(&(evs.len() as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            for (leaf_idx, [cfv0, cfv1]) in evs {
                enc.write_all(&leaf_idx.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                let b0: &[u8] = unsafe {
                    std::slice::from_raw_parts(cfv0.as_ptr() as *const u8, cfv0.len() * 4)
                };
                let b1: &[u8] = unsafe {
                    std::slice::from_raw_parts(cfv1.as_ptr() as *const u8, cfv1.len() * 4)
                };
                enc.write_all(b0).map_err(|e| e.to_string())?;
                enc.write_all(b1).map_err(|e| e.to_string())?;
            }
        }
        let mut cw = enc.finish().map_err(|e| e.to_string())?;
        cw.flush().map_err(|e| e.to_string())?;
        cw.inner.get_ref().sync_all().map_err(|e| e.to_string())?;
        let total_bytes = bytes_counter.load(Ordering::Relaxed);

        on_progress(SaveProgress {
            phase: "finish",
            bytes_written: total_bytes,
            nodes_done: nodes_total,
            nodes_total,
        });

        Ok(total_bytes)
    }

    fn write_compact_stream<W: Write, F: FnMut(SaveProgress)>(
        &self,
        enc: &mut W,
        iso_folded: bool,
        small: bool,
        nodes_total: u64,
        bytes_counter: &Arc<AtomicU64>,
        on_progress: &mut F,
    ) -> Result<(), String> {
        struct CompactCtx<'a, W: Write, F: FnMut(SaveProgress)> {
            solver: &'a Solver,
            enc: &'a mut W,
            iso_folded: bool,
            small: bool,
            nodes_total: u64,
            nodes_done: u64,
            bytes_counter: &'a Arc<AtomicU64>,
            on_progress: &'a mut F,
            q16_buf: Vec<u16>,
            q8_buf: Vec<u8>,
            f32_pool: Vec<Vec<f32>>,
        }

        impl<'a, W: Write, F: FnMut(SaveProgress)> CompactCtx<'a, W, F> {
            fn take_f32(&mut self, len: usize) -> Vec<f32> {
                let mut v = self.f32_pool.pop().unwrap_or_default();
                v.resize(len, 0.0);
                v
            }

            fn put_f32(&mut self, v: Vec<f32>) {
                self.f32_pool.push(v);
            }
        }

        fn dfs<W: Write, F: FnMut(SaveProgress)>(
            ctx: &mut CompactCtx<'_, W, F>,
            node_idx: u32,
            dealt: Dealt,
            reach0: &[f32],
            reach1: &[f32],
        ) -> Result<(), String> {
            let spot = &*ctx.solver.spot;
            let node = &spot.tree.nodes[node_idx as usize];
            if ctx.small && node.street >= 2 {
                return Ok(());
            }
            match node.kind {
                KIND_ACTION => {
                    let p = node.player as usize;
                    let na = node.num_children as usize;
                    let nh = spot.hands[p].len();
                    let active_reach = if p == 0 { reach0 } else { reach1 };

                    if node.street == 2
                        && !active_reach.iter().any(|&r| r > COMPACT_ZERO_REACH_EPS)
                    {
                        return Ok(());
                    }

                    let mut sigma = ctx.take_f32(na * nh);
                    ctx.solver.average_strategy_into(node_idx, node, &mut sigma);

                    if na > 1 {
                        ctx.enc
                            .write_all(&node_idx.to_le_bytes())
                            .map_err(|e| e.to_string())?;
                        let stored_len = (na - 1) * nh;
                        if node.street < 2 {
                            ctx.q16_buf.resize(stored_len, 0);
                            for i in 0..nh {
                                let mut sum = 0u32;
                                for a in 1..na {
                                    let q = (sigma[a * nh + i].clamp(0.0, 1.0) * 65535.0)
                                        .round() as u32;
                                    ctx.q16_buf[(a - 1) * nh + i] = q as u16;
                                    sum += q;
                                }
                                while sum > 65535 {
                                    let mut max_a = 1;
                                    let mut max_v = 0u16;
                                    for a in 1..na {
                                        let v = ctx.q16_buf[(a - 1) * nh + i];
                                        if v >= max_v {
                                            max_v = v;
                                            max_a = a;
                                        }
                                    }
                                    ctx.q16_buf[(max_a - 1) * nh + i] = max_v - 1;
                                    sum -= 1;
                                }
                            }
                            let bytes: &[u8] = if cfg!(target_endian = "little") {
                                unsafe {
                                    std::slice::from_raw_parts(
                                        ctx.q16_buf.as_ptr() as *const u8,
                                        stored_len * 2,
                                    )
                                }
                            } else {
                                ctx.q8_buf.clear();
                                ctx.q8_buf.reserve(stored_len * 2);
                                for &v in &ctx.q16_buf[..stored_len] {
                                    ctx.q8_buf.extend_from_slice(&v.to_le_bytes());
                                }
                                &ctx.q8_buf[..stored_len * 2]
                            };
                            ctx.enc.write_all(bytes).map_err(|e| e.to_string())?;
                        } else {
                            ctx.q8_buf.resize(stored_len, 0);
                            ctx.q8_buf.fill(0);
                            for i in 0..nh {
                                if active_reach[i] <= COMPACT_ZERO_REACH_EPS {
                                    continue;
                                }
                                let mut sum = 0u32;
                                for a in 1..na {
                                    let q = (sigma[a * nh + i].clamp(0.0, 1.0) * 255.0)
                                        .round() as u32;
                                    ctx.q8_buf[(a - 1) * nh + i] = q as u8;
                                    sum += q;
                                }
                                while sum > 255 {
                                    let mut max_a = 1;
                                    let mut max_v = 0u8;
                                    for a in 1..na {
                                        let v = ctx.q8_buf[(a - 1) * nh + i];
                                        if v >= max_v {
                                            max_v = v;
                                            max_a = a;
                                        }
                                    }
                                    ctx.q8_buf[(max_a - 1) * nh + i] = max_v - 1;
                                    sum -= 1;
                                }
                            }
                            ctx.enc
                                .write_all(&ctx.q8_buf[..stored_len])
                                .map_err(|e| e.to_string())?;
                        }
                    }

                    ctx.nodes_done += 1;
                    if ctx.nodes_done % 64 == 0 || ctx.nodes_done == ctx.nodes_total {
                        (ctx.on_progress)(SaveProgress {
                            phase: "arenas",
                            bytes_written: ctx.bytes_counter.load(Ordering::Relaxed),
                            nodes_done: ctx.nodes_done,
                            nodes_total: ctx.nodes_total,
                        });
                    }

                    let children = &spot.tree.children
                        [node.children_start as usize..node.children_start as usize + na];
                    let has_non_terminal = children.iter().any(|&child| {
                        let k = spot.tree.nodes[child as usize].kind;
                        k == KIND_ACTION || k == KIND_CHANCE
                    });
                    if has_non_terminal {
                        let mut child_reach_p = ctx.take_f32(nh);
                        for a in 0..na {
                            let child = spot.tree.children[node.children_start as usize + a];
                            let ckind = spot.tree.nodes[child as usize].kind;
                            if ckind != KIND_ACTION && ckind != KIND_CHANCE {
                                continue;
                            }
                            let sig = &sigma[a * nh..(a + 1) * nh];
                            for i in 0..nh {
                                child_reach_p[i] = active_reach[i] * sig[i];
                            }
                            if p == 0 {
                                dfs(ctx, child, dealt, &child_reach_p, reach1)?;
                            } else {
                                dfs(ctx, child, dealt, reach0, &child_reach_p)?;
                            }
                        }
                        ctx.put_f32(child_reach_p);
                    }
                    ctx.put_f32(sigma);
                    Ok(())
                }
                KIND_CHANCE => {
                    let valid_perms = if ctx.iso_folded {
                        spot.perms_fixing(&dealt)
                    } else {
                        Vec::new()
                    };
                    let mut next_r0 = ctx.take_f32(reach0.len());
                    let mut next_r1 = ctx.take_f32(reach1.len());
                    for c in 0..52u8 {
                        let child = spot.tree.children[node.children_start as usize + c as usize];
                        if child == SENTINEL || dealt.contains(c) {
                            continue;
                        }
                        if ctx.iso_folded {
                            let mut rep = c;
                            for &k in &valid_perms {
                                let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                                if pc < rep {
                                    rep = pc;
                                }
                            }
                            if c != rep {
                                continue;
                            }
                        }
                        let cm = 1u64 << c;
                        for (dst, (&src, h)) in next_r0
                            .iter_mut()
                            .zip(reach0.iter().zip(spot.hands[0].iter()))
                        {
                            *dst = if h.mask & cm != 0 { 0.0 } else { src };
                        }
                        for (dst, (&src, h)) in next_r1
                            .iter_mut()
                            .zip(reach1.iter().zip(spot.hands[1].iter()))
                        {
                            *dst = if h.mask & cm != 0 { 0.0 } else { src };
                        }
                        dfs(ctx, child, dealt.push(c), &next_r0, &next_r1)?;
                    }
                    ctx.put_f32(next_r1);
                    ctx.put_f32(next_r0);
                    Ok(())
                }
                _ => Ok(()),
            }
        }

        let mut ctx = CompactCtx {
            solver: self,
            enc,
            iso_folded,
            small,
            nodes_total,
            nodes_done: 0,
            bytes_counter,
            on_progress,
            q16_buf: Vec::new(),
            q8_buf: Vec::new(),
            f32_pool: Vec::new(),
        };
        let spot = &*self.spot;
        dfs(&mut ctx, 0, Dealt::default(), &spot.weights[0], &spot.weights[1])?;
        ctx.enc
            .write_all(&u32::MAX.to_le_bytes())
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Write the solved spot to `path`.
    ///
    /// Takes `&mut self` because it materializes the isomorphic sibling
    /// branches first: CFR traverses only orbit representatives, so without
    /// this a save is a valid-looking file whose non-canonical runouts hold
    /// stale data. `ensure_symmetric` is idempotent, so callers that already
    /// materialized (or disabled isomorphism) pay nothing.
    pub fn save(&mut self, path: &str) -> Result<(), String> {
        if self.has_compact_iso() {
            self.expand_compact_iso();
        }
        self.ensure_symmetric();
        // Stage into `{path}.tmp`, then rename over the destination (the
        // idiom the server's report writer uses): creating the destination
        // directly truncates the previous valid save BEFORE the new bytes
        // exist, so disk-full or a kill mid-write destroyed the only copy.
        let tmp = format!("{path}.tmp");
        let res = self
            .write_save(&tmp)
            .and_then(|()| std::fs::rename(&tmp, path).map_err(|e| e.to_string()));
        if res.is_err() {
            std::fs::remove_file(&tmp).ok();
        }
        res
    }

    fn write_save(&self, path: &str) -> Result<(), String> {
        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(file);
        let magic = if self.spot.config.tree.icm.is_some() {
            MAGIC_ICM
        } else {
            MAGIC
        };
        w.write_all(magic).map_err(|e| e.to_string())?;
        // Node-index order, not HashMap order: the header is part of the file
        // identity, and a load-then-save round trip must reproduce it byte for
        // byte even with several locks.
        let mut locks: Vec<(u32, Vec<f32>)> =
            self.locks.iter().map(|(k, v)| (*k, v.clone())).collect();
        locks.sort_unstable_by_key(|(idx, _)| *idx);
        let mut lock_labels: Vec<(u32, String)> = self
            .lock_labels
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        lock_labels.sort_unstable_by_key(|(idx, _)| *idx);
        let header = Header {
            config: self.spot.config.clone(),
            iteration: self.iteration,
            algo: Some(self.algo.name().to_string()),
            use_isomorphism: Some(self.use_isomorphism),
            locks,
            lock_labels,
            positions: self.positions.clone(),
            lines: self.spot.lines.clone(),
            board_swaps: self.spot.symmetry_moves_board().then_some(true),
            locks_moved: self.locks_moved().then_some(true),
        };
        let hjson = serde_json::to_string(&header).map_err(|e| e.to_string())?;
        w.write_all(hjson.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
        for (store, p) in [
            (&self.regrets[0], 0usize),
            (&self.regrets[1], 1),
            (&self.strat[0], 0),
            (&self.strat[1], 1),
        ] {
            let write_slice = |w: &mut BufWriter<std::fs::File>, slice: &[f32]| {
                w.write_all(&(slice.len() as u64).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                // f32 slice as raw little-endian bytes
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4)
                };
                w.write_all(bytes).map_err(|e| e.to_string())
            };
            match store {
                Store::F32(b) => write_slice(&mut w, b.as_slice())?,
                _ => write_slice(&mut w, &self.arena_to_f32(store, p))?,
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        // the data must be durable before the rename unlinks the old save
        w.get_ref().sync_all().map_err(|e| e.to_string())
    }

    pub fn load(path: &str) -> Result<Solver, String> {
        Solver::load_with_storage(path, Storage::F32)
    }

    pub fn load_with_storage(path: &str, storage: Storage) -> Result<Solver, String> {
        Self::load_with_storage_progress(path, storage, |_| {})
    }

    pub fn load_with_storage_progress<F: FnMut(LoadProgress)>(
        path: &str,
        storage: Storage,
        on_progress: F,
    ) -> Result<Solver, String> {
        Self::load_path(path, storage, None, on_progress)
    }

    /// Load a full Compact archive as the source for a Small Compact conversion.
    pub fn load_compact(path: &str) -> Result<Solver, String> {
        Self::load_path(path, Storage::Compressed, Some(SaveMode::Compact), |_| {})
    }

    fn load_path<F: FnMut(LoadProgress)>(
        path: &str,
        storage: Storage,
        expected_mode: Option<SaveMode>,
        mut on_progress: F,
    ) -> Result<Solver, String> {
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let bytes_total = file.metadata().map(|m| m.len()).unwrap_or(0);
        let bytes_counter = Arc::new(AtomicU64::new(0));
        let mut r = CountingReader {
            inner: BufReader::with_capacity(512 * 1024, file),
            count: Arc::clone(&bytes_counter),
        };
        on_progress(LoadProgress {
            phase: "header",
            bytes_read: 0,
            bytes_total,
            nodes_done: 0,
            nodes_total: 0,
        });
        let mut head = [0; 4];
        r.read_exact(&mut head).map_err(|e| e.to_string())?;
        let stream = std::io::Cursor::new(head).chain(r);
        if head == [0x28, 0xB5, 0x2F, 0xFD] {
            let decoder = zstd::stream::read::Decoder::new(stream).map_err(|e| e.to_string())?;
            return Self::read_progress(decoder, storage, bytes_total, bytes_counter, expected_mode, on_progress);
        }
        Self::read_progress(stream, storage, bytes_total, bytes_counter, expected_mode, on_progress)
    }

    pub fn load_from_reader<R: Read>(r: &mut R, storage: Storage) -> Result<Solver, String> {
        let count = Arc::new(AtomicU64::new(0));
        let reader = CountingReader { inner: r, count: count.clone() };
        Self::read_progress(reader, storage, 0, count, None, |_| {})
    }

    fn read_progress<R: Read, F: FnMut(LoadProgress)>(
        mut r: R, storage: Storage, bytes_total: u64, bytes_counter: Arc<AtomicU64>,
        expected_mode: Option<SaveMode>, mut on_progress: F,
    ) -> Result<Solver, String> {
        let mut magic = [0u8; 10];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if magic == MAGIC_V4 {
            return Self::load_v4(&mut r, storage, bytes_total, &bytes_counter, expected_mode, &mut on_progress);
        }
        if expected_mode.is_some() {
            return Err("input must be a full Compact GTO archive".into());
        }
        if magic != MAGIC && magic != MAGIC_ICM {
            return Err("not a solver save file".to_string());
        }
        let mut header_line = Vec::new();
        loop {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            if b[0] == b'\n' {
                break;
            }
            header_line.push(b[0]);
        }
        let header: Header =
            serde_json::from_slice(&header_line).map_err(|e| format!("bad header: {e}"))?;
        // Lenient: a saved config may carry sizing quirks the pre-validation
        // builder silently dropped; the arenas match that dropped-size tree,
        // so the rebuild must reproduce it rather than reject the config.
        // a save without the shape switch predates the check-through fix:
        // rebuild the tree the way it was built, or the arenas won't line up
        let mut config = header.config;
        config
            .tree
            .carry_aggressor_through_checks
            .get_or_insert(true);
        on_progress(LoadProgress {
            phase: "tree",
            bytes_read: bytes_counter.load(Ordering::Relaxed),
            bytes_total,
            nodes_done: 0,
            nodes_total: 0,
        });
        let spot = if header.lines.is_empty() {
            Spot::new_lenient(config)?
        } else {
            Spot::new_with_lines_lenient(config, &header.lines, None)?
        };
        // Refuse malformed lock entries here, while no state depends on them:
        // installed unchecked they would panic at the first query instead.
        validate_locks(&spot, &header.locks).map_err(|e| format!("bad lock section: {e}"))?;
        let mut solver = Solver::with_storage_uncompacted(Arc::new(spot), storage);
        solver.iteration = header.iteration;
        // A save without these fields predates them and was solved with the
        // engine defaults, so leave today's defaults in place. An unknown
        // tag is corruption, not an invitation to guess a different update.
        if let Some(tag) = &header.algo {
            solver.algo = Algorithm::parse(tag).map_err(|e| format!("bad header: {e}"))?;
        }
        if let Some(use_isomorphism) = header.use_isomorphism {
            solver.use_isomorphism = use_isomorphism;
        }
        // A save from before the pair and trips swaps were used may hold a
        // lock those swaps cannot honor: one suit of a mirrored pair of
        // combos, or one of two turn cards that are now the same branch. The
        // shared-branch traversal would silently solve a different game with
        // it (wrong EVs, a gap that can read below zero). Such a solve keeps
        // running the way it was made, every branch on its own; a save it
        // writes records that, so the choice sticks.
        if solver.use_isomorphism
            && header.board_swaps.is_none()
            && solver.spot.symmetry_moves_board()
            && !solver.spot.locks_hold_with_symmetry(&header.locks)
        {
            solver.use_isomorphism = false;
        }
        solver.locks = header.locks.into_iter().collect();
        solver.lock_labels = header.lock_labels.into_iter().collect();
        solver.positions = header.positions;
        solver.locks_moved = header.locks_moved.unwrap_or(false);
        if !solver.locks.is_empty() {
            // sibling branches must re-materialize the locked sigmas
            solver.mark_sym_dirty();
        }
        for arena in [0usize, 1, 2, 3] {
            let p = arena % 2;
            let mut len_bytes = [0u8; 8];
            r.read_exact(&mut len_bytes).map_err(|e| e.to_string())?;
            let len = u64::from_le_bytes(len_bytes) as usize;
            let expected = solver.spot.tree.data_size[p] as usize;
            if len != expected {
                return Err(format!(
                    "arena size mismatch: file {len}, expected {expected} (tree config changed?)"
                ));
            }
            let store = match arena {
                0 | 1 => &solver.regrets[p],
                _ => &solver.strat[p],
            };
            if let Store::F32(b) = store {
                // This solver is still private to the loader. Read directly
                // into its arena; an incomplete read drops the whole solver.
                // No extra full-size allocation or copy is needed for f32.
                let bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(b.slice(0, len).as_mut_ptr() as *mut u8, len * 4)
                };
                for chunk in bytes.chunks_mut(4 * 1024 * 1024) {
                    r.read_exact(chunk).map_err(|e| e.to_string())?;
                    on_progress(LoadProgress {
                        phase: "arenas",
                        bytes_read: bytes_counter.load(Ordering::Relaxed),
                        bytes_total,
                        nodes_done: 0,
                        nodes_total: 0,
                    });
                }
                continue;
            }
            let mut buf = vec![0f32; len];
            {
                let bytes: &mut [u8] =
                    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, len * 4) };
                for chunk in bytes.chunks_mut(4 * 1024 * 1024) {
                    r.read_exact(chunk).map_err(|e| e.to_string())?;
                    on_progress(LoadProgress {
                        phase: "arenas",
                        bytes_read: bytes_counter.load(Ordering::Relaxed),
                        bytes_total,
                        nodes_done: 0,
                        nodes_total: 0,
                    });
                }
            }
            let nh = solver.spot.hands[p].len();
            for (idx, node) in solver.spot.tree.nodes.iter().enumerate() {
                if node.kind == KIND_ACTION && node.player as usize == p {
                    let n = node.num_children as usize * nh;
                    let off = node.data_offset as usize;
                    unsafe {
                        store.write_f32(idx as u32, node.data_offset, n, &buf[off..off + n]);
                    }
                }
            }
        }
        on_progress(LoadProgress {
            phase: "finish",
            bytes_read: bytes_total.max(bytes_counter.load(Ordering::Relaxed)),
            bytes_total,
            nodes_done: 0,
            nodes_total: 0,
        });
        Ok(solver)
    }

    fn load_v4<R: Read, F: FnMut(LoadProgress)>(
        r: &mut R,
        storage: Storage,
        bytes_total: u64,
        bytes_counter: &Arc<AtomicU64>,
        expected_mode: Option<SaveMode>,
        on_progress: &mut F,
    ) -> Result<Solver, String> {
        let mut header_line = Vec::new();
        loop {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            if b[0] == b'\n' {
                break;
            }
            header_line.push(b[0]);
        }
        let header: HeaderV4 =
            serde_json::from_slice(&header_line).map_err(|e| format!("bad v4 header: {e}"))?;
        if expected_mode.is_some_and(|mode| header.mode != mode) {
            return Err("input must be a full Compact GTO archive".into());
        }

        let mut config = header.config;
        config
            .tree
            .carry_aggressor_through_checks
            .get_or_insert(true);
        on_progress(LoadProgress {
            phase: "tree",
            bytes_read: bytes_counter.load(Ordering::Relaxed),
            bytes_total,
            nodes_done: 0,
            nodes_total: 0,
        });
        let spot = if header.lines.is_empty() {
            Spot::new_lenient(config)?
        } else {
            Spot::new_with_lines_lenient(config, &header.lines, None)?
        };
        validate_locks(&spot, &header.locks).map_err(|e| format!("bad lock section: {e}"))?;

        let mut solver = Solver::with_storage_uncompacted(Arc::new(spot), storage);
        solver.iteration = header.iteration;
        if let Some(tag) = &header.algo {
            solver.algo = Algorithm::parse(tag).map_err(|e| format!("bad v4 header: {e}"))?;
        }
        if let Some(use_isomorphism) = header.use_isomorphism {
            solver.use_isomorphism = use_isomorphism;
        }
        if solver.use_isomorphism
            && header.board_swaps.is_none()
            && solver.spot.symmetry_moves_board()
            && !solver.spot.locks_hold_with_symmetry(&header.locks)
        {
            solver.use_isomorphism = false;
        }
        solver.locks = header.locks.into_iter().collect();
        solver.lock_labels = header.lock_labels.into_iter().collect();
        solver.positions = header.positions;
        solver.locks_moved = header.locks_moved.unwrap_or(false);
        solver.is_small_save = header.mode.is_small();

        let mut dec = zstd::stream::read::Decoder::new(r).map_err(|e| e.to_string())?;

        let num_nodes = if header.mode.is_compact() {
            if header.compact_format != 1 {
                return Err(format!(
                    "unsupported compact format version {}",
                    header.compact_format
                ));
            }
            let mut tmp_u16: Vec<u16> = Vec::new();
            let mut tmp_u8: Vec<u8> = Vec::new();
            let mut u32_buf = [0u8; 4];
            let mut nodes_done = 0u64;

            on_progress(LoadProgress {
                phase: "arenas",
                bytes_read: bytes_counter.load(Ordering::Relaxed),
                bytes_total,
                nodes_done: 0,
                nodes_total: 0,
            });

            loop {
                dec.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
                let node_idx = u32::from_le_bytes(u32_buf);
                if node_idx == u32::MAX {
                    break;
                }
                nodes_done += 1;
                if nodes_done % 64 == 0 {
                    on_progress(LoadProgress {
                        phase: "arenas",
                        bytes_read: bytes_counter.load(Ordering::Relaxed),
                        bytes_total,
                        nodes_done,
                        nodes_total: 0,
                    });
                }
                let node = solver
                    .spot
                    .tree
                    .nodes
                    .get(node_idx as usize)
                    .ok_or_else(|| format!("v4 compact node_idx {node_idx} out of range"))?;
                if node.kind != KIND_ACTION {
                    return Err(format!("v4 compact node_idx {node_idx} is not an action node"));
                }
                if solver.is_small_save && node.street >= 2 {
                    return Err(format!("Small Compact payload contains River node {node_idx}"));
                }
                let p = node.player as usize;
                let na = node.num_children as usize;
                let nh = solver.spot.hands[p].len();
                let off = node.data_offset;
                if na <= 1 {
                    continue;
                }
                let stored_len = (na - 1) * nh;
                if node.street < 2 {
                    tmp_u16.resize(stored_len, 0);
                    if cfg!(target_endian = "little") {
                        let bytes: &mut [u8] = unsafe {
                            std::slice::from_raw_parts_mut(
                                tmp_u16.as_mut_ptr() as *mut u8,
                                stored_len * 2,
                            )
                        };
                        dec.read_exact(bytes).map_err(|e| e.to_string())?;
                    } else {
                        tmp_u8.resize(stored_len * 2, 0);
                        dec.read_exact(&mut tmp_u8[..stored_len * 2])
                            .map_err(|e| e.to_string())?;
                        for (dst, chunk) in tmp_u16.iter_mut().zip(tmp_u8.chunks_exact(2)) {
                            *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                        }
                    }
                    match &solver.strat[p] {
                        Store::U16 { q, scale } => {
                            unsafe {
                                scale.write_at(node_idx as usize, 1.0);
                            }
                            let dst = unsafe { q.slice(off, na * nh) };
                            for i in 0..nh {
                                let mut sum = 0u32;
                                for a in 1..na {
                                    let v = tmp_u16[(a - 1) * nh + i];
                                    dst[a * nh + i] = v;
                                    sum += v as u32;
                                }
                                dst[i] = 65535u32.saturating_sub(sum) as u16;
                            }
                        }
                        Store::F32(b) => {
                            let dst = unsafe { b.slice(off, na * nh) };
                            for i in 0..nh {
                                let mut sum = 0u32;
                                for a in 1..na {
                                    let v = tmp_u16[(a - 1) * nh + i];
                                    dst[a * nh + i] = v as f32 / 65535.0;
                                    sum += v as u32;
                                }
                                dst[i] = 65535u32.saturating_sub(sum) as f32 / 65535.0;
                            }
                        }
                        Store::I16 { .. } => unreachable!(),
                    }
                } else {
                    tmp_u8.resize(stored_len, 0);
                    dec.read_exact(&mut tmp_u8[..stored_len])
                        .map_err(|e| e.to_string())?;
                    match &solver.strat[p] {
                        Store::U16 { q, scale } => {
                            unsafe {
                                scale.write_at(node_idx as usize, 1.0);
                            }
                            let dst = unsafe { q.slice(off, na * nh) };
                            for i in 0..nh {
                                let mut sum = 0u32;
                                for a in 1..na {
                                    let v = tmp_u8[(a - 1) * nh + i];
                                    dst[a * nh + i] = (v as u16) * 257;
                                    sum += v as u32;
                                }
                                dst[i] = (255u32.saturating_sub(sum) as u16) * 257;
                            }
                        }
                        Store::F32(b) => {
                            let dst = unsafe { b.slice(off, na * nh) };
                            for i in 0..nh {
                                let mut sum = 0u32;
                                for a in 1..na {
                                    let v = tmp_u8[(a - 1) * nh + i];
                                    dst[a * nh + i] = v as f32 / 255.0;
                                    sum += v as u32;
                                }
                                dst[i] = 255u32.saturating_sub(sum) as f32 / 255.0;
                            }
                        }
                        Store::I16 { .. } => unreachable!(),
                    }
                }
            }

            nodes_done
        } else {
            let mut u64_buf = [0u8; 8];
            dec.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
            let num_nodes = u64::from_le_bytes(u64_buf);

            on_progress(LoadProgress {
                phase: "arenas",
                bytes_read: bytes_counter.load(Ordering::Relaxed),
                bytes_total,
                nodes_done: 0,
                nodes_total: num_nodes,
            });

            let mut tmp_i16: Vec<i16> = Vec::new();
            let mut tmp_u16: Vec<u16> = Vec::new();

            for done_idx in 0..num_nodes {
                let mut u32_buf = [0u8; 4];
                dec.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
                let node_idx = u32::from_le_bytes(u32_buf);
                let node = solver
                    .spot
                    .tree
                    .nodes
                    .get(node_idx as usize)
                    .ok_or_else(|| format!("v4 node_idx {node_idx} out of range"))?;
                if node.kind != KIND_ACTION {
                    return Err(format!("v4 node_idx {node_idx} is not an action node"));
                }
                let p = node.player as usize;
                let n = node.num_children as usize * solver.spot.hands[p].len();
                let off = node.data_offset;

                // Read regrets (f32 scale + i16[n]).
                let mut sc_buf = [0u8; 4];
                dec.read_exact(&mut sc_buf).map_err(|e| e.to_string())?;
                let r_scale = f32::from_le_bytes(sc_buf);
                match &solver.regrets[p] {
                    Store::I16 { q, scale } => {
                        let dst = unsafe { q.slice(off, n) };
                        let bytes: &mut [u8] = unsafe {
                            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 2)
                        };
                        dec.read_exact(bytes).map_err(|e| e.to_string())?;
                        unsafe {
                            scale.write_at(node_idx as usize, r_scale);
                        }
                    }
                    Store::F32(b) => {
                        tmp_i16.resize(n, 0);
                        let bytes: &mut [u8] = unsafe {
                            std::slice::from_raw_parts_mut(tmp_i16.as_mut_ptr() as *mut u8, n * 2)
                        };
                        dec.read_exact(bytes).map_err(|e| e.to_string())?;
                        let dst = unsafe { b.slice(off, n) };
                        decode_i16(&tmp_i16, r_scale, dst);
                    }
                    Store::U16 { .. } => unreachable!(),
                }

                // Read strategy sums (f32 scale + u16[n]).
                dec.read_exact(&mut sc_buf).map_err(|e| e.to_string())?;
                let s_scale = f32::from_le_bytes(sc_buf);
                match &solver.strat[p] {
                    Store::U16 { q, scale } => {
                        let dst = unsafe { q.slice(off, n) };
                        let bytes: &mut [u8] = unsafe {
                            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 2)
                        };
                        dec.read_exact(bytes).map_err(|e| e.to_string())?;
                        unsafe {
                            scale.write_at(node_idx as usize, s_scale);
                        }
                    }
                    Store::F32(b) => {
                        tmp_u16.resize(n, 0);
                        let bytes: &mut [u8] = unsafe {
                            std::slice::from_raw_parts_mut(tmp_u16.as_mut_ptr() as *mut u8, n * 2)
                        };
                        dec.read_exact(bytes).map_err(|e| e.to_string())?;
                        let dst = unsafe { b.slice(off, n) };
                        decode_u16(&tmp_u16, s_scale, dst);
                    }
                    Store::I16 { .. } => unreachable!(),
                }
                let nodes_done = done_idx + 1;
                if nodes_done % 64 == 0 || nodes_done == num_nodes {
                    on_progress(LoadProgress {
                        phase: "arenas",
                        bytes_read: bytes_counter.load(Ordering::Relaxed),
                        bytes_total,
                        nodes_done,
                        nodes_total: num_nodes,
                    });
                }
            }

            num_nodes
        };

        let mut u64_buf = [0u8; 8];
        let mut turn_evs: Option<HashMap<u32, [Vec<f32>; 2]>> = if header.has_turn_leaf_evs {
            on_progress(LoadProgress {
                phase: "turn_evs",
                bytes_read: bytes_counter.load(Ordering::Relaxed),
                bytes_total,
                nodes_done: num_nodes,
                nodes_total: num_nodes,
            });
            dec.read_exact(&mut u64_buf).map_err(|e| e.to_string())?;
            let num_leaves = u64::from_le_bytes(u64_buf) as usize;
            let nh0 = solver.spot.hands[0].len();
            let nh1 = solver.spot.hands[1].len();
            let mut map = HashMap::with_capacity(num_leaves);
            for _ in 0..num_leaves {
                let mut u32_buf = [0u8; 4];
                dec.read_exact(&mut u32_buf).map_err(|e| e.to_string())?;
                let leaf_idx = u32::from_le_bytes(u32_buf);
                let mut cfv0 = vec![0f32; nh0];
                let mut cfv1 = vec![0f32; nh1];
                let b0: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(cfv0.as_mut_ptr() as *mut u8, nh0 * 4)
                };
                let b1: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(cfv1.as_mut_ptr() as *mut u8, nh1 * 4)
                };
                dec.read_exact(b0).map_err(|e| e.to_string())?;
                dec.read_exact(b1).map_err(|e| e.to_string())?;
                map.insert(leaf_idx, [cfv0, cfv1]);
            }
            Some(map)
        } else {
            None
        };

        if header.iso_folded || !solver.locks.is_empty() {
            on_progress(LoadProgress {
                phase: "symmetry",
                bytes_read: bytes_counter.load(Ordering::Relaxed),
                bytes_total,
                nodes_done: num_nodes,
                nodes_total: num_nodes,
            });
            if solver.is_small_save {
                symmetrize_small_save(&mut solver, &mut turn_evs);
            } else {
                solver.mark_sym_dirty();
                solver.ensure_symmetric();
            }
        }

        if let Some(map) = turn_evs {
            solver.turn_leaf_evs = Some(Arc::new(map));
        }

        on_progress(LoadProgress {
            phase: "finish",
            bytes_read: bytes_total.max(bytes_counter.load(Ordering::Relaxed)),
            bytes_total,
            nodes_done: num_nodes,
            nodes_total: num_nodes,
        });

        Ok(solver)
    }
}
