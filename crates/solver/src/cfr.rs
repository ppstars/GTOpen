//! Discounted CFR engine with alternating updates, vectorized over hands and
//! parallelized over chance-node branches.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    game::{Dealt, Spot},
    scratch::{Buf, Scratch},
    store::{Storage, Store},
    tree::{Node, KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, SENTINEL},
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Algorithm {
    /// Discounted CFR (Brown & Sandholm) with beta=0, an alpha that grows from
    /// 1.1 to 1.6 and gamma=4 (the paper's 1.5 and 2 need more iterations here,
    /// see `Discounts`).
    Dcfr,
    /// `Dcfr` with the published alpha of 1.5 in every iteration, see
    /// `published`.
    DcfrPublished,
    /// CFR+ style: regrets floored at zero, quadratic strategy averaging.
    CfrPlus,
    /// Predictive CFR+ (Farina, Kroer & Sandholm): CFR+ regret flooring, with
    /// the last instantaneous regret added as a prediction when computing the
    /// current strategy.
    PcfrPlus,
}

impl Algorithm {
    /// Canonical tag for save headers; [`Algorithm::parse`] accepts it back.
    pub fn name(self) -> &'static str {
        match self {
            Algorithm::Dcfr => "dcfr",
            Algorithm::DcfrPublished => "dcfr-published",
            Algorithm::CfrPlus => "cfr+",
            Algorithm::PcfrPlus => "pcfr+",
        }
    }

    pub fn parse(s: &str) -> Result<Algorithm, String> {
        match s.to_ascii_lowercase().replace(['-', '_', '+'], "").as_str() {
            "dcfr" => Ok(Algorithm::Dcfr),
            "dcfrpublished" => Ok(Algorithm::DcfrPublished),
            "cfr" | "cfrplus" => Ok(Algorithm::CfrPlus),
            "pcfr" | "pcfrplus" => Ok(Algorithm::PcfrPlus),
            _ => Err(format!("unknown algorithm {s:?} (use dcfr, cfr+ or pcfr+)")),
        }
    }

    /// The same with the published alpha: for solves of more than two players
    /// (`Discounts::multiway`), and for one whose play after a number of
    /// iterations is compared between versions.
    pub fn published(self) -> Algorithm {
        match self {
            Algorithm::Dcfr => Algorithm::DcfrPublished,
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Discounts {
    pub pos: f32,
    pub neg: f32,
    pub strat: f32,
}

/// What is left of a positive regret after iteration `t`: t^a / (t^a + 1).
fn kept(t: f64, a: f64) -> f32 {
    let ta = t.powf(a);
    (ta / (ta + 1.0)) as f32
}

impl Discounts {
    /// Iteration `t` of a solve that starts with `board_cards` cards dealt.
    /// One that starts on the river counts iteration t as t^2, as the paper
    /// does. A few kinds of hands against bluff catchers there trade the same
    /// mistakes back and forth, and an average that leans on the latest
    /// iterations keeps more of them: with t^4 such rivers took up to four
    /// times the iterations, and ordinary rivers, solved in a moment, only
    /// gained a tenth. Turns and flops with such ranges break even.
    ///
    /// Its regrets keep the published alpha of 1.5 as well: the growing one of
    /// `for_iteration` saved a river 6% on average and cost some a third more.
    pub fn for_solve(algo: Algorithm, board_cards: usize, t: u32) -> Discounts {
        let mut d = Self::for_iteration(algo, t);
        if matches!(algo, Algorithm::Dcfr | Algorithm::DcfrPublished) && board_cards == 5 {
            let t = t as f64;
            d.pos = kept(t, 1.5);
            d.strat = (t / (t + 1.0)).powi(2) as f32;
        }
        d
    }

    /// The same when the regrets have `ahead` more iterations behind them than
    /// the average (after a first pass, `first_pass.rs`): they keep fading at
    /// the pace they had. Set back to the average's clock they lose a percent
    /// an iteration, more than a solve near its end adds, and the smaller they
    /// get the further each iteration moves the strategy. Then the play of a
    /// line can start to swing, a little more every iteration: 6 of 16 flops
    /// slipped back after 60 to 170 iterations, to as much as three times the
    /// gap they had reached (5090, 2026-12-23).
    pub fn regrets_ahead(mut self, algo: Algorithm, t: u32, ahead: u32) -> Discounts {
        if ahead > 0 {
            self.pos = Self::for_iteration(algo, t + ahead).pos;
        }
        self
    }

    /// The two for three and four players, with the published alpha. On seven
    /// turns of three players the growing one of `for_iteration` took as many
    /// iterations (655 against 630 to 0.3% of the pot, 1,080 against 1,120 to
    /// 0.1%), and after a lock it took more (1,205 against 1,090 over 16 locks
    /// on four turns; 2026-12-28). Four players were not tried.
    pub fn multiway(algo: Algorithm, board_cards: usize, t: u32, ahead: u32) -> Discounts {
        let algo = algo.published();
        Self::for_solve(algo, board_cards, t).regrets_ahead(algo, t, ahead)
    }

    /// Iteration `t` of a solve from the flop or the turn. The engines go
    /// through `for_solve` and `multiway`.
    pub fn for_iteration(algo: Algorithm, t: u32) -> Discounts {
        let t = t as f64;
        match algo {
            Algorithm::Dcfr | Algorithm::DcfrPublished => {
                // A small a forgets the play of the first iterations sooner.
                // Regrets that shrink as fast as new ones come in let the play
                // of a line swing later on, so a grows from 1.1 to 1.6 over 80
                // iterations. Against the published 1.5 (2026-12-28), to 0.3%
                // of the pot: 22% fewer iterations on 12 turns and 13% on 3
                // flops of single-raised pots with deep stacks, 9% on 4 turns
                // and 2% on 2 flops of 3-bet pots, 7% on 3 flops with short
                // stacks. To 0.1%: 25% fewer on the 12 turns, 3% more on the
                // 4. Narrow ranges (13 spots, 4-bet pots and the like,
                // 2026-12-25): 2 and 3% fewer to 0.3 and 0.1%.
                let a = match algo {
                    Algorithm::DcfrPublished => 1.5,
                    _ => 1.1 + 0.5 * (t / 80.0).min(1.0),
                };
                Discounts {
                    pos: kept(t, a),
                    neg: 0.5,
                    // Iteration t counts t^4 in the average strategy. Measured
                    // against t^2 (2026-12-23, issue #78): 7 to 15% fewer
                    // iterations to 0.3% of the pot on flops and turns, two
                    // and three players, and hand EVs no further from a long
                    // solve's; t^3 gains a little less, t^6 no more.
                    strat: (t / (t + 1.0)).powi(4) as f32,
                }
            }
            // RM+ flooring: multiplying a negative cumulative regret by 0
            // before adding the new delta equals max(R + r, 0) over time.
            Algorithm::CfrPlus | Algorithm::PcfrPlus => Discounts {
                pos: 1.0,
                neg: 0.0,
                strat: (t / (t + 1.0)).powi(2) as f32,
            },
        }
    }
}

/// Canonical-only arena mapping for suit-isomorphic trees.
/// Omits arena storage for mirrored twin branches (and forced `na == 1` nodes),
/// keeping `Spot::tree.nodes` unchanged so downstream modules remain compatible.
pub struct CompactIso {
    /// Compact arena offset per `node_idx` (`u64::MAX` for twin / non-canonical nodes).
    pub node_off: Vec<u64>,
    /// Compact element counts per player.
    pub data_size: [u64; 2],
    /// For twin action nodes: `(canonical_node_idx, suit_perm_idx)` mapping canonical -> twin.
    /// `(u32::MAX, 0)` for canonical / non-action nodes.
    pub canon_of: Vec<(u32, u8)>,
}

impl CompactIso {
    pub fn build(spot: &Spot) -> CompactIso {
        let num_nodes = spot.tree.nodes.len();
        let mut iso = CompactIso {
            node_off: vec![u64::MAX; num_nodes],
            data_size: [0u64; 2],
            canon_of: vec![(u32::MAX, 0u8); num_nodes],
        };
        iso.walk_canon(spot, 0, Dealt::default());
        // Resolve any nested twin chains (e.g. turn twin whose canonical child
        // itself contains a river twin) so canon_of always points to a canonical node.
        let perms = &spot.suit_perms;
        let find_perm = |pm: [u8; 4]| -> u8 {
            perms
                .iter()
                .position(|&q| q == pm)
                .expect("composed suit permutation missing") as u8
        };
        for idx in 0..num_nodes {
            let (mut c, mut k) = iso.canon_of[idx];
            if c == u32::MAX {
                continue;
            }
            let mut hops = 0;
            while iso.canon_of[c as usize].0 != u32::MAX && hops < 4 {
                let (c2, k2) = iso.canon_of[c as usize];
                let p_outer = perms[k as usize];
                let p_inner = perms[k2 as usize];
                let composed = [
                    p_inner[p_outer[0] as usize],
                    p_inner[p_outer[1] as usize],
                    p_inner[p_outer[2] as usize],
                    p_inner[p_outer[3] as usize],
                ];
                c = c2;
                k = find_perm(composed);
                hops += 1;
            }
            iso.canon_of[idx] = (c, k);
        }
        iso
    }

    fn walk_canon(&mut self, spot: &Spot, node_idx: u32, dealt: Dealt) {
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                let na = node.num_children as usize;
                let p = node.player as usize;
                if na > 1 {
                    let off = self.data_size[p];
                    self.node_off[node_idx as usize] = off;
                    self.data_size[p] = off + (na as u64) * (spot.hands[p].len() as u64);
                } else {
                    // Single-action nodes are skipped unconditionally in CFR and return 1.0.
                    self.node_off[node_idx as usize] = 0;
                }
                for a in 0..na {
                    let child = spot.tree.children[node.children_start as usize + a];
                    self.walk_canon(spot, child, dealt);
                }
            }
            KIND_CHANCE => {
                let (valid_arr, valid_len) = spot.perms_fixing_buf(&dealt);
                let valid = &valid_arr[..valid_len];
                let base = node.children_start as usize;
                let mut cards = [0u8; 52];
                let mut ncards = 0usize;
                for c in 0..52u8 {
                    if spot.tree.children[base + c as usize] != SENTINEL && !dealt.contains(c) {
                        cards[ncards] = c;
                        ncards += 1;
                    }
                }
                let mut reps = [0u8; 52];
                let mut k_reps = [0u8; 52];
                for &c in &cards[..ncards] {
                    let mut rep = c;
                    let mut k_rep = 0u8;
                    for &k in valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k as u8;
                        }
                    }
                    reps[c as usize] = rep;
                    k_reps[c as usize] = k_rep;
                }
                // Traverse canonical representatives first.
                for &c in &cards[..ncards] {
                    if reps[c as usize] == c {
                        let child = spot.tree.children[base + c as usize];
                        self.walk_canon(spot, child, dealt.push(c));
                    }
                }
                // Map mirrored twins to their canonical subtree + permutation.
                for &c in &cards[..ncards] {
                    let rep = reps[c as usize];
                    if rep != c {
                        let src = spot.tree.children[base + rep as usize];
                        let dst = spot.tree.children[base + c as usize];
                        self.mark_twin(spot, src, dst, k_reps[c as usize]);
                    }
                }
            }
            _ => {}
        }
    }

    fn mark_twin(&mut self, spot: &Spot, src_idx: u32, dst_idx: u32, k: u8) {
        let src = &spot.tree.nodes[src_idx as usize];
        let dst = &spot.tree.nodes[dst_idx as usize];
        debug_assert_eq!(src.kind, dst.kind);
        match src.kind {
            KIND_ACTION => {
                self.canon_of[dst_idx as usize] = (src_idx, k);
                for a in 0..src.num_children as usize {
                    let s = spot.tree.children[src.children_start as usize + a];
                    let d = spot.tree.children[dst.children_start as usize + a];
                    self.mark_twin(spot, s, d, k);
                }
            }
            KIND_CHANCE => {
                let pm = &spot.suit_perms[k as usize];
                let mut inv = [0u8; 4];
                for i in 0..4 {
                    inv[pm[i] as usize] = i as u8;
                }
                for c in 0..52u8 {
                    let d = spot.tree.children[dst.children_start as usize + c as usize];
                    if d == SENTINEL {
                        continue;
                    }
                    let sc = crate::cards::permute_card(c, pm);
                    let s = spot.tree.children[src.children_start as usize + sc as usize];
                    if s != SENTINEL {
                        self.mark_twin(spot, s, d, k);
                    }
                }
                let _ = inv;
            }
            _ => {}
        }
    }
}

pub struct Solver {
    pub spot: Arc<Spot>,
    /// Arena storage mode (f32 or 16-bit compressed with per-node scaling).
    pub storage: Storage,
    /// Cumulative regrets per player (indexed by node data_offset).
    pub regrets: [Store; 2],
    /// Cumulative (weighted) strategy per player.
    pub strat: [Store; 2],
    /// PCFR+ prediction arenas (last instantaneous regrets), lazily allocated
    /// on the first PCFR+ iteration.
    pub preds: Option<Box<[Store; 2]>>,
    pub iteration: u32,
    pub algo: Algorithm,
    /// Locked strategies: node index -> fixed sigma (na*nh). Locked nodes are
    /// excluded from regret/strategy updates and play the fixed strategy.
    pub locks: std::collections::HashMap<u32, Vec<f32>>,
    /// Display labels for locked nodes (path descriptions), node index keyed.
    pub lock_labels: std::collections::HashMap<u32, String>,
    /// The two players' position names, first to act first (e.g. BB, BTN).
    /// Labels only: nothing in the solve reads them. Kept in saves.
    pub positions: Option<[String; 2]>,
    /// Undo/redo history of lock edits (session only, never saved).
    pub(crate) lock_history: crate::lock_history::LockHistory,
    /// Running least-exploitable fits (node index keyed; session only).
    /// A fitted node keeps learning, steered by a bounty; see `fit.rs`.
    pub(crate) fits: std::collections::HashMap<u32, crate::fit::FitConstraint>,
    /// "Trust the read" (Restricted Nash Response, see `rnr.rs`): with
    /// probability `trust` the profiled villain plays his profile locks,
    /// otherwise he plays freely. `None` (or 1.0) = today's full exploit.
    pub(crate) trust: Option<f32>,
    /// The free villain's own arenas while the dial is on (`rnr.rs`); the
    /// main arenas stay the read villain's (today's locked solve).
    pub(crate) free_arenas: Option<Box<crate::rnr::FreeArenas>>,
    /// Bumped by every restart (`restart_averages`, `restart_after_locks`), so
    /// a GPU solve holding its own arenas can restart too
    /// (`GpuSolver::update_locks`).
    pub average_epoch: u32,
    /// Per-player counter bumped whenever `Solver::restart` clears that
    /// player's regrets, so a GPU solve that misses an intermediate restart
    /// still zeroes `d_regrets[p]` in `GpuSolver::update_locks`.
    pub(crate) regret_epoch: [u32; 2],
    /// What the latest restart left of the solve.
    pub(crate) kept: crate::rnr::Kept,
    /// A lock was set, changed or removed since the last solve step: what the
    /// averages hold answers another game (`warm.rs`).
    pub(crate) locks_moved: bool,
    /// The regrets of this unsolved solver come from another solve
    /// (`carry_regrets`); `begin_carried` starts the clock to match.
    pub(crate) carried: bool,
    /// Iterations the regrets have behind them beyond `iteration`
    /// (`Discounts::regrets_ahead`). Not saved: it no longer matters by the
    /// time a solve is.
    pub(crate) regrets_ahead: u32,
    /// Exploit suit symmetries by traversing one chance branch per orbit.
    pub use_isomorphism: bool,
    /// Optional canonical-only arena mapping (omits mirrored twin storage).
    pub(crate) compact_iso: Option<Arc<CompactIso>>,
    /// Non-representative branches hold stale data until symmetrize() runs.
    sym_dirty: bool,
    /// True when loaded from a Small Save (river action arenas omitted; rivers
    /// are re-solved on demand via `river_solve`).
    pub is_small_save: bool,
    /// Precomputed counterfactual value vectors `[cfv_oop, cfv_ip]` at
    /// Turn->River chance nodes (indexed by chance `node_idx`), populated by
    /// GTOpen Small Saves so Flop/Turn queries show exact EVs without river
    /// arenas. `None` when not a small save or loaded from a format without
    /// turn-leaf EVs (e.g. Pio `.cfr` Small Save).
    pub turn_leaf_evs: Option<Arc<std::collections::HashMap<u32, [Vec<f32>; 2]>>>,
    /// Thread-safe LRU cache of on-demand re-solved single-river subgames,
    /// keyed by `(turn_chance_node_idx, river_card)`.
    pub(crate) river_cache: Arc<crate::river_solve::RiverCache>,
    #[cfg(test)]
    traversal_visits: std::sync::atomic::AtomicUsize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub iteration: u32,
    pub exploit_chips: f64,
    pub exploit_pct_pot: f64,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunOptions {
    pub max_iterations: u32,
    /// Target exploitability as a percentage of the starting pot (e.g. 0.3).
    pub target_exploit_pct: f64,
    /// How often (in iterations) to measure exploitability.
    pub check_every: u32,
}

impl Default for RunOptions {
    fn default() -> Self {
        RunOptions {
            max_iterations: 1000,
            target_exploit_pct: 0.3,
            check_every: 25,
        }
    }
}

impl Solver {
    /// One externally reached continuation sweep for an integrated research game.
    /// Returns unnormalized counterfactual values BEFORE this player's updates.
    /// The caller owns alternating-player order, iteration numbers, chance
    /// weights and the conversion from the postflop half-pot utility convention.
    /// No per-leaf range normalization is performed. Disable suit isomorphism:
    /// arbitrary external reaches need not preserve the original suit orbits.
    #[cfg(feature = "preflop-research")]
    pub fn research_continuation_sweep(
        &mut self,
        p: usize,
        t: u32,
        own: &[f32],
        opponent: &[f32],
    ) -> Result<Vec<f32>, String> {
        if p > 1 || t == 0 || self.use_isomorphism || self.algo != Algorithm::CfrPlus {
            return Err(
                "research continuation requires p=0/1, t>0, CFR+ and no isomorphism".into(),
            );
        }
        if own.len() != self.spot.hands[p].len()
            || opponent.len() != self.spot.hands[1 - p].len()
            || own
                .iter()
                .chain(opponent)
                .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("invalid continuation reaches".into());
        }
        self.iteration = t;
        let mut out = vec![0.; own.len()];
        self.cfr(
            0,
            p,
            own,
            opponent,
            Dealt::default(),
            &Discounts::for_solve(self.algo, self.spot.board.len(), t),
            false,
            &mut out,
        );
        Ok(out)
    }

    pub fn new(spot: Arc<Spot>) -> Solver {
        Solver::with_storage(spot, Storage::F32)
    }

    pub fn with_storage(spot: Arc<Spot>, storage: Storage) -> Solver {
        let compact_iso = if spot.suit_perms.len() > 1 {
            Some(Arc::new(CompactIso::build(&spot)))
        } else {
            None
        };
        Self::with_storage_impl(spot, storage, compact_iso)
    }

    /// Construct a solver with full uncompacted tree arenas (`node.data_offset`).
    /// Used by save/load paths that populate arenas directly by full-tree offsets.
    pub fn with_storage_uncompacted(spot: Arc<Spot>, storage: Storage) -> Solver {
        Self::with_storage_impl(spot, storage, None)
    }

    fn with_storage_impl(
        spot: Arc<Spot>,
        storage: Storage,
        compact_iso: Option<Arc<CompactIso>>,
    ) -> Solver {
        let num_nodes = spot.tree.nodes.len();
        let ds = match &compact_iso {
            Some(iso) => iso.data_size,
            None => spot.tree.data_size,
        };
        let signed = |len: u64| match storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, num_nodes),
        };
        let unsigned = |len: u64| match storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::u16(len, num_nodes),
        };
        Solver {
            spot,
            storage,
            regrets: [signed(ds[0]), signed(ds[1])],
            strat: [unsigned(ds[0]), unsigned(ds[1])],
            preds: None,
            iteration: 0,
            algo: Algorithm::Dcfr,
            locks: std::collections::HashMap::new(),
            lock_labels: std::collections::HashMap::new(),
            positions: None,
            lock_history: Default::default(),
            fits: std::collections::HashMap::new(),
            trust: None,
            free_arenas: None,
            average_epoch: 0,
            regret_epoch: [0; 2],
            kept: Default::default(),
            locks_moved: false,
            carried: false,
            regrets_ahead: 0,
            use_isomorphism: true,
            compact_iso,
            sym_dirty: false,
            is_small_save: false,
            turn_leaf_evs: None,
            river_cache: Arc::new(crate::river_solve::RiverCache::new()),
            #[cfg(test)]
            traversal_visits: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline(always)]
    pub(crate) fn data_off(&self, node_idx: u32, node: &Node) -> u64 {
        match &self.compact_iso {
            Some(iso) => iso.node_off[node_idx as usize],
            None => node.data_offset,
        }
    }

    /// True while this solver holds a canonical-only compact arena.
    pub fn has_compact_iso(&self) -> bool {
        self.compact_iso.is_some()
    }

    /// When `CompactIso` is active, returns the compact arena offset of
    /// `node_idx` (`u64::MAX` for twin / unreachable nodes).
    pub fn compact_node_offset(&self, node_idx: u32) -> Option<u64> {
        self.compact_iso
            .as_ref()
            .map(|iso| iso.node_off[node_idx as usize])
    }

    /// When `CompactIso` is active, returns `(canonical_node_idx, suit_perm_idx)`
    /// for a mirrored twin node (or `(u32::MAX, 0)` for canonical/non-twin nodes).
    pub fn compact_canonical_of(&self, node_idx: u32) -> Option<(u32, u8)> {
        self.compact_iso
            .as_ref()
            .map(|iso| iso.canon_of[node_idx as usize])
    }

    /// Resolve a node to `(storage_node_idx, storage_offset, optional_perm_k)`.
    /// Returns `None` for forced single-action nodes (`na <= 1`), which carry no
    /// storage slice in `CompactIso` mode.
    #[inline]
    pub(crate) fn resolve_store_node(
        &self,
        node_idx: u32,
        node: &Node,
    ) -> Option<(u32, u64, Option<usize>)> {
        if node.num_children <= 1 && self.compact_iso.is_some() {
            return None;
        }
        match &self.compact_iso {
            Some(iso) => {
                let (canon_idx, perm_k) = iso.canon_of[node_idx as usize];
                if canon_idx != u32::MAX {
                    let canon_off = iso.node_off[canon_idx as usize];
                    if canon_off == u64::MAX {
                        None
                    } else {
                        Some((canon_idx, canon_off, Some(perm_k as usize)))
                    }
                } else {
                    let off = iso.node_off[node_idx as usize];
                    if off == u64::MAX {
                        None
                    } else {
                        Some((node_idx, off, None))
                    }
                }
            }
            None => Some((node_idx, node.data_offset, None)),
        }
    }

    /// Safely decode one action node's slice from `store` into `out` (`na * nh`),
    /// resolving `CompactIso` canonical offsets and twin permutations.
    pub(crate) fn read_node_f32(&self, store: &Store, node_idx: u32, node: &Node, out: &mut [f32]) {
        let Some((src_idx, src_off, perm_k)) = self.resolve_store_node(node_idx, node) else {
            out.fill(0.0);
            return;
        };
        let n = out.len();
        match perm_k {
            None => unsafe { store.read_f32(src_idx, src_off, n, out) },
            Some(k) => {
                let p = node.player as usize;
                let na = node.num_children as usize;
                let nh = self.spot.hands[p].len();
                let mut tmp = vec![0.0f32; n];
                unsafe { store.read_f32(src_idx, src_off, n, &mut tmp) };
                let tbl = &self.spot.hand_perm[p][k];
                for a in 0..na {
                    let sb = &tmp[a * nh..(a + 1) * nh];
                    let db = &mut out[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
            }
        }
    }

    /// Expand a canonical-only compact arena back to the full tree arena
    /// layout (copying canonical nodes to `node.data_offset` and symmetrizing
    /// twin branches). Ensures 100% compatibility with saves, GPU, and locks.
    pub fn expand_compact_iso(&mut self) {
        let Some(iso) = self.compact_iso.take() else {
            return;
        };
        let num_nodes = self.spot.tree.nodes.len();
        let ds = self.spot.tree.data_size;
        let signed = |len: u64| match self.storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, num_nodes),
        };
        let unsigned = |len: u64| match self.storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::u16(len, num_nodes),
        };
        let new_regrets = [signed(ds[0]), signed(ds[1])];
        let new_strat = [unsigned(ds[0]), unsigned(ds[1])];
        let mut new_preds = self
            .preds
            .as_ref()
            .map(|_| Box::new([signed(ds[0]), signed(ds[1])]));
        let mut buf = Vec::new();
        for idx in 0..num_nodes {
            let src_off = iso.node_off[idx];
            if src_off == u64::MAX {
                continue;
            }
            let node = &self.spot.tree.nodes[idx];
            if node.kind != KIND_ACTION {
                continue;
            }
            let na = node.num_children as usize;
            if na <= 1 {
                continue;
            }
            let p = node.player as usize;
            let n = na * self.spot.hands[p].len();
            buf.resize(n, 0.0);
            unsafe {
                self.regrets[p].read_f32(idx as u32, src_off, n, &mut buf);
                new_regrets[p].write_f32(idx as u32, node.data_offset, n, &buf);
                self.strat[p].read_f32(idx as u32, src_off, n, &mut buf);
                new_strat[p].write_f32(idx as u32, node.data_offset, n, &buf);
                if let (Some(old_p), Some(new_p)) = (&self.preds, &mut new_preds) {
                    old_p[p].read_f32(idx as u32, src_off, n, &mut buf);
                    new_p[p].write_f32(idx as u32, node.data_offset, n, &buf);
                }
            }
        }
        self.regrets = new_regrets;
        self.strat = new_strat;
        self.preds = new_preds;
        self.sym_dirty = true;
        if self.use_isomorphism && self.spot.suit_perms.len() > 1 {
            self.symmetrize_node(0, Dealt::default());
            self.sym_dirty = false;
        }
    }

    /// A private copy of the solve: the same tree (shared), arenas, iteration
    /// and locks, with no edit history. What is done to the copy (a lock, more
    /// iterations) leaves this solver as it is. Refused while a fit is being
    /// steered or the "trust the read" dial is on: those keep state of their
    /// own that a copy would not carry.
    pub fn fork(&self) -> Result<Solver, String> {
        if !self.fits.is_empty() {
            return Err("a least-exploitable fit is still being steered".to_string());
        }
        if self.trust.is_some() || self.free_arenas.is_some() {
            return Err("the \"trust the read\" dial is on".to_string());
        }
        Ok(Solver {
            spot: self.spot.clone(),
            storage: self.storage,
            regrets: [self.regrets[0].duplicate(), self.regrets[1].duplicate()],
            strat: [self.strat[0].duplicate(), self.strat[1].duplicate()],
            preds: self
                .preds
                .as_ref()
                .map(|p| Box::new([p[0].duplicate(), p[1].duplicate()])),
            iteration: self.iteration,
            algo: self.algo,
            locks: self.locks.clone(),
            lock_labels: self.lock_labels.clone(),
            positions: self.positions.clone(),
            lock_history: Default::default(),
            fits: std::collections::HashMap::new(),
            trust: None,
            free_arenas: None,
            average_epoch: self.average_epoch,
            regret_epoch: self.regret_epoch,
            kept: self.kept,
            locks_moved: self.locks_moved,
            carried: self.carried,
            regrets_ahead: self.regrets_ahead,
            use_isomorphism: self.use_isomorphism,
            compact_iso: self.compact_iso.clone(),
            sym_dirty: self.sym_dirty,
            is_small_save: self.is_small_save,
            turn_leaf_evs: self.turn_leaf_evs.clone(),
            river_cache: Arc::new(crate::river_solve::RiverCache::new()),
            #[cfg(test)]
            traversal_visits: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Reset a fresh solve back to iteration 0 (e.g. if a first-pass warm
    /// start cannot be uploaded to the card and the solve must fall back to
    /// starting from nothing).
    pub fn reset_cold(&mut self) {
        self.regrets[0].clear();
        self.regrets[1].clear();
        self.strat[0].clear();
        self.strat[1].clear();
        if let Some(p) = &mut self.preds {
            for s in p.iter_mut() {
                s.clear();
            }
        }
        self.free_arenas = None;
        self.iteration = 0;
        self.carried = false;
        self.regrets_ahead = 0;
        self.sym_dirty = false;
    }

    /// Forget what was learned at every decision from `node_idx` down (the
    /// sums behind the average strategies, and with `regrets` the regrets
    /// too), as if those decisions had never been visited. Locked decisions
    /// keep their lock. For a line that was hardly ever played: what little
    /// was gathered there answers play that is no longer made, and left in
    /// the sums it would weigh on the average for hundreds of rounds.
    pub fn forget_below(&mut self, node_idx: u32, regrets: bool) {
        if self.compact_iso.is_some() {
            self.expand_compact_iso();
        }
        let spot = self.spot.clone();
        let mut todo = vec![node_idx];
        while let Some(idx) = todo.pop() {
            let node = &spot.tree.nodes[idx as usize];
            let slots = match node.kind {
                KIND_ACTION => node.num_children as usize,
                KIND_CHANCE => 52,
                _ => continue,
            };
            let first = node.children_start as usize;
            todo.extend(
                spot.tree.children[first..first + slots]
                    .iter()
                    .filter(|&&c| c != crate::tree::SENTINEL),
            );
            if node.kind != KIND_ACTION || self.locks.contains_key(&idx) {
                continue;
            }
            let p = node.player as usize;
            let n = node.num_children as usize * spot.hands[p].len();
            let zero = vec![0f32; n];
            unsafe {
                self.strat[p].write_f32(idx, node.data_offset, n, &zero);
                if regrets {
                    self.regrets[p].write_f32(idx, node.data_offset, n, &zero);
                    if let Some(preds) = &self.preds {
                        preds[p].write_f32(idx, node.data_offset, n, &zero);
                    }
                }
            }
        }
        self.mark_sym_dirty();
    }

    /// Actual bytes held by the solver data arenas.
    pub fn arena_bytes(&self) -> u64 {
        let mut total: u64 = self
            .regrets
            .iter()
            .chain(self.strat.iter())
            .map(Store::bytes)
            .sum();
        if let Some(preds) = &self.preds {
            total += preds.iter().map(Store::bytes).sum::<u64>();
        }
        if let Some(f) = &self.free_arenas {
            total += f.bytes();
        }
        total
    }

    /// True once the PCFR+ prediction arenas exist (they are allocated
    /// lazily on the first PCFR+ iteration — the server re-checks its RAM
    /// cap before switching an already-built spot to PCFR+).
    pub fn has_preds(&self) -> bool {
        self.preds.is_some()
    }

    fn ensure_preds(&mut self) {
        if self.preds.is_some() {
            return;
        }
        let num_nodes = self.spot.tree.nodes.len();
        let ds = match &self.compact_iso {
            Some(iso) => iso.data_size,
            None => self.spot.tree.data_size,
        };
        let mk = |len: u64| match self.storage {
            Storage::F32 => Store::f32(len),
            Storage::Compressed => Store::i16(len, num_nodes),
        };
        self.preds = Some(Box::new([mk(ds[0]), mk(ds[1])]));
    }

    pub fn iterate(&mut self) {
        if self.compact_iso.is_some()
            && (!self.use_isomorphism
                || !self.fits.is_empty()
                || self.trust.is_some()
                || self.free_arenas.is_some()
                || !self.locks.is_empty())
        {
            self.expand_compact_iso();
        }
        if self.algo == Algorithm::PcfrPlus && self.preds.is_none() {
            self.ensure_preds();
        }
        if !self.fits.is_empty() {
            self.prepare_fits();
        }
        self.sym_dirty = true;
        self.locks_moved = false;
        self.iteration += 1;
        let disc = Discounts::for_solve(self.algo, self.spot.board.len(), self.iteration)
            .regrets_ahead(self.algo, self.iteration, self.regrets_ahead);
        let rnr = self.rnr_active();
        self.sync_free_arenas(rnr);
        for p in 0..2usize {
            let nh = self.spot.hands[p].len();
            let mut out = Buf::zeroed(nh);
            match rnr {
                // the hero best-responds to the read/free mixture
                Some(r) if p != r.villain => self.cfr_rnr_hero(&r, &disc, &mut out),
                // the read villain (locks bind, main arenas), then the free
                // villain (profile locks off, his own arenas)
                Some(_) => {
                    for free in [false, true] {
                        out.fill(0.0);
                        self.cfr(
                            0,
                            p,
                            &self.spot.weights[p],
                            &self.spot.weights[1 - p],
                            Dealt::default(),
                            &disc,
                            free,
                            &mut out,
                        );
                    }
                }
                None => self.cfr(
                    0,
                    p,
                    &self.spot.weights[p],
                    &self.spot.weights[1 - p],
                    Dealt::default(),
                    &disc,
                    false,
                    &mut out,
                ),
            }
        }
        if !self.fits.is_empty() {
            self.fit_dual_step();
        }
    }

    /// Run until convergence or stop. The callback receives progress after each
    /// exploitability check; returning `false` stops the run.
    pub fn run(
        &mut self,
        opts: &RunOptions,
        stop: &AtomicBool,
        mut on_progress: impl FnMut(&Progress),
    ) -> Progress {
        let start = std::time::Instant::now();
        let mut last = Progress {
            iteration: self.iteration,
            exploit_chips: f64::NAN,
            exploit_pct_pot: f64::NAN,
            elapsed_secs: 0.0,
        };
        while self.iteration < opts.max_iterations && !stop.load(Ordering::Relaxed) {
            self.iterate();
            let check = self.iteration.is_multiple_of(opts.check_every.max(1))
                || self.iteration >= opts.max_iterations;
            if check {
                let e = self.exploitability();
                last = Progress {
                    iteration: self.iteration,
                    exploit_chips: e,
                    exploit_pct_pot: e / self.spot.tree.config.starting_pot * 100.0,
                    elapsed_secs: start.elapsed().as_secs_f64(),
                };
                on_progress(&last);
                if last.exploit_pct_pot <= opts.target_exploit_pct {
                    break;
                }
            }
        }
        last
    }

    #[inline]
    fn node(&self, idx: u32) -> &Node {
        &self.spot.tree.nodes[idx as usize]
    }

    #[inline]
    fn child_of(&self, node: &Node, i: usize) -> u32 {
        self.spot.tree.children[node.children_start as usize + i]
    }

    /// The lock in force at a node. `free` = the free villain's view under
    /// "trust the read": profile locks (the read) do not bind him; manual
    /// point locks still do.
    #[inline]
    pub(crate) fn lock_view(&self, node_idx: u32, free: bool) -> Option<&Vec<f32>> {
        if self.locks.is_empty() {
            return None;
        }
        let lock = self.locks.get(&node_idx)?;
        if free && self.is_read_lock(node_idx) {
            None
        } else {
            Some(lock)
        }
    }

    /// The (regret, strategy, prediction) arenas player `p` learns in: the
    /// free villain's own arenas under the free view while the dial is on,
    /// otherwise the main arenas.
    #[inline]
    pub(crate) fn arenas(&self, p: usize, free: bool) -> (&Store, &Store, Option<&Store>) {
        if free {
            if let Some(f) = self.free_arenas.as_deref().filter(|f| f.villain == p) {
                return (&f.regrets, &f.strat, f.preds.as_ref());
            }
        }
        (
            &self.regrets[p],
            &self.strat[p],
            self.preds.as_deref().map(|b| &b[p]),
        )
    }

    /// Current strategy from regret matching (or the locked strategy),
    /// written into `sigma` (na*nh). `free`: see `lock_view`.
    pub(crate) fn current_strategy(
        &self,
        node_idx: u32,
        node: &Node,
        sigma: &mut [f32],
        free: bool,
    ) {
        if let Some(lock) = self.lock_view(node_idx, free) {
            sigma.copy_from_slice(lock);
            return;
        }
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = self.data_off(node_idx, node);
        let (regrets, _, preds) = self.arenas(p, free);
        let preds = if self.algo == Algorithm::PcfrPlus {
            preds
        } else {
            None
        };
        match (regrets, preds) {
            (Store::F32(rb), None) => {
                regret_match(unsafe { rb.read_slice(off, n) }, na, nh, sigma);
            }
            (Store::F32(rb), Some(pred)) => {
                let r = unsafe { rb.read_slice(off, n) };
                let pr = match pred {
                    Store::F32(pb) => unsafe { pb.read_slice(off, n) },
                    _ => unreachable!("prediction store mismatch"),
                };
                for i in 0..n {
                    sigma[i] = r[i].max(0.0) + pr[i];
                }
                regret_match_inplace(sigma, na, nh);
            }
            (Store::I16 { q, .. }, None) => {
                // Regret matching normalizes per hand, so the scale cancels:
                // match directly on the quantized values.
                regret_match_q(unsafe { q.read_slice(off, n) }, na, nh, sigma);
            }
            (Store::I16 { q, scale }, Some(pred)) => {
                let qr = unsafe { q.read_slice(off, n) };
                let kr = unsafe { scale.read_at(node_idx as usize) } / 32767.0;
                let (qp, kp) = match pred {
                    Store::I16 { q, scale } => (
                        unsafe { q.read_slice(off, n) },
                        unsafe { scale.read_at(node_idx as usize) } / 32767.0,
                    ),
                    _ => unreachable!("prediction store mismatch"),
                };
                for i in 0..n {
                    sigma[i] = qr[i].max(0) as f32 * kr + qp[i] as f32 * kp;
                }
                regret_match_inplace(sigma, na, nh);
            }
            _ => unreachable!("regret store mismatch"),
        }
    }

    /// Apply the regret/strategy (and PCFR+ prediction) update at an action
    /// node owned by traverser `p`. `out` holds the sigma-weighted node value.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_node(
        &self,
        node_idx: u32,
        node: &Node,
        p: usize,
        sigma: &[f32],
        vals: &[f32],
        out: &[f32],
        reach_p: &[f32],
        disc: &Discounts,
        free: bool,
    ) {
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let n = na * nh;
        let off = self.data_off(node_idx, node);
        let (regret_store, strat_store, preds) = self.arenas(p, free);
        let preds = if self.algo == Algorithm::PcfrPlus {
            preds
        } else {
            None
        };
        match self.storage {
            Storage::F32 => {
                let regrets = match regret_store {
                    Store::F32(b) => unsafe { b.slice(off, n) },
                    _ => unreachable!(),
                };
                let strat = match strat_store {
                    Store::F32(b) => unsafe { b.slice(off, n) },
                    _ => unreachable!(),
                };
                let d_pos = disc.pos;
                let d_neg = disc.neg;
                let d_strat = disc.strat;
                for ((r_row, s_row), (v_row, sig_row)) in regrets
                    .chunks_exact_mut(nh)
                    .zip(strat.chunks_exact_mut(nh))
                    .zip(vals.chunks_exact(nh).zip(sigma.chunks_exact(nh)))
                {
                    for ((r, &v), &o) in r_row.iter_mut().zip(v_row).zip(out) {
                        let rv = *r;
                        let d = if rv > 0.0 { d_pos } else { d_neg };
                        *r = rv * d + (v - o);
                    }
                    for ((s, &rp), &sig) in s_row.iter_mut().zip(reach_p).zip(sig_row) {
                        *s = *s * d_strat + rp * sig;
                    }
                }
                if let Some(preds) = preds {
                    let pr = match preds {
                        Store::F32(b) => unsafe { b.slice(off, n) },
                        _ => unreachable!(),
                    };
                    for (pr_row, v_row) in pr.chunks_exact_mut(nh).zip(vals.chunks_exact(nh)) {
                        for ((p_dst, &v), &o) in pr_row.iter_mut().zip(v_row).zip(out) {
                            *p_dst = v - o;
                        }
                    }
                }
            }
            Storage::Compressed => {
                // Fused decode+update+max pass, then one quantize pass.
                let (rq, rscale) = match regret_store {
                    Store::I16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                    _ => unreachable!(),
                };
                let (sq, sscale) = match strat_store {
                    Store::U16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                    _ => unreachable!(),
                };
                let kr = unsafe { rscale.read_at(node_idx as usize) } / 32767.0;
                // Fold the strategy discount into the decode constant.
                let kss = unsafe { sscale.read_at(node_idx as usize) } / 65535.0 * disc.strat;
                let mut rbuf = Buf::for_overwrite(n);
                let mut sbuf = Buf::for_overwrite(n);
                let mut rmax = 0f32;
                let mut smax = 0f32;
                let d_pos = disc.pos;
                let d_neg = disc.neg;
                for (((rq_row, rb_row), (v_row, sq_row)), (sb_row, sig_row)) in rq
                    .chunks_exact(nh)
                    .zip(rbuf.chunks_exact_mut(nh))
                    .zip(vals.chunks_exact(nh).zip(sq.chunks_exact(nh)))
                    .zip(sbuf.chunks_exact_mut(nh).zip(sigma.chunks_exact(nh)))
                {
                    for (((&qv, rb), &v), &o) in
                        rq_row.iter().zip(rb_row.iter_mut()).zip(v_row).zip(out)
                    {
                        let d = if qv > 0 { d_pos } else { d_neg };
                        let nr = qv as f32 * kr * d + (v - o);
                        *rb = nr;
                        rmax = rmax.max(nr.abs());
                    }
                    for (((&sqv, sb), &rp), &sig) in sq_row
                        .iter()
                        .zip(sb_row.iter_mut())
                        .zip(reach_p)
                        .zip(sig_row)
                    {
                        let s = sqv as f32 * kss + rp * sig;
                        *sb = s;
                        smax = smax.max(s);
                    }
                }
                unsafe {
                    let seed = ((self.iteration as u64) << 32) | node_idx as u64;
                    rscale.write_at(
                        node_idx as usize,
                        crate::store::quantize_i16_unbiased(&rbuf, rmax, rq, seed),
                    );
                    sscale.write_at(
                        node_idx as usize,
                        crate::store::quantize_u16_unbiased(
                            &sbuf,
                            smax,
                            sq,
                            seed ^ 0xD1B54A32D192ED03,
                        ),
                    );
                }
                if let Some(preds) = preds {
                    let mut pmax = 0f32;
                    for a in 0..na {
                        let base = a * nh;
                        for i in 0..nh {
                            let delta = vals[base + i] - out[i];
                            rbuf[base + i] = delta;
                            pmax = pmax.max(delta.abs());
                        }
                    }
                    let (pq, pscale) = match preds {
                        Store::I16 { q, scale } => (unsafe { q.slice(off, n) }, scale),
                        _ => unreachable!(),
                    };
                    unsafe {
                        pscale.write_at(
                            node_idx as usize,
                            crate::store::quantize_i16(&rbuf, pmax, pq),
                        );
                    }
                }
            }
        }
    }

    /// Vector-form CFR traversal for traverser `p`.
    /// `out` must be zeroed on entry; receives counterfactual values for p's hands.
    #[allow(clippy::too_many_arguments)]
    fn cfr(
        &self,
        node_idx: u32,
        p: usize,
        reach_p: &[f32],
        reach_o: &[f32],
        dealt: Dealt,
        disc: &Discounts,
        free: bool,
        out: &mut [f32],
    ) {
        let mut scratch = Scratch::new();
        self.cfr_s(
            node_idx,
            p,
            reach_p,
            reach_o,
            dealt,
            disc,
            free,
            out,
            &mut scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn cfr_s(
        &self,
        node_idx: u32,
        p: usize,
        reach_p: &[f32],
        reach_o: &[f32],
        dealt: Dealt,
        disc: &Discounts,
        free: bool,
        out: &mut [f32],
        scratch: &mut Scratch,
    ) {
        #[cfg(test)]
        self.traversal_visits.fetch_add(1, Ordering::Relaxed);
        // Zero opponent reach makes counterfactual values zero, but NOT the
        // traverser's own realization-weighted average-strategy update.
        // Visiting these branches also applies their regret discounts. Skipping
        // them leaves stale averages and can prevent deep all-in convergence.
        let node = self.node(node_idx);
        // Leaves and action-free all-in runouts have no learning state.
        if matches!(node.kind, KIND_TERM_FOLD | KIND_TERM_SHOWDOWN | KIND_CHANCE)
            && reach_o.iter().all(|&r| r <= 0.0)
            && (node.kind != KIND_CHANCE || self.action_free_runout(node))
        {
            return;
        }
        let spot = &*self.spot;
        match node.kind {
            KIND_TERM_FOLD => {
                spot.fold_values(node_idx, node, p, reach_o, out);
            }
            KIND_TERM_SHOWDOWN => {
                spot.showdown_values(node_idx, node, &dealt, p, reach_o, out);
            }
            KIND_CHANCE => {
                self.chance_node_s(node, p, reach_p, reach_o, dealt, disc, free, out, scratch);
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                let par_actions = dealt.len == 0 && na > 1 && node.street == spot.tree.root_street;
                if node.player as usize == p {
                    let nh = spot.hands[p].len();
                    let locked = self.lock_view(node_idx, free).is_some();
                    if na == 1 {
                        self.cfr_s(
                            self.child_of(node, 0),
                            p,
                            reach_p,
                            reach_o,
                            dealt,
                            disc,
                            free,
                            out,
                            scratch,
                        );
                        return;
                    }
                    let mut sigma = scratch.take_overwrite(na * nh);
                    self.current_strategy(node_idx, node, &mut sigma, free);
                    let mut vals = scratch.take_zeroed(na * nh);
                    if par_actions {
                        vals.par_chunks_exact_mut(nh)
                            .enumerate()
                            .for_each(|(a, val_out)| {
                                let mut local_scratch = Scratch::new();
                                let sig = &sigma[a * nh..(a + 1) * nh];
                                let mut reach_buf = local_scratch.take_overwrite(nh);
                                for ((dst, &rp), &s) in reach_buf.iter_mut().zip(reach_p).zip(sig) {
                                    *dst = rp * s;
                                }
                                self.cfr_s(
                                    self.child_of(node, a),
                                    p,
                                    &reach_buf,
                                    reach_o,
                                    dealt,
                                    disc,
                                    free,
                                    val_out,
                                    &mut local_scratch,
                                );
                            });
                    } else {
                        let mut reach_buf = scratch.take_overwrite(nh);
                        for a in 0..na {
                            let sig = &sigma[a * nh..(a + 1) * nh];
                            for ((dst, &rp), &s) in reach_buf.iter_mut().zip(reach_p).zip(sig) {
                                *dst = rp * s;
                            }
                            self.cfr_s(
                                self.child_of(node, a),
                                p,
                                &reach_buf,
                                reach_o,
                                dealt,
                                disc,
                                free,
                                &mut vals[a * nh..(a + 1) * nh],
                                scratch,
                            );
                        }
                        scratch.put(reach_buf);
                    }
                    if !self.fits.is_empty() {
                        if let Some(fit) = self.fits.get(&node_idx) {
                            fit.apply(&sigma, reach_p, &mut vals, na, nh);
                        }
                    }
                    for (sig, val) in sigma.chunks_exact(nh).zip(vals.chunks_exact(nh)) {
                        for ((o, &s), &v) in out.iter_mut().zip(sig).zip(val) {
                            *o += s * v;
                        }
                    }
                    if !locked {
                        self.update_node(
                            node_idx, node, p, &sigma, &vals, out, reach_p, disc, free,
                        );
                    }
                    scratch.put(vals);
                    scratch.put(sigma);
                } else if na == 1 {
                    self.cfr_s(
                        self.child_of(node, 0),
                        p,
                        reach_p,
                        reach_o,
                        dealt,
                        disc,
                        free,
                        out,
                        scratch,
                    );
                } else {
                    let o = 1 - p;
                    let nh_o = spot.hands[o].len();
                    let mut sigma = scratch.take_overwrite(na * nh_o);
                    self.current_strategy(node_idx, node, &mut sigma, free);
                    let nh = spot.hands[p].len();
                    if par_actions {
                        let partial: Vec<Vec<f32>> = (0..na)
                            .into_par_iter()
                            .map(|a| {
                                let mut local_scratch = Scratch::new();
                                let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                                let mut reach_buf = local_scratch.take_overwrite(nh_o);
                                for ((dst, &ro), &s) in reach_buf.iter_mut().zip(reach_o).zip(sig) {
                                    *dst = ro * s;
                                }
                                let mut child_out = vec![0.0f32; nh];
                                self.cfr_s(
                                    self.child_of(node, a),
                                    p,
                                    reach_p,
                                    &reach_buf,
                                    dealt,
                                    disc,
                                    free,
                                    &mut child_out,
                                    &mut local_scratch,
                                );
                                child_out
                            })
                            .collect();
                        for child_out in &partial {
                            for (dst, &v) in out.iter_mut().zip(child_out.iter()) {
                                *dst += v;
                            }
                        }
                    } else {
                        let mut reach_buf = scratch.take_overwrite(nh_o);
                        let mut child_out = scratch.take_overwrite(nh);
                        for a in 0..na {
                            let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                            for ((dst, &ro), &s) in reach_buf.iter_mut().zip(reach_o).zip(sig) {
                                *dst = ro * s;
                            }
                            child_out.fill(0.0);
                            self.cfr_s(
                                self.child_of(node, a),
                                p,
                                reach_p,
                                &reach_buf,
                                dealt,
                                disc,
                                free,
                                &mut child_out,
                                scratch,
                            );
                            for (dst, &v) in out.iter_mut().zip(child_out.iter()) {
                                *dst += v;
                            }
                        }
                        scratch.put(child_out);
                        scratch.put(reach_buf);
                    }
                    scratch.put(sigma);
                }
            }
            _ => unreachable!(),
        }
    }

    /// CFR chance-node traversal reusing per-thread `Scratch` buffers.
    /// Avoids `Vec<(u8, Buf)>` allocation on sequential isomorphic chance nodes
    /// (e.g. Turn->River on paired boards).
    #[allow(clippy::too_many_arguments)]
    fn chance_node_s(
        &self,
        node: &Node,
        p: usize,
        reach_p: &[f32],
        reach_o: &[f32],
        dealt: Dealt,
        disc: &Discounts,
        free: bool,
        out: &mut [f32],
        scratch: &mut Scratch,
    ) {
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        let nh_o = spot.hands[1 - p].len();
        let divisor = (46 - node.street as i32) as f32;

        let mut cards_arr = [0u8; 52];
        let mut ncards = 0usize;
        let children_base = node.children_start as usize;
        for c in 0..52u8 {
            if spot.tree.children[children_base + c as usize] != SENTINEL && !dealt.contains(c) {
                cards_arr[ncards] = c;
                ncards += 1;
            }
        }
        let cards = &cards_arr[..ncards];

        let mut rep_of = [255u8; 52];
        let mut perm_of = [0usize; 52];
        let mut has_non_trivial_iso = false;
        if self.use_isomorphism && spot.suit_perms.len() > 1 {
            let (valid_arr, valid_len) = spot.perms_fixing_buf(&dealt);
            if valid_len > 1 {
                let valid = &valid_arr[..valid_len];
                for &c in cards {
                    let mut rep = c;
                    let mut k_rep = 0usize;
                    for &k in valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    rep_of[c as usize] = rep;
                    perm_of[c as usize] = k_rep;
                    if rep != c {
                        has_non_trivial_iso = true;
                    }
                }
            } else {
                for &c in cards {
                    rep_of[c as usize] = c;
                }
            }
        } else {
            for &c in cards {
                rep_of[c as usize] = c;
            }
        }

        let parallel = dealt.len == 0 && cards.len() > 1;
        if !parallel {
            let mut rp = scratch.take_overwrite(nh);
            let mut ro = scratch.take_overwrite(reach_o.len());
            let mut child_out = scratch.take_overwrite(nh);
            let hands_p = &spot.hands[p];
            let hands_o = &spot.hands[1 - p];
            if !has_non_trivial_iso {
                for &c in cards {
                    let child = spot.tree.children[children_base + c as usize];
                    let cm = 1u64 << c;
                    for ((dst, h), &src) in rp.iter_mut().zip(hands_p).zip(reach_p) {
                        *dst = if h.mask & cm != 0 { 0.0 } else { src };
                    }
                    if nh_o > 0 {
                        for (dst, src) in ro.chunks_exact_mut(nh_o).zip(reach_o.chunks_exact(nh_o))
                        {
                            for ((d, h), &s) in dst.iter_mut().zip(hands_o).zip(src) {
                                *d = if h.mask & cm != 0 { 0.0 } else { s };
                            }
                        }
                    }
                    child_out.fill(0.0);
                    self.cfr_s(
                        child,
                        p,
                        &rp,
                        &ro,
                        dealt.push(c),
                        disc,
                        free,
                        &mut child_out,
                        scratch,
                    );
                    for ((o, h), &v) in out.iter_mut().zip(hands_p).zip(child_out.iter()) {
                        if h.mask & cm == 0 {
                            *o += v;
                        }
                    }
                }
            } else {
                for &rep in cards {
                    if rep_of[rep as usize] != rep {
                        continue;
                    }
                    let child = spot.tree.children[children_base + rep as usize];
                    let rm = 1u64 << rep;
                    for ((dst, h), &src) in rp.iter_mut().zip(hands_p).zip(reach_p) {
                        *dst = if h.mask & rm != 0 { 0.0 } else { src };
                    }
                    if nh_o > 0 {
                        for (dst, src) in ro.chunks_exact_mut(nh_o).zip(reach_o.chunks_exact(nh_o))
                        {
                            for ((d, h), &s) in dst.iter_mut().zip(hands_o).zip(src) {
                                *d = if h.mask & rm != 0 { 0.0 } else { s };
                            }
                        }
                    }
                    child_out.fill(0.0);
                    self.cfr_s(
                        child,
                        p,
                        &rp,
                        &ro,
                        dealt.push(rep),
                        disc,
                        free,
                        &mut child_out,
                        scratch,
                    );
                    for &c in cards {
                        if rep_of[c as usize] != rep {
                            continue;
                        }
                        let cm = 1u64 << c;
                        if c == rep {
                            for ((o, h), &v) in out.iter_mut().zip(hands_p).zip(child_out.iter()) {
                                if h.mask & cm == 0 {
                                    *o += v;
                                }
                            }
                        } else {
                            let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                            for ((o, h), &idx) in out.iter_mut().zip(hands_p).zip(tbl) {
                                if h.mask & cm == 0 {
                                    *o += child_out[idx as usize];
                                }
                            }
                        }
                    }
                }
            }
            scratch.put(child_out);
            scratch.put(ro);
            scratch.put(rp);
            let inv = 1.0 / divisor;
            for x in out.iter_mut() {
                *x *= inv;
            }
            return;
        }

        let mut reps_arr = [0u8; 52];
        let mut nreps = 0usize;
        for &c in cards {
            if rep_of[c as usize] == c {
                reps_arr[nreps] = c;
                nreps += 1;
            }
        }
        let reps = &reps_arr[..nreps];
        let results: Vec<(u8, Vec<f32>)> = reps
            .par_iter()
            .map(|&c| {
                let mut local_scratch = Scratch::new();
                let child = self.spot.tree.children[children_base + c as usize];
                let cm = 1u64 << c;
                let mut rp = local_scratch.take_overwrite(nh);
                for ((dst, h), &src) in rp.iter_mut().zip(spot.hands[p].iter()).zip(reach_p) {
                    *dst = if h.mask & cm != 0 { 0.0 } else { src };
                }
                let mut ro = local_scratch.take_overwrite(reach_o.len());
                if nh_o > 0 {
                    for (dst, src) in ro.chunks_exact_mut(nh_o).zip(reach_o.chunks_exact(nh_o)) {
                        for ((d, h), &s) in dst.iter_mut().zip(spot.hands[1 - p].iter()).zip(src) {
                            *d = if h.mask & cm != 0 { 0.0 } else { s };
                        }
                    }
                }
                let mut child_out = vec![0.0f32; nh];
                self.cfr_s(
                    child,
                    p,
                    &rp,
                    &ro,
                    dealt.push(c),
                    disc,
                    free,
                    &mut child_out,
                    &mut local_scratch,
                );
                (c, child_out)
            })
            .collect();

        let mut by_card: [Option<&[f32]>; 52] = [None; 52];
        for (c, v) in &results {
            by_card[*c as usize] = Some(&v[..]);
        }
        for &c in cards {
            let rep = rep_of[c as usize];
            let child_out = by_card[rep as usize].expect("orbit rep traversed");
            let cm = 1u64 << c;
            if c == rep {
                for ((o, h), &v) in out.iter_mut().zip(spot.hands[p].iter()).zip(child_out) {
                    if h.mask & cm == 0 {
                        *o += v;
                    }
                }
            } else {
                let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                for ((o, h), &idx) in out.iter_mut().zip(spot.hands[p].iter()).zip(tbl) {
                    if h.mask & cm == 0 {
                        *o += child_out[idx as usize];
                    }
                }
            }
        }
        let inv = 1.0 / divisor;
        for x in out.iter_mut() {
            *x *= inv;
        }
    }

    /// TreeBuilder gives ordinary chance nodes action-node children; all-in
    /// runouts have homogeneous chance/terminal chains instead. One path thus
    /// distinguishes the two, with at most two streets and no per-node cache.
    /// Tests compare this classification with every descendant in built trees.
    #[inline]
    pub(crate) fn action_free_runout(&self, node: &Node) -> bool {
        if node.kind != KIND_CHANCE {
            return false;
        }
        let mut current = node;
        loop {
            match current.kind {
                KIND_CHANCE => {
                    let start = current.children_start as usize;
                    let children =
                        &self.spot.tree.children[start..start + current.num_children as usize];
                    let Some(&child) = children.iter().find(|&&c| c != SENTINEL) else {
                        return false;
                    };
                    let next = self.node(child);
                    if next.kind == KIND_CHANCE && next.street <= current.street {
                        return false;
                    }
                    current = next;
                }
                KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => return true,
                _ => return false,
            }
        }
    }

    /// Shared chance-node logic for all traversal kinds. `recurse` is called
    /// per valid card with fresh reach vectors and a zeroed output buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chance_node<F>(
        &self,
        node: &Node,
        p: usize,
        reach_p: &[f32],
        reach_o: &[f32],
        dealt: Dealt,
        out: &mut [f32],
        recurse: F,
    ) where
        F: Fn(&Self, u32, &[f32], &[f32], Dealt, &mut [f32]) + Sync,
    {
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        let nh_o = spot.hands[1 - p].len();
        let divisor = (46 - node.street as i32) as f32; // turn: 45, river: 44

        let mut cards_arr = [0u8; 52];
        let mut ncards = 0usize;
        for c in 0..52u8 {
            if spot.tree.children[node.children_start as usize + c as usize] != SENTINEL
                && !dealt.contains(c)
            {
                cards_arr[ncards] = c;
                ncards += 1;
            }
        }
        let cards = &cards_arr[..ncards];

        // Suit isomorphism: group cards into orbits under the suit symmetries
        // that fix the board and dealt cards; traverse one representative per
        // orbit and synthesize the others via hand-index permutation
        // (cfv_c[h] == cfv_rep[sigma(h)] exactly, because orbit branches share
        // their strategy by construction).
        let mut rep_of = [255u8; 52];
        let mut perm_of = [0usize; 52];
        let mut has_non_trivial_iso = false;
        if self.use_isomorphism && spot.suit_perms.len() > 1 {
            let (valid_arr, valid_len) = spot.perms_fixing_buf(&dealt);
            if valid_len > 1 {
                let valid = &valid_arr[..valid_len];
                for &c in cards {
                    let mut rep = c;
                    let mut k_rep = 0usize;
                    for &k in valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    rep_of[c as usize] = rep;
                    perm_of[c as usize] = k_rep;
                    if rep != c {
                        has_non_trivial_iso = true;
                    }
                }
            } else {
                for &c in cards {
                    rep_of[c as usize] = c;
                }
            }
        } else {
            for &c in cards {
                rep_of[c as usize] = c;
            }
        }

        // Parallelize at the outer chance layer (dealt.len == 0), including
        // flop all-in runouts (49x48 = 2,352 showdowns per all-in line).
        // Nested Rayon parallelism on Turn->River inside an already-parallel
        // Flop->Turn sweep is skipped to avoid scheduling/allocation overhead.
        let parallel = dealt.len == 0 && cards.len() > 1;

        if !parallel {
            // Fast sequential path with zero Vec allocation: reuse 3 scratch buffers
            // across all representative cards (both with and without isomorphism).
            let mut rp = Buf::for_overwrite(nh);
            let mut ro = Buf::for_overwrite(reach_o.len());
            let mut child_out = Buf::for_overwrite(nh);
            let hands_p = &spot.hands[p];
            let hands_o = &spot.hands[1 - p];
            let children_base = node.children_start as usize;
            if !has_non_trivial_iso {
                for &c in cards {
                    let child = spot.tree.children[children_base + c as usize];
                    let cm = 1u64 << c;
                    for ((dst, h), &src) in rp.iter_mut().zip(hands_p).zip(reach_p) {
                        *dst = if h.mask & cm != 0 { 0.0 } else { src };
                    }
                    if nh_o > 0 {
                        for (dst, src) in ro.chunks_exact_mut(nh_o).zip(reach_o.chunks_exact(nh_o))
                        {
                            for ((d, h), &s) in dst.iter_mut().zip(hands_o).zip(src) {
                                *d = if h.mask & cm != 0 { 0.0 } else { s };
                            }
                        }
                    }
                    child_out.fill(0.0);
                    recurse(self, child, &rp, &ro, dealt.push(c), &mut child_out);
                    for ((o, h), &v) in out.iter_mut().zip(hands_p).zip(child_out.iter()) {
                        if h.mask & cm == 0 {
                            *o += v;
                        }
                    }
                }
            } else {
                for &rep in cards {
                    if rep_of[rep as usize] != rep {
                        continue;
                    }
                    let child = spot.tree.children[children_base + rep as usize];
                    let rm = 1u64 << rep;
                    for ((dst, h), &src) in rp.iter_mut().zip(hands_p).zip(reach_p) {
                        *dst = if h.mask & rm != 0 { 0.0 } else { src };
                    }
                    if nh_o > 0 {
                        for (dst, src) in ro.chunks_exact_mut(nh_o).zip(reach_o.chunks_exact(nh_o))
                        {
                            for ((d, h), &s) in dst.iter_mut().zip(hands_o).zip(src) {
                                *d = if h.mask & rm != 0 { 0.0 } else { s };
                            }
                        }
                    }
                    child_out.fill(0.0);
                    recurse(self, child, &rp, &ro, dealt.push(rep), &mut child_out);
                    for &c in cards {
                        if rep_of[c as usize] != rep {
                            continue;
                        }
                        let cm = 1u64 << c;
                        if c == rep {
                            for ((o, h), &v) in out.iter_mut().zip(hands_p).zip(child_out.iter()) {
                                if h.mask & cm == 0 {
                                    *o += v;
                                }
                            }
                        } else {
                            let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                            for ((o, h), &idx) in out.iter_mut().zip(hands_p).zip(tbl) {
                                if h.mask & cm == 0 {
                                    *o += child_out[idx as usize];
                                }
                            }
                        }
                    }
                }
            }
            let inv = 1.0 / divisor;
            for x in out.iter_mut() {
                *x *= inv;
            }
            return;
        }

        let mut reps_arr = [0u8; 52];
        let mut nreps = 0usize;
        for &c in cards {
            if rep_of[c as usize] == c {
                reps_arr[nreps] = c;
                nreps += 1;
            }
        }
        let reps = &reps_arr[..nreps];

        let run_child = |c: u8| -> (u8, Buf) {
            let child = self.spot.tree.children[node.children_start as usize + c as usize];
            let cm = 1u64 << c;
            let mut rp = Buf::for_overwrite(nh);
            for ((dst, h), &src) in rp.iter_mut().zip(spot.hands[p].iter()).zip(reach_p) {
                *dst = if h.mask & cm != 0 { 0.0 } else { src };
            }
            // `reach_o` may hold several stacked opponent reach blocks
            // (the read and free villains under "trust the read").
            let mut ro = Buf::for_overwrite(reach_o.len());
            if nh_o > 0 {
                for (dst, src) in ro.chunks_exact_mut(nh_o).zip(reach_o.chunks_exact(nh_o)) {
                    for ((d, h), &s) in dst.iter_mut().zip(spot.hands[1 - p].iter()).zip(src) {
                        *d = if h.mask & cm != 0 { 0.0 } else { s };
                    }
                }
            }
            let mut child_out = Buf::zeroed(nh);
            recurse(self, child, &rp, &ro, dealt.push(c), &mut child_out);
            (c, child_out)
        };

        let results: Vec<(u8, Buf)> = if parallel {
            reps.par_iter().map(|&c| run_child(c)).collect()
        } else {
            reps.iter().map(|&c| run_child(c)).collect()
        };

        let mut by_card: [Option<&[f32]>; 52] = [None; 52];
        for (c, v) in &results {
            by_card[*c as usize] = Some(&v[..]);
        }
        for &c in cards {
            let rep = rep_of[c as usize];
            let child_out = by_card[rep as usize].expect("orbit rep traversed");
            let cm = 1u64 << c;
            if c == rep {
                for ((o, h), &v) in out.iter_mut().zip(spot.hands[p].iter()).zip(child_out) {
                    if h.mask & cm == 0 {
                        *o += v;
                    }
                }
            } else {
                let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                for ((o, h), &idx) in out.iter_mut().zip(spot.hands[p].iter()).zip(tbl) {
                    if h.mask & cm == 0 {
                        *o += child_out[idx as usize];
                    }
                }
            }
        }
        let inv = 1.0 / divisor;
        for x in out.iter_mut() {
            *x *= inv;
        }
    }

    /// Average strategy (normalized cumulative strategy) for a node, written
    /// into `sigma` (na*nh). Locked nodes return the locked strategy.
    pub fn average_strategy_into(&self, node_idx: u32, node: &Node, sigma: &mut [f32]) {
        self.average_strategy_view(node_idx, node, sigma, false)
    }

    /// `average_strategy_into` under a lock view (see `lock_view`).
    pub(crate) fn average_strategy_view(
        &self,
        node_idx: u32,
        node: &Node,
        sigma: &mut [f32],
        free: bool,
    ) {
        if let Some(lock) = self.lock_view(node_idx, free) {
            sigma.copy_from_slice(lock);
            return;
        }
        let p = node.player as usize;
        let na = node.num_children as usize;
        if na == 1 {
            sigma.fill(1.0);
            return;
        }
        let Some((src_idx, src_off, perm_k)) = self.resolve_store_node(node_idx, node) else {
            // Unreachable duplicate-card node under CompactIso has no arena slice.
            let u = 1.0 / na.max(1) as f32;
            sigma.fill(u);
            return;
        };
        let strat = self.arenas(p, free).1;
        match perm_k {
            None => self.strategy_from_at(strat, src_off, node, sigma),
            Some(k) => {
                let canon_node = &self.spot.tree.nodes[src_idx as usize];
                let nh = self.spot.hands[p].len();
                let mut tmp = vec![0.0f32; na * nh];
                self.strategy_from_at(strat, src_off, canon_node, &mut tmp);
                let tbl = &self.spot.hand_perm[p][k];
                for a in 0..na {
                    let sb = &tmp[a * nh..(a + 1) * nh];
                    let db = &mut sigma[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
            }
        }
    }

    /// Average strategy from the accumulated strategy arena, IGNORING any lock
    /// on the node. This is the stable base for (re)computing a lock, so
    /// re-locking never compounds onto an already-locked strategy.
    /// Average strategy of `node` from the solver's own strategy arena
    /// (ignores locks). Safely resolves `CompactIso` offsets and twin nodes.
    pub fn solved_strategy_into(&self, node_idx: u32, node: &Node, sigma: &mut [f32]) {
        let p = node.player as usize;
        let na = node.num_children as usize;
        if na == 1 {
            sigma.fill(1.0);
            return;
        }
        let Some((src_idx, src_off, perm_k)) = self.resolve_store_node(node_idx, node) else {
            let u = 1.0 / na.max(1) as f32;
            sigma.fill(u);
            return;
        };
        let _ = src_idx;
        match perm_k {
            None => self.strategy_from_at(&self.strat[p], src_off, node, sigma),
            Some(k) => {
                let canon_node = &self.spot.tree.nodes[src_idx as usize];
                let nh = self.spot.hands[p].len();
                let mut tmp = vec![0.0f32; na * nh];
                self.strategy_from_at(&self.strat[p], src_off, canon_node, &mut tmp);
                let tbl = &self.spot.hand_perm[p][k];
                for a in 0..na {
                    let sb = &tmp[a * nh..(a + 1) * nh];
                    let db = &mut sigma[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
            }
        }
    }

    /// Normalized cumulative strategy of `node` from the strategy arena `store`
    /// at the resolved offset `off`.
    pub(crate) fn strategy_from_at(&self, store: &Store, off: u64, node: &Node, sigma: &mut [f32]) {
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        if na == 1 {
            sigma.fill(1.0);
            return;
        }
        match store {
            Store::F32(b) => {
                let strat = unsafe { b.read_slice(off, na * nh) };
                for i in 0..nh {
                    let mut sum = 0f64;
                    for a in 0..na {
                        sum += strat[a * nh + i].max(0.0) as f64;
                    }
                    if sum > 1e-12 {
                        for a in 0..na {
                            sigma[a * nh + i] = (strat[a * nh + i].max(0.0) as f64 / sum) as f32;
                        }
                    } else {
                        let u = 1.0 / na as f32;
                        for a in 0..na {
                            sigma[a * nh + i] = u;
                        }
                    }
                }
            }
            // Normalization cancels the scale: average directly on quants.
            Store::U16 { q, .. } => {
                let qs = unsafe { q.read_slice(off, na * nh) };
                for i in 0..nh {
                    let mut sum = 0u32;
                    for a in 0..na {
                        sum += qs[a * nh + i] as u32;
                    }
                    if sum > 0 {
                        let inv = 1.0 / sum as f32;
                        for a in 0..na {
                            sigma[a * nh + i] = qs[a * nh + i] as f32 * inv;
                        }
                    } else {
                        let u = 1.0 / na as f32;
                        for a in 0..na {
                            sigma[a * nh + i] = u;
                        }
                    }
                }
            }
            _ => unreachable!("strategy store mismatch"),
        }
    }

    /// Average strategy as a fresh Vec (see `average_strategy_into`).
    pub fn average_strategy(&self, node_idx: u32, node: &Node) -> Vec<f32> {
        let p = node.player as usize;
        let nh = self.spot.hands[p].len();
        let na = node.num_children as usize;
        let mut sigma = vec![0f32; na * nh];
        self.average_strategy_into(node_idx, node, &mut sigma);
        sigma
    }
}

impl Solver {
    /// Mark sibling chance branches as stale (e.g. after the GPU wrote fresh
    /// data into the representative branches only).
    /// Whether branches left out by suit symmetry are out of date.
    pub(crate) fn is_sym_dirty(&self) -> bool {
        self.sym_dirty
    }

    pub fn mark_sym_dirty(&mut self) {
        self.sym_dirty = true;
    }

    /// Copy solved data from representative chance branches into their
    /// isomorphic siblings (suit-permuted), so queries and saves see a fully
    /// populated tree. Cheap no-op when nothing changed or no symmetry exists.
    pub fn ensure_symmetric(&mut self) {
        if self.compact_iso.is_some() {
            // Canonical-only compact arenas resolve twin nodes on demand in
            // average_strategy_view; do NOT expand (would allocate ~2x RAM).
            self.sym_dirty = false;
            return;
        }
        if !self.sym_dirty || !self.use_isomorphism || self.spot.suit_perms.len() < 2 {
            self.sym_dirty = false;
            return;
        }
        self.symmetrize_node(0, Dealt::default());
        self.sym_dirty = false;
    }

    fn symmetrize_node(&self, node_idx: u32, dealt: Dealt) {
        let spot = &*self.spot;
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_ACTION => {
                for a in 0..node.num_children as usize {
                    let child = spot.tree.children[node.children_start as usize + a];
                    self.symmetrize_node(child, dealt);
                }
            }
            KIND_CHANCE => {
                let valid = spot.perms_fixing(&dealt);
                let mut cards = [0u8; 52];
                let mut ncards = 0usize;
                for c in 0..52u8 {
                    if spot.tree.children[node.children_start as usize + c as usize] != SENTINEL
                        && !dealt.contains(c)
                    {
                        cards[ncards] = c;
                        ncards += 1;
                    }
                }
                let mut reps = Vec::with_capacity(ncards);
                let mut copies = Vec::with_capacity(ncards);
                for &c in &cards[..ncards] {
                    let mut rep = c;
                    let mut k_rep = 0usize;
                    for &k in &valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    if c == rep {
                        reps.push(c);
                    } else {
                        copies.push((c, rep, k_rep));
                    }
                }
                // First finish the representatives' own subtrees (disjoint
                // branches; parallel across turn/river reps)...
                let parallel = reps.len() > 1 && dealt.len == 0;
                if parallel {
                    reps.par_iter().for_each(|&c| {
                        let child = spot.tree.children[node.children_start as usize + c as usize];
                        self.symmetrize_node(child, dealt.push(c));
                    });
                } else {
                    for &c in &reps {
                        let child = spot.tree.children[node.children_start as usize + c as usize];
                        self.symmetrize_node(child, dealt.push(c));
                    }
                }
                // ...then transport them onto the other orbit members. Each
                // destination branch owns disjoint node indices and arena ranges.
                if parallel && copies.len() > 1 {
                    copies.par_iter().for_each(|&(c, rep, k)| {
                        let src = spot.tree.children[node.children_start as usize + rep as usize];
                        let dst = spot.tree.children[node.children_start as usize + c as usize];
                        self.copy_branch(src, dst, k);
                    });
                } else {
                    for &(c, rep, k) in &copies {
                        let src = spot.tree.children[node.children_start as usize + rep as usize];
                        let dst = spot.tree.children[node.children_start as usize + c as usize];
                        self.copy_branch(src, dst, k);
                    }
                }
            }
            _ => {}
        }
    }

    /// Permute one arena block directly in its native storage representation
    /// (zero decode/re-encode for compressed stores: permuting hands preserves
    /// the node's exact scale).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn permute_store(
        store: &Store,
        src_idx: u32,
        src_off: u64,
        dst_idx: u32,
        dst_off: u64,
        na: usize,
        nh: usize,
        tbl: &[u16],
    ) {
        let n = na * nh;
        match store {
            Store::F32(b) => {
                let s = b.read_slice(src_off, n);
                let d = b.slice(dst_off, n);
                for a in 0..na {
                    let sb = &s[a * nh..(a + 1) * nh];
                    let db = &mut d[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
            }
            Store::I16 { q, scale } => {
                let s = q.read_slice(src_off, n);
                let d = q.slice(dst_off, n);
                for a in 0..na {
                    let sb = &s[a * nh..(a + 1) * nh];
                    let db = &mut d[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
                scale.write_at(dst_idx as usize, scale.read_at(src_idx as usize));
            }
            Store::U16 { q, scale } => {
                let s = q.read_slice(src_off, n);
                let d = q.slice(dst_off, n);
                for a in 0..na {
                    let sb = &s[a * nh..(a + 1) * nh];
                    let db = &mut d[a * nh..(a + 1) * nh];
                    for i in 0..nh {
                        db[i] = sb[tbl[i] as usize];
                    }
                }
                scale.write_at(dst_idx as usize, scale.read_at(src_idx as usize));
            }
        }
    }

    /// Copy all solver data below `src` onto the structurally identical
    /// branch below `dst`, permuting hands (and cards) by suit_perms[k].
    /// PCFR+ predictions are not copied: CFR only ever traverses orbit
    /// representatives, so sibling predictions are never read.
    fn copy_branch(&self, src_idx: u32, dst_idx: u32, k: usize) {
        let spot = &*self.spot;
        let src = &spot.tree.nodes[src_idx as usize];
        let dst = &spot.tree.nodes[dst_idx as usize];
        debug_assert_eq!(src.kind, dst.kind);
        match src.kind {
            KIND_ACTION => {
                let p = src.player as usize;
                let nh = spot.hands[p].len();
                let na = src.num_children as usize;
                let n = na * nh;
                let tbl = &spot.hand_perm[p][k];
                let lock = self.locks.get(&src_idx);
                unsafe {
                    Self::permute_store(
                        &self.regrets[p],
                        src_idx,
                        src.data_offset,
                        dst_idx,
                        dst.data_offset,
                        na,
                        nh,
                        tbl,
                    );
                    if let Some(l) = lock {
                        // locked source: materialize the locked sigma so
                        // average_strategy() on the copy matches it
                        let mut dst_s = Buf::for_overwrite(n);
                        for a in 0..na {
                            for i in 0..nh {
                                dst_s[a * nh + i] = l[a * nh + tbl[i] as usize];
                            }
                        }
                        self.strat[p].write_f32(dst_idx, dst.data_offset, n, &dst_s);
                    } else {
                        Self::permute_store(
                            &self.strat[p],
                            src_idx,
                            src.data_offset,
                            dst_idx,
                            dst.data_offset,
                            na,
                            nh,
                            tbl,
                        );
                    }
                }
                // the free villain's own arenas ("trust the read"): same
                // transport, materializing only the locks that bind him
                if let Some(f) = self.free_arenas.as_deref().filter(|f| f.villain == p) {
                    let free_lock = self.lock_view(src_idx, true);
                    unsafe {
                        Self::permute_store(
                            &f.regrets,
                            src_idx,
                            src.data_offset,
                            dst_idx,
                            dst.data_offset,
                            na,
                            nh,
                            tbl,
                        );
                        if let Some(l) = free_lock {
                            let mut dst_s = Buf::for_overwrite(n);
                            for a in 0..na {
                                for i in 0..nh {
                                    dst_s[a * nh + i] = l[a * nh + tbl[i] as usize];
                                }
                            }
                            f.strat.write_f32(dst_idx, dst.data_offset, n, &dst_s);
                        } else {
                            Self::permute_store(
                                &f.strat,
                                src_idx,
                                src.data_offset,
                                dst_idx,
                                dst.data_offset,
                                na,
                                nh,
                                tbl,
                            );
                        }
                    }
                }
                for a in 0..na {
                    let sc = spot.tree.children[src.children_start as usize + a];
                    let dc = spot.tree.children[dst.children_start as usize + a];
                    self.copy_branch(sc, dc, k);
                }
            }
            KIND_CHANCE => {
                for x in 0..52u8 {
                    let dc = spot.tree.children[dst.children_start as usize + x as usize];
                    if dc == SENTINEL {
                        continue;
                    }
                    let sx = crate::cards::permute_card(x, &spot.suit_perms[k]);
                    let sc = spot.tree.children[src.children_start as usize + sx as usize];
                    self.copy_branch(sc, dc, k);
                }
            }
            _ => {}
        }
    }
}

/// Hands regret matching works on at a time. It goes action by action over a
/// block of hands, which compiles to vector code; hand by hand it does not.
/// Each hand's sum still adds its actions in order, so no bit changes.
const MATCH_BLOCK: usize = 64;

/// Regret matching: sigma proportional to positive regrets, uniform when all
/// regrets are non-positive.
pub fn regret_match(regrets: &[f32], na: usize, nh: usize, sigma: &mut [f32]) {
    debug_assert_eq!(regrets.len(), na * nh);
    debug_assert_eq!(sigma.len(), na * nh);
    let u = 1.0 / na as f32;
    for start in (0..nh).step_by(MATCH_BLOCK) {
        let w = MATCH_BLOCK.min(nh - start);
        let mut sum = [0f32; MATCH_BLOCK];
        for a in 0..na {
            let row = &regrets[a * nh + start..][..w];
            for (s, &r) in sum.iter_mut().zip(row) {
                *s += r.max(0.0);
            }
        }
        let inv = sum.map(|s| 1.0 / s);
        for a in 0..na {
            let row = &regrets[a * nh + start..][..w];
            let out = &mut sigma[a * nh + start..][..w];
            for i in 0..w {
                let share = row[i].max(0.0) * inv[i];
                out[i] = if sum[i] > 1e-12 { share } else { u };
            }
        }
    }
}

/// Regret matching directly on quantized regrets (the per-node scale cancels
/// in the normalization, so it never needs to be applied).
pub fn regret_match_q(q: &[i16], na: usize, nh: usize, sigma: &mut [f32]) {
    debug_assert_eq!(q.len(), na * nh);
    debug_assert_eq!(sigma.len(), na * nh);
    let u = 1.0 / na as f32;
    for start in (0..nh).step_by(MATCH_BLOCK) {
        let w = MATCH_BLOCK.min(nh - start);
        let mut sum = [0i32; MATCH_BLOCK];
        for a in 0..na {
            let row = &q[a * nh + start..][..w];
            for (s, &v) in sum.iter_mut().zip(row) {
                *s += v.max(0) as i32;
            }
        }
        let inv = sum.map(|s| 1.0 / s as f32);
        for a in 0..na {
            let row = &q[a * nh + start..][..w];
            let out = &mut sigma[a * nh + start..][..w];
            for i in 0..w {
                let share = row[i].max(0) as f32 * inv[i];
                out[i] = if sum[i] > 0 { share } else { u };
            }
        }
    }
}

/// Regret matching where `sigma` already holds the (possibly predicted)
/// regret values; normalized in place.
pub fn regret_match_inplace(sigma: &mut [f32], na: usize, nh: usize) {
    debug_assert_eq!(sigma.len(), na * nh);
    let u = 1.0 / na as f32;
    for start in (0..nh).step_by(MATCH_BLOCK) {
        let w = MATCH_BLOCK.min(nh - start);
        let mut sum = [0f32; MATCH_BLOCK];
        for a in 0..na {
            let row = &sigma[a * nh + start..][..w];
            for (s, &r) in sum.iter_mut().zip(row) {
                *s += r.max(0.0);
            }
        }
        let inv = sum.map(|s| 1.0 / s);
        for a in 0..na {
            let row = &mut sigma[a * nh + start..][..w];
            for i in 0..w {
                let share = row[i].max(0.0) * inv[i];
                row[i] = if sum[i] > 1e-12 { share } else { u };
            }
        }
    }
}

#[cfg(test)]
mod regret_match_tests {
    use super::*;

    /// Regret matching hand by hand, as it was written before.
    fn by_hand(regrets: &[f32], na: usize, nh: usize, least: f32) -> Vec<u32> {
        let mut sigma = vec![0u32; na * nh];
        for i in 0..nh {
            let mut sum = 0f32;
            for a in 0..na {
                sum += regrets[a * nh + i].max(0.0);
            }
            for a in 0..na {
                let v = if sum > least {
                    let inv = 1.0 / sum;
                    regrets[a * nh + i].max(0.0) * inv
                } else {
                    1.0 / na as f32
                };
                sigma[a * nh + i] = v.to_bits();
            }
        }
        sigma
    }

    #[test]
    fn blocks_of_hands_match_as_one_hand_does_to_the_bit() {
        let mut k = 7u32;
        let mut next = move || {
            k = k.wrapping_mul(1664525).wrapping_add(1013904223);
            k >> 8
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for na in 1..=6 {
            for nh in [1, 2, 7, 63, 64, 65, 128, 257, 1326] {
                // a third of the hands have no positive regret
                let q: Vec<i16> = (0..na * nh)
                    .map(|k| match next() {
                        v if (k % nh) % 3 == 0 => -((v % 32768) as i16),
                        v if v % 5 == 0 => 0,
                        v => (v % 65535) as u16 as i16,
                    })
                    .collect();
                // ties, both zeros and sums on either side of the threshold
                let r: Vec<f32> = q
                    .iter()
                    .map(|&v| match next() % 8 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => v as f32 * 1e-17,
                        _ => v as f32 * 0.0137,
                    })
                    .collect();
                let mut got = vec![9.0; na * nh];
                regret_match_q(&q, na, nh, &mut got);
                // the integer sums are exact in f32 only below 2^24, which
                // six actions of at most 32767 stay under
                let as_f32: Vec<f32> = q.iter().map(|&v| v as f32).collect();
                assert_eq!(bits(&got), by_hand(&as_f32, na, nh, 0.0), "{na} x {nh}");
                let want = by_hand(&r, na, nh, 1e-12);
                regret_match(&r, na, nh, &mut got);
                assert_eq!(bits(&got), want, "{na} x {nh}");
                got.copy_from_slice(&r);
                regret_match_inplace(&mut got, na, nh);
                assert_eq!(bits(&got), want, "{na} x {nh}");
            }
        }
    }
}

#[cfg(test)]
mod runout_tests;

#[cfg(test)]
mod discount_tests {
    use super::*;

    #[test]
    fn the_average_leans_on_later_rounds_except_from_the_river() {
        let kept = |algo, cards| Discounts::for_solve(algo, cards, 9).strat;
        let power = |g: i32| 0.9f64.powi(g) as f32;
        assert_eq!(kept(Algorithm::Dcfr, 3), power(4));
        assert_eq!(kept(Algorithm::Dcfr, 4), power(4));
        assert_eq!(kept(Algorithm::Dcfr, 5), power(2));
        for cards in 3..=5 {
            assert_eq!(kept(Algorithm::CfrPlus, cards), power(2));
            assert_eq!(kept(Algorithm::PcfrPlus, cards), power(2));
        }
    }

    /// What three players and the data pool's check count on: t^1.5 / (t^1.5 + 1)
    /// from the first iteration on, everything else as in `Dcfr`.
    #[test]
    fn the_published_pace_keeps_one_alpha() {
        let published = Algorithm::Dcfr.published();
        for (cards, t) in [(3, 1), (3, 9), (4, 25), (3, 400), (5, 9)] {
            let d = Discounts::for_solve(published, cards, t);
            let ta = (t as f64).powf(1.5);
            assert_eq!(d.pos, (ta / (ta + 1.0)) as f32);
            let ours = Discounts::for_solve(Algorithm::Dcfr, cards, t);
            assert_eq!((d.neg, d.strat), (ours.neg, ours.strat));
        }
        assert_eq!(Algorithm::parse(published.name()), Ok(published));
        assert_eq!(Algorithm::CfrPlus.published(), Algorithm::CfrPlus);
    }

    /// After a first pass the average starts young and the regrets do not.
    #[test]
    fn regrets_ahead_of_the_average_fade_at_their_own_pace() {
        let dcfr = Algorithm::Dcfr;
        let plain = Discounts::for_solve(dcfr, 3, 21);
        let ahead = plain.regrets_ahead(dcfr, 21, 30);
        assert_eq!(ahead.pos, Discounts::for_solve(dcfr, 3, 51).pos);
        assert_eq!((ahead.neg, ahead.strat), (plain.neg, plain.strat));
        assert_eq!(plain.regrets_ahead(dcfr, 21, 0).pos, plain.pos);
    }
}
