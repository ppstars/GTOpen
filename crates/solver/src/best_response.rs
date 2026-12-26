//! Best-response and average-strategy traversals: exploitability measurement
//! and EV evaluation under the current average strategy profile.

use std::{collections::HashMap, sync::Mutex};

use crate::{
    cfr::Solver,
    game::{fold_cfv, showdown_cfv, sweep_buckets, Dealt},
    scratch::{Buf, Scratch},
    tree::{KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, SENTINEL},
};

/// Root evaluation diagnostics separating zero-sum constant-sum bounds from
/// general-sum (raked/ICM) best-response deviation gains.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RootEvalDiagnostics {
    pub avg_ev_self: f64,
    pub avg_ev_opp: f64,
    pub br_ev_self: f64,
    pub br_ev_opp: f64,
    /// `br_ev_self - avg_ev_self` (best-response gain in chips).
    pub gain_self: f64,
    /// `br_ev_opp - avg_ev_opp` (best-response gain in chips).
    pub gain_opp: f64,
    /// Average BR gain `(gain_self + gain_opp) / 2.0` (matches `exploitability()`).
    pub exploit_chips: f64,
    /// Exact constant-sum `[lower, upper]` EV interval for `self`, populated ONLY
    /// for zero-sum games (zero rake & no ICM). Always `None` for raked/general-sum games.
    pub zero_sum_bounds: Option<(f64, f64)>,
}

/// A best reply written down: for each of the player's decision nodes the
/// best-response traversal visited, the action every hand takes there. Fixed
/// like this, the reply's value is linear in the opponent's reach again, so
/// it can be evaluated against one piece of the opponent's range at a time
/// (`Solver::traverse_reply`). Nodes the traversal did not decide at (locked
/// nodes, nodes no opponent hand reaches) are not in it.
#[derive(Default)]
pub struct ReplyPolicy {
    nodes: HashMap<u32, Box<[u8]>>,
}

impl ReplyPolicy {
    /// Decision nodes written down.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// A hand of the player on its way down `traverse_reply_against`.
#[derive(Clone, Copy)]
struct Carried {
    /// Row of the output its numbers go to.
    row: u32,
    /// The hand's index here: under a suit twin's branch it goes by the name
    /// the swap gives it.
    hand: u32,
    /// How much of the hand comes this way (chance and mixed play so far).
    x: f32,
    /// Its strength once all five board cards are out, else `OFF_BOARD`.
    stren: u32,
}

/// No strength: the board is not complete, or the hand holds one of its cards.
const OFF_BOARD: u32 = u32::MAX;

/// The ways a pot can end for a hand, in the order `Ends` lists them.
pub const ENDS: usize = 5;
/// It is shown down and the hand wins it.
pub const END_WINS: usize = 0;
/// The opponent folds.
pub const END_TAKES: usize = 1;
/// It is shown down and split.
pub const END_SPLITS: usize = 2;
/// The hand folds.
pub const END_FOLDS: usize = 3;
/// It is shown down and the hand loses it.
pub const END_LOSES: usize = 4;

/// One hand against one hand of the opponent's, by how the pot ends: per
/// ending how often it ends so and what that adds to the hand's value, both
/// times the opponent hand's reach. The second numbers add up to what
/// `traverse_reply_against` gives; the first to the reach times the chance
/// that the two hands meet, whatever the line.
pub type Ends = [[f64; 2]; ENDS];

/// What `against_into` keeps of a pot's end. `r`: the opponent hand's reach
/// there, `x`: how much of the hand comes this way, `pay`: `x` times what
/// the hand is paid.
trait Tally: Copy {
    fn add(&mut self, end: usize, r: f64, x: f64, pay: f64);
}
impl Tally for f64 {
    #[inline(always)]
    fn add(&mut self, _: usize, r: f64, _: f64, pay: f64) {
        *self += r * pay;
    }
}
impl Tally for Ends {
    #[inline(always)]
    fn add(&mut self, end: usize, r: f64, x: f64, pay: f64) {
        let e = &mut self[end];
        e[0] += r * x;
        e[1] += r * pay;
    }
}

/// Give every carried hand its strength on a complete board.
fn rank_on(eval: &crate::game::RiverBoardEval, p: usize, nh: usize, carried: &mut [Carried]) {
    let mut stren = vec![OFF_BOARD; nh];
    for &(s, i) in &eval.sorted[p] {
        stren[i as usize] = s;
    }
    for e in carried {
        e.stren = stren[e.hand as usize];
    }
}

/// The policy while a (parallel) best-response traversal fills it in.
type Recorder = Mutex<HashMap<u32, Box<[u8]>>>;

impl Solver {
    /// Counterfactual values for player `p` when `p` plays a best response
    /// and the opponent plays the average strategy.
    pub fn traverse_br(&self, node_idx: u32, p: usize, reach_o: &[f32], dealt: Dealt) -> Vec<f32> {
        self.traverse_br_view(node_idx, p, reach_o, dealt, false)
    }

    /// `traverse_br` under a lock view: `free` = the free villain's view
    /// under "trust the read" (profile locks do not bind; see `rnr.rs`).
    pub fn traverse_br_view(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
    ) -> Vec<f32> {
        let mut out = vec![0f32; self.spot.hands[p].len()];
        self.br_into(node_idx, p, reach_o, dealt, free, None, &mut out);
        out
    }

    /// The best reply of `p` from each of `roots` on (opponent reach per
    /// root in `reaches`, the opponent playing the average strategy), written
    /// down as a `ReplyPolicy`.
    pub fn best_reply_policy(
        &self,
        roots: &[u32],
        p: usize,
        reaches: &[&[f32]],
        dealt: Dealt,
    ) -> ReplyPolicy {
        let rec = Recorder::default();
        let mut out = vec![0f32; self.spot.hands[p].len()];
        for (&root, reach_o) in roots.iter().zip(reaches) {
            out.fill(0.0);
            self.br_into(root, p, reach_o, dealt, false, Some(&rec), &mut out);
        }
        ReplyPolicy {
            nodes: rec.into_inner().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Counterfactual values for `p` when `p` follows `policy` (and the
    /// average strategy at any of its nodes the policy does not hold) and
    /// the opponent plays the average strategy. Linear in `reach_o`.
    pub fn traverse_reply(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        policy: &ReplyPolicy,
    ) -> Vec<f32> {
        let mut out = vec![0f32; self.spot.hands[p].len()];
        self.avg_into(node_idx, p, reach_o, dealt, false, Some(policy), &mut out);
        out
    }

    /// Counterfactual values for player `p` when `p` plays a best response
    /// restricted to the allowed child action bitmask at each of `p`'s decision
    /// nodes, while the opponent plays the current average strategy.
    ///
    /// `allowed_masks` is indexed by `node_idx`. For nodes where `node.player == p`,
    /// bit `a` permits child action index `a`.
    pub fn traverse_br_masked(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        allowed_masks: &[u64],
    ) -> Vec<f32> {
        let mut out = vec![0f32; self.spot.hands[p].len()];
        self.br_masked_into(node_idx, p, reach_o, dealt, allowed_masks, &mut out);
        out
    }

    /// Restricted best-response traversal for player `p` over `allowed_masks`.
    /// Read-only: never modifies regrets, strategy arenas, or iteration state.
    #[allow(clippy::too_many_arguments)]
    fn br_masked_into(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        allowed_masks: &[u64],
        out: &mut [f32],
    ) {
        if reach_o.iter().all(|&r| r <= 0.0) {
            return;
        }
        let node = &self.spot.tree.nodes[node_idx as usize];
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        match node.kind {
            KIND_TERM_FOLD => {
                let amount = spot.fold_payoff(node_idx, node, p);
                fold_cfv(
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    amount,
                    out,
                );
            }
            KIND_TERM_SHOWDOWN => {
                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(node_idx, node, p);
                showdown_cfv(
                    spot.river.get(&dealt),
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    t_win,
                    t_lose,
                    t_tie,
                    out,
                );
            }
            KIND_CHANCE => {
                let reach_p_dummy = Buf::filled(nh, 1.0);
                self.chance_node(
                    node,
                    p,
                    &reach_p_dummy,
                    reach_o,
                    dealt,
                    out,
                    |s, c, _rp, ro, d, o| s.br_masked_into(c, p, ro, d, allowed_masks, o),
                );
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                if node.player as usize == p {
                    debug_assert!(na <= 64, "action mask supports up to 64 actions");
                    let mask = allowed_masks.get(node_idx as usize).copied().unwrap_or(0);
                    let mut vals = Buf::for_overwrite(nh);
                    let mut first = true;
                    for a in 0..na {
                        if ((mask >> a) & 1) == 0 {
                            continue;
                        }
                        let child = spot.tree.children[node.children_start as usize + a];
                        vals.fill(0.0);
                        self.br_masked_into(child, p, reach_o, dealt, allowed_masks, &mut vals);
                        if first {
                            out.copy_from_slice(&vals);
                            first = false;
                        } else {
                            for i in 0..nh {
                                if vals[i] > out[i] {
                                    out[i] = vals[i];
                                }
                            }
                        }
                    }
                    debug_assert!(!first, "node {node_idx} has empty allowed action mask");
                } else {
                    let o_pl = 1 - p;
                    let nh_o = spot.hands[o_pl].len();
                    let mut sigma = Buf::for_overwrite(na * nh_o);
                    self.average_strategy_view(node_idx, node, &mut sigma, false);
                    let mut reach_buf = Buf::for_overwrite(nh_o);
                    let mut vals = Buf::for_overwrite(nh);
                    for a in 0..na {
                        let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                        for j in 0..nh_o {
                            reach_buf[j] = reach_o[j] * sig[j];
                        }
                        let child = spot.tree.children[node.children_start as usize + a];
                        vals.fill(0.0);
                        self.br_masked_into(child, p, &reach_buf, dealt, allowed_masks, &mut vals);
                        for i in 0..nh {
                            out[i] += vals[i];
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// Root EV of player `p`'s restricted best response against the opponent's
    /// frozen average strategy, normalized over valid card-non-overlapping hand pairs.
    ///
    /// Note: counterfactual values already include opponent reach, so we only
    /// weight by `spot.weights[p]` and divide by `pair_weight_sum()`.
    pub fn rbr_ev(&self, p: usize, allowed_masks: &[u64]) -> f64 {
        let spot = &*self.spot;
        let denom = self.pair_weight_sum();
        if denom <= 0.0 {
            return f64::NAN;
        }
        let cfv = self.traverse_br_masked(0, p, &spot.weights[1 - p], Dealt::default(), allowed_masks);
        spot.weights[p]
            .iter()
            .zip(cfv.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>()
            / denom
    }

    /// Root EV of player `p` when both players play the current average strategy,
    /// normalized identically to `exploitability()` and `rbr_ev()`.
    pub fn avg_root_ev(&self, p: usize) -> f64 {
        let spot = &*self.spot;
        let denom = self.pair_weight_sum();
        if denom <= 0.0 {
            return f64::NAN;
        }
        let cfv = self.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
        spot.weights[p]
            .iter()
            .zip(cfv.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>()
            / denom
    }

    /// Compute root EV, both players' BR EVs, deviation gains, and (only when
    /// zero-sum) the constant-sum EV interval `[ -br_opp, br_self ]`.
    ///
    /// Never uses constant-sum bounds or opponent-negation when `general_sum()` is true.
    pub fn root_eval_diagnostics(&self, p: usize) -> RootEvalDiagnostics {
        let spot = &*self.spot;
        let denom = self.pair_weight_sum();
        if denom <= 0.0 {
            return RootEvalDiagnostics {
                avg_ev_self: f64::NAN,
                avg_ev_opp: f64::NAN,
                br_ev_self: f64::NAN,
                br_ev_opp: f64::NAN,
                gain_self: f64::NAN,
                gain_opp: f64::NAN,
                exploit_chips: f64::NAN,
                zero_sum_bounds: None,
            };
        }
        let opp = 1 - p;
        let eval_pair = |pl: usize| -> (f64, f64) {
            if spot.tree.config.general_sum() && self.locks.is_empty() && self.fits.is_empty() {
                let nh = spot.hands[pl].len();
                let mut br = vec![0.0f32; nh];
                let mut avg = vec![0.0f32; nh];
                let mut scratch = Scratch::new();
                self.br_and_avg_into_s(
                    0,
                    pl,
                    &spot.weights[1 - pl],
                    Dealt::default(),
                    &mut br,
                    &mut avg,
                    &mut scratch,
                );
                let br_ev = spot.weights[pl]
                    .iter()
                    .zip(br.iter())
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>()
                    / denom;
                let avg_ev = spot.weights[pl]
                    .iter()
                    .zip(avg.iter())
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>()
                    / denom;
                (br_ev, avg_ev)
            } else {
                let br_cfv = self.traverse_br(0, pl, &spot.weights[1 - pl], Dealt::default());
                let br_ev = spot.weights[pl]
                    .iter()
                    .zip(br_cfv.iter())
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>()
                    / denom;
                let avg_cfv = self.traverse_avg(0, pl, &spot.weights[1 - pl], Dealt::default());
                let avg_ev = spot.weights[pl]
                    .iter()
                    .zip(avg_cfv.iter())
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>()
                    / denom;
                (br_ev, avg_ev)
            }
        };
        let ((br_self, avg_self), (br_opp, avg_opp)) =
            rayon::join(|| eval_pair(p), || eval_pair(opp));
        let gain_self = br_self - avg_self;
        let gain_opp = br_opp - avg_opp;
        if spot.tree.config.general_sum() {
            RootEvalDiagnostics {
                avg_ev_self: avg_self,
                avg_ev_opp: avg_opp,
                br_ev_self: br_self,
                br_ev_opp: br_opp,
                gain_self,
                gain_opp,
                exploit_chips: (gain_self + gain_opp) / 2.0,
                zero_sum_bounds: None,
            }
        } else {
            RootEvalDiagnostics {
                avg_ev_self: avg_self,
                avg_ev_opp: avg_opp,
                br_ev_self: br_self,
                br_ev_opp: br_opp,
                gain_self,
                gain_opp,
                exploit_chips: (br_self + br_opp) / 2.0,
                zero_sum_bounds: Some((-br_opp, br_self)),
            }
        }
    }

    /// `traverse_reply` turned round: what each of the hands `hands` of `p`
    /// earns against EACH hand of the opponent, already times that hand's
    /// reach. One row of `nh_o` numbers per listed hand, kept in f64: a row
    /// adds up thousands of wins and losses that mostly cancel. For an opponent
    /// reach `r` that the suit swaps fixing `dealt` leave as it is, and any
    /// set `J` of opponent hands those swaps map onto itself (`r_J`: `r`
    /// with every other hand at zero),
    ///
    /// `Σ_{j in J} row_n[j]  =  traverse_reply(.., r_J, ..)[hands[n]]`
    ///
    /// so one walk gives what `traverse_reply` needs one walk per piece of
    /// the opponent's range for. It is far less work, too. A hand of `p`
    /// takes ONE action at each decision the policy holds, so a hand is
    /// only carried down that action, where a walk for the whole of `p`'s
    /// range against one opponent hand visits every node for every hand.
    /// And the opponent's side (its strategy at a node, its reach below it)
    /// is worked out once per node for all the listed hands together. The
    /// opponent's reach is carried down whole, and where none of it gets to
    /// nothing is walked, as in `traverse_reply`.
    pub fn traverse_reply_against(
        &self,
        node_idx: u32,
        p: usize,
        hands: &[u32],
        reach_o: &[f32],
        dealt: Dealt,
        policy: &ReplyPolicy,
    ) -> Vec<f64> {
        self.tally_against(node_idx, p, hands, reach_o, dealt, policy, 0f64)
    }

    /// `traverse_reply_against` with every number split by how the pot ends
    /// (`Ends`): whether the hand wins at showdown, sees the opponent fold,
    /// splits, folds itself or loses at showdown, how often and for how much.
    /// The same walk; it costs more only where pots end.
    pub fn traverse_ends_against(
        &self,
        node_idx: u32,
        p: usize,
        hands: &[u32],
        reach_o: &[f32],
        dealt: Dealt,
        policy: &ReplyPolicy,
    ) -> Vec<Ends> {
        let none = [[0f64; 2]; ENDS];
        self.tally_against(node_idx, p, hands, reach_o, dealt, policy, none)
    }

    #[allow(clippy::too_many_arguments)]
    fn tally_against<T: Tally>(
        &self,
        node_idx: u32,
        p: usize,
        hands: &[u32],
        reach_o: &[f32],
        dealt: Dealt,
        policy: &ReplyPolicy,
        none: T,
    ) -> Vec<T> {
        let spot = &*self.spot;
        let mut out = vec![none; hands.len() * spot.hands[1 - p].len()];
        let mut carried: Vec<Carried> = hands
            .iter()
            .enumerate()
            .map(|(row, &hand)| Carried {
                row: row as u32,
                hand,
                x: 1.0,
                stren: OFF_BOARD,
            })
            .collect();
        if spot.board.len() + dealt.len as usize == 5 {
            rank_on(spot.river.get(&dealt), p, spot.hands[p].len(), &mut carried);
        }
        self.against_into(
            node_idx, p, &carried, reach_o, dealt, false, policy, &mut out,
        );
        out
    }

    /// The walk of `traverse_reply_against`. ADDS to `out` (a row per listed
    /// hand); every kind of node only ever adds, so one buffer serves the
    /// whole walk.
    #[allow(clippy::too_many_arguments)]
    fn against_into<T: Tally>(
        &self,
        node_idx: u32,
        p: usize,
        w: &[Carried],
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
        policy: &ReplyPolicy,
        out: &mut [T],
    ) {
        if w.is_empty() || reach_o.iter().all(|&r| r <= 0.0) {
            return;
        }
        let node = &self.spot.tree.nodes[node_idx as usize];
        let spot = &*self.spot;
        let o = 1 - p;
        let (hands_p, hands_o) = (&spot.hands[p], &spot.hands[o]);
        let nh_o = hands_o.len();
        match node.kind {
            KIND_TERM_FOLD => {
                // fold_cfv seen from the other side: against every opponent
                // hand it shares no card with, the hand gets `amount`
                let amount = spot.fold_payoff(node_idx, node, p);
                let end = if node.player as usize == p {
                    END_FOLDS
                } else {
                    END_TAKES
                };
                for e in w {
                    let mask = hands_p[e.hand as usize].mask;
                    let (x, pay) = (e.x as f64, e.x as f64 * amount as f64);
                    let row = &mut out[e.row as usize * nh_o..(e.row as usize + 1) * nh_o];
                    for ((v, &r), h) in row.iter_mut().zip(reach_o).zip(hands_o) {
                        if h.mask & mask == 0 {
                            v.add(end, r as f64, x, pay);
                        }
                    }
                }
            }
            KIND_TERM_SHOWDOWN => {
                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(node_idx, node, p);
                // the opponent's hands from weakest to strongest: the ones
                // below the hand pay it, the ones above are paid
                let theirs = &spot.river.get(&dealt).sorted[o];
                for e in w {
                    // a hand that holds a board card earns nothing here
                    if e.stren == OFF_BOARD {
                        continue;
                    }
                    let mask = hands_p[e.hand as usize].mask;
                    let row = &mut out[e.row as usize * nh_o..(e.row as usize + 1) * nh_o];
                    let lo = theirs.partition_point(|t| t.0 < e.stren);
                    let hi = lo + theirs[lo..].partition_point(|t| t.0 == e.stren);
                    let x = e.x as f64;
                    for (part, end, pay) in [
                        (&theirs[..lo], END_WINS, x * t_win as f64),
                        (&theirs[lo..hi], END_SPLITS, x * t_tie as f64),
                        (&theirs[hi..], END_LOSES, x * t_lose as f64),
                    ] {
                        for &(_, j) in part {
                            let j = j as usize;
                            if hands_o[j].mask & mask == 0 {
                                row[j].add(end, reach_o[j] as f64, x, pay);
                            }
                        }
                    }
                }
            }
            KIND_CHANCE => {
                // The cards and their suit twins, exactly as `chance_node`
                // groups them: a twin card's branch is its representative's
                // with the hands renamed, so a hand goes down the
                // representative's branch under its new name.
                let inv = 1.0 / (46 - node.street as i32) as f32;
                let first = node.children_start as usize;
                let valid = if self.use_isomorphism && spot.suit_perms.len() > 1 {
                    spot.perms_fixing(&dealt)
                } else {
                    Vec::new()
                };
                let last_card = spot.board.len() + dealt.len as usize == 4;
                let mut below: [Vec<Carried>; 52] = std::array::from_fn(|_| Vec::new());
                for c in 0..52u8 {
                    if spot.tree.children[first + c as usize] == SENTINEL || dealt.contains(c) {
                        continue;
                    }
                    let (mut rep, mut k_rep) = (c, 0usize);
                    for &k in &valid {
                        let pc = crate::cards::permute_card(c, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    let cm = 1u64 << c;
                    let list = &mut below[rep as usize];
                    for e in w {
                        if hands_p[e.hand as usize].mask & cm != 0 {
                            continue;
                        }
                        let hand = if rep == c {
                            e.hand
                        } else {
                            spot.hand_perm[p][k_rep][e.hand as usize] as u32
                        };
                        list.push(Carried {
                            row: e.row,
                            hand,
                            x: e.x * inv,
                            stren: OFF_BOARD,
                        });
                    }
                }
                let mut ro = Buf::for_overwrite(nh_o);
                for (c, list) in below.iter_mut().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    if !valid.is_empty() {
                        // twins that came to the same name go down as one
                        list.sort_unstable_by_key(|e| (e.row, e.hand));
                        list.dedup_by(|b, a| {
                            let same = a.row == b.row && a.hand == b.hand;
                            if same {
                                a.x += b.x;
                            }
                            same
                        });
                    }
                    let cm = 1u64 << c;
                    for (j, h) in hands_o.iter().enumerate() {
                        ro[j] = if h.mask & cm != 0 { 0.0 } else { reach_o[j] };
                    }
                    let next = dealt.push(c as u8);
                    if last_card {
                        rank_on(spot.river.get(&next), p, hands_p.len(), list);
                    }
                    let child = spot.tree.children[first + c];
                    self.against_into(child, p, list, &ro, next, free, policy, out);
                }
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                let first = node.children_start as usize;
                if node.player as usize == p {
                    let mut wa: Vec<Carried> = Vec::with_capacity(w.len());
                    if let Some(picked) = policy.nodes.get(&node_idx) {
                        // each hand goes down its one written-down action
                        for a in 0..na {
                            wa.clear();
                            wa.extend(w.iter().filter(|e| picked[e.hand as usize] as usize == a));
                            let child = spot.tree.children[first + a];
                            self.against_into(child, p, &wa, reach_o, dealt, free, policy, out);
                        }
                        return;
                    }
                    let nh = hands_p.len();
                    let mut sigma = Buf::for_overwrite(na * nh);
                    self.average_strategy_view(node_idx, node, &mut sigma, free);
                    for a in 0..na {
                        wa.clear();
                        for e in w {
                            let x = e.x * sigma[a * nh + e.hand as usize];
                            if x != 0.0 {
                                wa.push(Carried { x, ..*e });
                            }
                        }
                        let child = spot.tree.children[first + a];
                        self.against_into(child, p, &wa, reach_o, dealt, free, policy, out);
                    }
                } else {
                    let mut sigma = Buf::for_overwrite(na * nh_o);
                    self.average_strategy_view(node_idx, node, &mut sigma, free);
                    let mut reach_buf = Buf::for_overwrite(nh_o);
                    for a in 0..na {
                        let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                        for j in 0..nh_o {
                            reach_buf[j] = reach_o[j] * sig[j];
                        }
                        let child = spot.tree.children[first + a];
                        self.against_into(child, p, w, &reach_buf, dealt, free, policy, out);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    /// Best-response traversal writing into `out` (must be zeroed on entry).
    /// With `rec`, the action each hand picks at each of `p`'s free decision
    /// nodes is written down.
    #[allow(clippy::too_many_arguments)]
    fn br_into(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
        rec: Option<&Recorder>,
        out: &mut [f32],
    ) {
        let mut scratch = Scratch::new();
        self.br_into_s(node_idx, p, reach_o, dealt, free, rec, out, &mut scratch);
    }

    #[allow(clippy::too_many_arguments)]
    fn br_into_s(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
        rec: Option<&Recorder>,
        out: &mut [f32],
        scratch: &mut Scratch,
    ) {
        // Exact for this read-only traversal: zero opponent reach gives zero CFVs.
        if reach_o.iter().all(|&r| r <= 0.0) {
            return;
        }
        let node = &self.spot.tree.nodes[node_idx as usize];
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        match node.kind {
            KIND_TERM_FOLD => {
                let amount = spot.fold_payoff(node_idx, node, p);
                fold_cfv(
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    amount,
                    out,
                );
            }
            KIND_TERM_SHOWDOWN => {
                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(node_idx, node, p);
                showdown_cfv(
                    spot.river.get(&dealt),
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    t_win,
                    t_lose,
                    t_tie,
                    out,
                );
            }
            KIND_CHANCE => {
                let reach_p_dummy = Buf::filled(nh, 1.0);
                self.chance_node(
                    node,
                    p,
                    &reach_p_dummy,
                    reach_o,
                    dealt,
                    out,
                    |s, c, _rp, ro, d, o| s.br_into(c, p, ro, d, free, rec, o),
                );
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                if node.player as usize == p {
                    let mut vals = scratch.take_overwrite(nh);
                    // A running fit is the lock it will become: its average
                    // strategy, fixed for the best responder.
                    let fitted = if !self.fits.is_empty() && self.fits.contains_key(&node_idx) {
                        let mut s = vec![0f32; na * nh];
                        self.solved_strategy_into(node_idx, node, &mut s);
                        Some(s)
                    } else {
                        None
                    };
                    if let Some(lock) = self.lock_view(node_idx, free).or(fitted.as_ref()) {
                        // Locked nodes are constraints: the best responder
                        // cannot deviate there.
                        for a in 0..na {
                            let child = spot.tree.children[node.children_start as usize + a];
                            vals.fill(0.0);
                            self.br_into_s(child, p, reach_o, dealt, free, rec, &mut vals, scratch);
                            let sig = &lock[a * nh..(a + 1) * nh];
                            for i in 0..nh {
                                out[i] += sig[i] * vals[i];
                            }
                        }
                    } else {
                        let mut picked = rec.map(|_| vec![0u8; nh].into_boxed_slice());
                        for a in 0..na {
                            let child = spot.tree.children[node.children_start as usize + a];
                            vals.fill(0.0);
                            self.br_into_s(child, p, reach_o, dealt, free, rec, &mut vals, scratch);
                            if a == 0 {
                                out.copy_from_slice(&vals);
                            } else {
                                for i in 0..nh {
                                    if vals[i] > out[i] {
                                        out[i] = vals[i];
                                        if let Some(pk) = picked.as_mut() {
                                            pk[i] = a as u8;
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(rec), Some(pk)) = (rec, picked) {
                            rec.lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(node_idx, pk);
                        }
                    }
                    scratch.put(vals);
                } else {
                    let o_pl = 1 - p;
                    let nh_o = spot.hands[o_pl].len();
                    let mut sigma = scratch.take_overwrite(na * nh_o);
                    self.average_strategy_view(node_idx, node, &mut sigma, free);
                    let mut reach_buf = scratch.take_overwrite(nh_o);
                    let mut vals = scratch.take_overwrite(nh);
                    for a in 0..na {
                        let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                        for j in 0..nh_o {
                            reach_buf[j] = reach_o[j] * sig[j];
                        }
                        let child = spot.tree.children[node.children_start as usize + a];
                        vals.fill(0.0);
                        self.br_into_s(child, p, &reach_buf, dealt, free, rec, &mut vals, scratch);
                        for i in 0..nh {
                            out[i] += vals[i];
                        }
                    }
                    scratch.put(vals);
                    scratch.put(reach_buf);
                    scratch.put(sigma);
                }
            }
            _ => unreachable!(),
        }
    }

    /// Counterfactual values for player `p` when BOTH players play the
    /// average strategy.
    pub fn traverse_avg(&self, node_idx: u32, p: usize, reach_o: &[f32], dealt: Dealt) -> Vec<f32> {
        self.traverse_avg_view(node_idx, p, reach_o, dealt, false)
    }

    /// `traverse_avg` under a lock view (see `traverse_br_view`).
    pub fn traverse_avg_view(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
    ) -> Vec<f32> {
        let mut out = vec![0f32; self.spot.hands[p].len()];
        self.avg_into(node_idx, p, reach_o, dealt, free, None, &mut out);
        out
    }

    /// Average-strategy traversal writing into `out` (must be zeroed on entry).
    /// With `policy`, `p` plays it at the nodes it holds.
    #[allow(clippy::too_many_arguments)]
    fn avg_into(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
        policy: Option<&ReplyPolicy>,
        out: &mut [f32],
    ) {
        let mut scratch = Scratch::new();
        self.avg_into_s(node_idx, p, reach_o, dealt, free, policy, out, &mut scratch);
    }

    #[allow(clippy::too_many_arguments)]
    fn avg_into_s(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        free: bool,
        policy: Option<&ReplyPolicy>,
        out: &mut [f32],
        scratch: &mut Scratch,
    ) {
        // Exact for this read-only traversal: zero opponent reach gives zero CFVs.
        if reach_o.iter().all(|&r| r <= 0.0) {
            return;
        }
        let node = &self.spot.tree.nodes[node_idx as usize];
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        match node.kind {
            KIND_TERM_FOLD => {
                let amount = spot.fold_payoff(node_idx, node, p);
                fold_cfv(
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    amount,
                    out,
                );
            }
            KIND_TERM_SHOWDOWN => {
                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(node_idx, node, p);
                showdown_cfv(
                    spot.river.get(&dealt),
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    t_win,
                    t_lose,
                    t_tie,
                    out,
                );
            }
            KIND_CHANCE => {
                let reach_p_dummy = Buf::filled(nh, 1.0);
                self.chance_node(
                    node,
                    p,
                    &reach_p_dummy,
                    reach_o,
                    dealt,
                    out,
                    |s, c, _rp, ro, d, o| s.avg_into(c, p, ro, d, free, policy, o),
                );
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                if node.player as usize == p {
                    let mut vals = scratch.take_overwrite(nh);
                    if let Some(picked) = policy.and_then(|pol| pol.nodes.get(&node_idx)) {
                        // every hand takes its one written-down action; an
                        // action no hand takes is not walked
                        for a in 0..na {
                            if !picked.iter().any(|&x| x as usize == a) {
                                continue;
                            }
                            let child = spot.tree.children[node.children_start as usize + a];
                            vals.fill(0.0);
                            self.avg_into_s(child, p, reach_o, dealt, free, policy, &mut vals, scratch);
                            for i in 0..nh {
                                if picked[i] as usize == a {
                                    out[i] = vals[i];
                                }
                            }
                        }
                        scratch.put(vals);
                        return;
                    }
                    let mut sigma = scratch.take_overwrite(na * nh);
                    self.average_strategy_view(node_idx, node, &mut sigma, free);
                    for a in 0..na {
                        let child = spot.tree.children[node.children_start as usize + a];
                        vals.fill(0.0);
                        self.avg_into_s(child, p, reach_o, dealt, free, policy, &mut vals, scratch);
                        let sig = &sigma[a * nh..(a + 1) * nh];
                        for i in 0..nh {
                            out[i] += sig[i] * vals[i];
                        }
                    }
                    scratch.put(sigma);
                    scratch.put(vals);
                } else {
                    let o_pl = 1 - p;
                    let nh_o = spot.hands[o_pl].len();
                    let mut sigma = scratch.take_overwrite(na * nh_o);
                    self.average_strategy_view(node_idx, node, &mut sigma, free);
                    let mut reach_buf = scratch.take_overwrite(nh_o);
                    let mut vals = scratch.take_overwrite(nh);
                    for a in 0..na {
                        let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                        for j in 0..nh_o {
                            reach_buf[j] = reach_o[j] * sig[j];
                        }
                        let child = spot.tree.children[node.children_start as usize + a];
                        vals.fill(0.0);
                        self.avg_into_s(child, p, &reach_buf, dealt, free, policy, &mut vals, scratch);
                        for i in 0..nh {
                            out[i] += vals[i];
                        }
                    }
                    scratch.put(vals);
                    scratch.put(reach_buf);
                    scratch.put(sigma);
                }
            }
            _ => unreachable!(),
        }
    }

    /// Sum over compatible (i, j) pairs of w_p[i] * w_o[j]: the normalization
    /// constant for converting reach-weighted values to per-hand averages.
    pub fn pair_weight_sum(&self) -> f64 {
        let spot = &*self.spot;
        let hands0 = &spot.hands[0];
        let hands1 = &spot.hands[1];
        let mut t = 0f64;
        let mut s = [0f64; 52];
        for h in hands1.iter() {
            let r = h.weight as f64;
            t += r;
            s[h.c1 as usize] += r;
            s[h.c2 as usize] += r;
        }
        let mut total = 0f64;
        for (i, h) in hands0.iter().enumerate() {
            let same = spot.same_combo[0][i];
            let same_r = if same != SENTINEL {
                hands1[same as usize].weight as f64
            } else {
                0.0
            };
            let valid = t - s[h.c1 as usize] - s[h.c2 as usize] + same_r;
            total += h.weight as f64 * valid;
        }
        total
    }

    /// Fused best-response + average-strategy traversal for player `p`.
    /// Against a fixed average-strategy opponent, terminals, chance nodes,
    /// opponent strategy loads, and opponent reach scaling are identical —
    /// halving the work of raked general-sum `exploitability()`.
    #[allow(clippy::too_many_arguments)]
    fn br_and_avg_into_s(
        &self,
        node_idx: u32,
        p: usize,
        reach_o: &[f32],
        dealt: Dealt,
        out_br: &mut [f32],
        out_avg: &mut [f32],
        scratch: &mut Scratch,
    ) {
        if reach_o.iter().all(|&r| r <= 0.0) {
            return;
        }
        let node = &self.spot.tree.nodes[node_idx as usize];
        let spot = &*self.spot;
        let nh = spot.hands[p].len();
        match node.kind {
            KIND_TERM_FOLD => {
                let amount = spot.fold_payoff(node_idx, node, p);
                fold_cfv(
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    amount,
                    out_br,
                );
                out_avg.copy_from_slice(out_br);
            }
            KIND_TERM_SHOWDOWN => {
                let (t_win, t_lose, t_tie) = spot.showdown_payoffs(node_idx, node, p);
                showdown_cfv(
                    spot.river.get(&dealt),
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    reach_o,
                    &spot.same_combo[p],
                    t_win,
                    t_lose,
                    t_tie,
                    out_br,
                );
                out_avg.copy_from_slice(out_br);
            }
            KIND_CHANCE => {
                let nh_o = spot.hands[1 - p].len();
                let divisor = (46 - node.street as i32) as f32;
                let children_base = node.children_start as usize;
                let mut cards_arr = [0u8; 52];
                let mut ncards = 0usize;
                for c in 0..52u8 {
                    if spot.tree.children[children_base + c as usize] != SENTINEL
                        && !dealt.contains(c)
                    {
                        cards_arr[ncards] = c;
                        ncards += 1;
                    }
                }
                let cards = &cards_arr[..ncards];

                let mut rep_of = [255u8; 52];
                let mut perm_of = [0usize; 52];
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

                let hands_p = &spot.hands[p];
                let hands_o = &spot.hands[1 - p];
                let parallel = dealt.len == 0 && cards.len() > 1;
                if !parallel {
                    let mut ro = scratch.take_overwrite(nh_o);
                    let mut c_br = scratch.take_overwrite(nh);
                    let mut c_avg = scratch.take_overwrite(nh);
                    for &rep in cards {
                        if rep_of[rep as usize] != rep {
                            continue;
                        }
                        let child = spot.tree.children[children_base + rep as usize];
                        let rm = 1u64 << rep;
                        for ((d, h), &s) in ro.iter_mut().zip(hands_o).zip(reach_o) {
                            *d = if h.mask & rm != 0 { 0.0 } else { s };
                        }
                        c_br.fill(0.0);
                        c_avg.fill(0.0);
                        self.br_and_avg_into_s(
                            child,
                            p,
                            &ro,
                            dealt.push(rep),
                            &mut c_br,
                            &mut c_avg,
                            scratch,
                        );
                        for &c in cards {
                            if rep_of[c as usize] != rep {
                                continue;
                            }
                            let cm = 1u64 << c;
                            if c == rep {
                                for (((ob, oa), h), (&vb, &va)) in out_br
                                    .iter_mut()
                                    .zip(out_avg.iter_mut())
                                    .zip(hands_p)
                                    .zip(c_br.iter().zip(c_avg.iter()))
                                {
                                    if h.mask & cm == 0 {
                                        *ob += vb;
                                        *oa += va;
                                    }
                                }
                            } else {
                                let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                                for (((ob, oa), h), &idx) in out_br
                                    .iter_mut()
                                    .zip(out_avg.iter_mut())
                                    .zip(hands_p)
                                    .zip(tbl)
                                {
                                    if h.mask & cm == 0 {
                                        *ob += c_br[idx as usize];
                                        *oa += c_avg[idx as usize];
                                    }
                                }
                            }
                        }
                    }
                    scratch.put(c_avg);
                    scratch.put(c_br);
                    scratch.put(ro);
                } else {
                    use rayon::prelude::*;
                    let mut reps_arr = [0u8; 52];
                    let mut nreps = 0usize;
                    for &c in cards {
                        if rep_of[c as usize] == c {
                            reps_arr[nreps] = c;
                            nreps += 1;
                        }
                    }
                    let results: Vec<(u8, Vec<f32>, Vec<f32>)> = reps_arr[..nreps]
                        .par_iter()
                        .map(|&c| {
                            let mut ls = Scratch::new();
                            let child = spot.tree.children[children_base + c as usize];
                            let cm = 1u64 << c;
                            let mut ro = ls.take_overwrite(nh_o);
                            for ((d, h), &s) in ro.iter_mut().zip(hands_o).zip(reach_o) {
                                *d = if h.mask & cm != 0 { 0.0 } else { s };
                            }
                            let mut c_br = vec![0.0f32; nh];
                            let mut c_avg = vec![0.0f32; nh];
                            self.br_and_avg_into_s(
                                child,
                                p,
                                &ro,
                                dealt.push(c),
                                &mut c_br,
                                &mut c_avg,
                                &mut ls,
                            );
                            (c, c_br, c_avg)
                        })
                        .collect();
                    let mut by_card: [Option<(&[f32], &[f32])>; 52] = [None; 52];
                    for (c, vb, va) in &results {
                        by_card[*c as usize] = Some((vb.as_slice(), va.as_slice()));
                    }
                    for &c in cards {
                        let rep = rep_of[c as usize];
                        let (c_br, c_avg) = by_card[rep as usize].expect("orbit rep traversed");
                        let cm = 1u64 << c;
                        if c == rep {
                            for (((ob, oa), h), (&vb, &va)) in out_br
                                .iter_mut()
                                .zip(out_avg.iter_mut())
                                .zip(hands_p)
                                .zip(c_br.iter().zip(c_avg.iter()))
                            {
                                if h.mask & cm == 0 {
                                    *ob += vb;
                                    *oa += va;
                                }
                            }
                        } else {
                            let tbl = &spot.hand_perm[p][perm_of[c as usize]];
                            for (((ob, oa), h), &idx) in out_br
                                .iter_mut()
                                .zip(out_avg.iter_mut())
                                .zip(hands_p)
                                .zip(tbl)
                            {
                                if h.mask & cm == 0 {
                                    *ob += c_br[idx as usize];
                                    *oa += c_avg[idx as usize];
                                }
                            }
                        }
                    }
                }
                let inv = 1.0 / divisor;
                for x in out_br.iter_mut() {
                    *x *= inv;
                }
                for x in out_avg.iter_mut() {
                    *x *= inv;
                }
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                if na == 1 {
                    self.br_and_avg_into_s(
                        spot.tree.children[node.children_start as usize],
                        p,
                        reach_o,
                        dealt,
                        out_br,
                        out_avg,
                        scratch,
                    );
                    return;
                }
                if node.player as usize == p {
                    let mut sigma = scratch.take_overwrite(na * nh);
                    self.average_strategy_view(node_idx, node, &mut sigma, false);
                    let mut v_br = scratch.take_overwrite(nh);
                    let mut v_avg = scratch.take_overwrite(nh);
                    for a in 0..na {
                        let child = spot.tree.children[node.children_start as usize + a];
                        v_br.fill(0.0);
                        v_avg.fill(0.0);
                        self.br_and_avg_into_s(
                            child,
                            p,
                            reach_o,
                            dealt,
                            &mut v_br,
                            &mut v_avg,
                            scratch,
                        );
                        let sig = &sigma[a * nh..(a + 1) * nh];
                        if a == 0 {
                            out_br.copy_from_slice(&v_br);
                        } else {
                            for (ob, &vb) in out_br.iter_mut().zip(v_br.iter()) {
                                if vb > *ob {
                                    *ob = vb;
                                }
                            }
                        }
                        for ((oa, &s), &va) in out_avg.iter_mut().zip(sig).zip(v_avg.iter()) {
                            *oa += s * va;
                        }
                    }
                    scratch.put(v_avg);
                    scratch.put(v_br);
                    scratch.put(sigma);
                } else {
                    let o_pl = 1 - p;
                    let nh_o = spot.hands[o_pl].len();
                    let mut sigma = scratch.take_overwrite(na * nh_o);
                    self.average_strategy_view(node_idx, node, &mut sigma, false);
                    let mut reach_buf = scratch.take_overwrite(nh_o);
                    let mut v_br = scratch.take_overwrite(nh);
                    let mut v_avg = scratch.take_overwrite(nh);
                    for a in 0..na {
                        let sig = &sigma[a * nh_o..(a + 1) * nh_o];
                        for ((d, &r), &s) in reach_buf.iter_mut().zip(reach_o).zip(sig) {
                            *d = r * s;
                        }
                        let child = spot.tree.children[node.children_start as usize + a];
                        v_br.fill(0.0);
                        v_avg.fill(0.0);
                        self.br_and_avg_into_s(
                            child,
                            p,
                            &reach_buf,
                            dealt,
                            &mut v_br,
                            &mut v_avg,
                            scratch,
                        );
                        for (ob, &vb) in out_br.iter_mut().zip(v_br.iter()) {
                            *ob += vb;
                        }
                        for (oa, &va) in out_avg.iter_mut().zip(v_avg.iter()) {
                            *oa += va;
                        }
                    }
                    scratch.put(v_avg);
                    scratch.put(v_br);
                    scratch.put(reach_buf);
                    scratch.put(sigma);
                }
            }
            _ => unreachable!(),
        }
    }

    /// Exploitability of the current average strategy profile, in chips
    /// (average of both players' best-response gains).
    pub fn exploitability(&self) -> f64 {
        if let Some(r) = self.rnr_active() {
            // "trust the read": convergence of the trust game (rnr.rs)
            return self.rnr_exploitability(&r);
        }
        let spot = &*self.spot;
        let denom = self.pair_weight_sum();
        if denom <= 0.0 {
            return f64::NAN;
        }
        if spot.tree.config.general_sum() && self.locks.is_empty() && self.fits.is_empty() {
            // Fused BR + avg traversal: 2 walks instead of 4 (exact same result).
            let eval_pair = |p: usize| -> (f64, f64) {
                let nh = spot.hands[p].len();
                let mut br = vec![0.0f32; nh];
                let mut avg = vec![0.0f32; nh];
                let mut scratch = Scratch::new();
                self.br_and_avg_into_s(
                    0,
                    p,
                    &spot.weights[1 - p],
                    Dealt::default(),
                    &mut br,
                    &mut avg,
                    &mut scratch,
                );
                let br_ev = spot.weights[p]
                    .iter()
                    .zip(br.iter())
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>()
                    / denom;
                let avg_ev = spot.weights[p]
                    .iter()
                    .zip(avg.iter())
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>()
                    / denom;
                (br_ev, avg_ev)
            };
            let ((br0, v0), (br1, v1)) = rayon::join(|| eval_pair(0), || eval_pair(1));
            return ((br0 - v0) + (br1 - v1)) / 2.0;
        }
        let eval_br = |p: usize| -> f64 {
            let cfv = self.traverse_br(0, p, &spot.weights[1 - p], Dealt::default());
            spot.weights[p]
                .iter()
                .zip(cfv.iter())
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom
        };
        if spot.tree.config.general_sum() {
            // With rake the game is not zero-sum: compare against actual EVs.
            // Run all four independent read-only traversals in parallel to keep
            // every core busy across flop action/chance barriers.
            let eval_avg = |p: usize| -> f64 {
                let cfv = self.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
                spot.weights[p]
                    .iter()
                    .zip(cfv.iter())
                    .map(|(&w, &val)| w as f64 * val as f64)
                    .sum::<f64>()
                    / denom
            };
            let ((br0, br1), (v0, v1)) = rayon::join(
                || rayon::join(|| eval_br(0), || eval_br(1)),
                || rayon::join(|| eval_avg(0), || eval_avg(1)),
            );
            ((br0 - v0) + (br1 - v1)) / 2.0
        } else {
            let (br0, br1) = rayon::join(|| eval_br(0), || eval_br(1));
            (br0 + br1) / 2.0
        }
    }

    /// Equity (win + tie/2 share against the opponent's reach distribution)
    /// for each of player p's hands, enumerating remaining board runouts.
    /// Returns NaN for hands with no compatible opponent holdings/runouts.
    pub fn equity(&self, p: usize, reach_o: &[f32], dealt: Dealt) -> Vec<f32> {
        equity_for_spot(&self.spot, p, reach_o, dealt)
    }
}

/// One hand of `p` against EACH hand of the opponent, over every way the
/// board can still run out: `[runouts the hand wins, runouts tied, runouts
/// the two hands can both be in]` per opponent hand. `equity_for_spot` for
/// a reach `r` is `Σ r·(wins + ties / 2) / Σ r·both` of this.
pub fn showdowns_against(
    spot: &crate::game::Spot,
    p: usize,
    i: usize,
    dealt: Dealt,
) -> Vec<[u32; 3]> {
    let o = 1 - p;
    let mut out = vec![[0u32; 3]; spot.hands[o].len()];
    let mask = spot.hands[p][i].mask;
    let mut board = |d: Dealt| {
        let eval = spot.river.get(&d);
        let Some(&(stren, _)) = eval.sorted[p].iter().find(|e| e.1 as usize == i) else {
            return;
        };
        for &(stren_o, j) in &eval.sorted[o] {
            let j = j as usize;
            if spot.hands[o][j].mask & mask != 0 {
                continue;
            }
            let row = &mut out[j];
            row[0] += u32::from(stren > stren_o);
            row[1] += u32::from(stren == stren_o);
            row[2] += 1;
        }
    };
    let free = |c: u8| spot.board_mask & (1 << c) == 0 && !dealt.contains(c);
    match spot.board.len() + dealt.len as usize {
        5 => board(dealt),
        4 => {
            for c in (0..52u8).filter(|&c| free(c)) {
                board(dealt.push(c));
            }
        }
        _ => {
            for t in (0..52u8).filter(|&c| free(c)) {
                for r in ((t + 1)..52).filter(|&c| free(c)) {
                    board(Dealt::default().push(t).push(r));
                }
            }
        }
    }
    out
}

/// Showdown equity depends on cards and opposing reach, not strategy arenas.
/// Shared by Solver and research storage callers; summation order is unchanged.
pub fn equity_for_spot(
    spot: &crate::game::Spot,
    p: usize,
    reach_o: &[f32],
    dealt: Dealt,
) -> Vec<f32> {
    let nh = spot.hands[p].len();
    let mut win = vec![0f64; nh];
    let mut tie = vec![0f64; nh];
    let mut valid = vec![0f64; nh];
    let board_len = spot.board.len() + dealt.len as usize;
    match board_len {
        5 => {
            sweep_buckets(
                spot.river.get(&dealt),
                p,
                &spot.hands[p],
                &spot.hands[1 - p],
                reach_o,
                &spot.same_combo[p],
                &mut win,
                &mut tie,
                &mut valid,
            );
        }
        4 => {
            for c in 0..52u8 {
                if spot.board_mask & (1 << c) != 0 || dealt.contains(c) {
                    continue;
                }
                let mut ro = reach_o.to_vec();
                let cm = 1u64 << c;
                for (j, h) in spot.hands[1 - p].iter().enumerate() {
                    if h.mask & cm != 0 {
                        ro[j] = 0.0;
                    }
                }
                sweep_buckets(
                    spot.river.get(&dealt.push(c)),
                    p,
                    &spot.hands[p],
                    &spot.hands[1 - p],
                    &ro,
                    &spot.same_combo[p],
                    &mut win,
                    &mut tie,
                    &mut valid,
                );
            }
        }
        _ => {
            for t in 0..52u8 {
                if spot.board_mask & (1 << t) != 0 {
                    continue;
                }
                let tm = 1u64 << t;
                let mut ro_t = reach_o.to_vec();
                for (j, h) in spot.hands[1 - p].iter().enumerate() {
                    if h.mask & tm != 0 {
                        ro_t[j] = 0.0;
                    }
                }
                for r in (t + 1)..52 {
                    if spot.board_mask & (1 << r) != 0 {
                        continue;
                    }
                    let rm = 1u64 << r;
                    let mut ro = ro_t.clone();
                    for (j, h) in spot.hands[1 - p].iter().enumerate() {
                        if h.mask & rm != 0 {
                            ro[j] = 0.0;
                        }
                    }
                    sweep_buckets(
                        spot.river.get(&Dealt::default().push(t).push(r)),
                        p,
                        &spot.hands[p],
                        &spot.hands[1 - p],
                        &ro,
                        &spot.same_combo[p],
                        &mut win,
                        &mut tie,
                        &mut valid,
                    );
                }
            }
        }
    }
    (0..nh)
        .map(|i| {
            if valid[i] > 1e-12 {
                ((win[i] + 0.5 * tie[i]) / valid[i]) as f32
            } else {
                f32::NAN
            }
        })
        .collect()
}
