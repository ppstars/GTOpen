//! Single-sided automatic bet sizing simplification (v1.0).
//!
//! Given a standard 2-player postflop setup and a single target player (OOP or IP),
//! this module handles:
//! - Scope/preflight validation (2p, zero rake, no ICM, no locks, DCFR; donk/all-in diffs)
//! - Deterministic candidate menu enumeration from the target player's non-allin bet sizes
//! - Semantic action masks against the Full tree (never matching by post-prune action index)
//! - Edit Lines projection onto pruned candidate trees
//! - Physical pruned tree construction and structural audit against the Full tree
//! - Weighted multi-board score aggregation without silent renormalization

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{
    cards::parse_cards,
    cfr::Algorithm,
    game::{Spot, SpotConfig},
    tree::{
        step_matches_action, Action, BetSize, LineOp, LineStep, StreetSizing, KIND_ACTION,
        KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, OOP, SENTINEL,
    },
};

/// Which side to simplify in a single-sided run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SimplifyTarget {
    Oop,
    Ip,
}

impl SimplifyTarget {
    pub fn index(self) -> usize {
        match self {
            Self::Oop => 0,
            Self::Ip => 1,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Oop => "OOP",
            Self::Ip => "IP",
        }
    }

    pub fn opponent(self) -> Self {
        match self {
            Self::Oop => Self::Ip,
            Self::Ip => Self::Oop,
        }
    }
}

/// User-facing simplification parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimplifyConfig {
    pub target: SimplifyTarget,
    /// Number of non-allin bet sizes to keep per street: `[flop, turn, river]`.
    #[serde(default = "default_keep")]
    pub keep: [usize; 3],
    /// Explicitly allow temporarily enabling `add_allin = true` for this run only.
    #[serde(default)]
    pub allow_temp_add_allin: bool,
    /// Explicitly allow temporarily clearing OOP donk sizes for this run only.
    #[serde(default)]
    pub allow_temp_no_donk: bool,
}

pub fn default_keep() -> [usize; 3] {
    [1, 1, 2]
}

/// Default precision schedule (% of starting pot) derived from starting street.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrecisionSchedule {
    /// Full-tree screening target (`None` on River where all menus are compared directly).
    pub full_pct: Option<f64>,
    /// Candidate comparison target.
    pub compare_pct: f64,
    /// Final winner target (always respects user's requested target).
    pub final_pct: f64,
    /// True on River-root spots where we compare all legal menus directly without RBR.
    pub direct_compare: bool,
}

impl PrecisionSchedule {
    pub fn for_root_street(root_street: u8, user_final_pct: f64) -> Self {
        match root_street {
            0 => {
                let final_pct = if user_final_pct.is_finite() && user_final_pct > 0.0 {
                    user_final_pct
                } else {
                    0.5
                };
                Self {
                    full_pct: Some(1.5),
                    compare_pct: 1.0,
                    final_pct,
                    direct_compare: false,
                }
            }
            1 => {
                let final_pct = if user_final_pct.is_finite() && user_final_pct > 0.0 {
                    user_final_pct
                } else {
                    0.1
                };
                Self {
                    full_pct: Some(0.5),
                    compare_pct: 0.3,
                    final_pct,
                    direct_compare: false,
                }
            }
            _ => {
                let final_pct = if user_final_pct.is_finite() && user_final_pct > 0.0 {
                    user_final_pct
                } else {
                    0.05
                };
                Self {
                    full_pct: None,
                    compare_pct: final_pct,
                    final_pct,
                    direct_compare: true,
                }
            }
        }
    }

    pub fn default_final_pct(root_street: u8) -> f64 {
        match root_street {
            0 => 0.5,
            1 => 0.1,
            _ => 0.05,
        }
    }
}

/// One candidate fixed non-allin bet menu for the target player across all 3 streets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateMenu {
    /// Deterministic canonical ID used for persistence and tie-breaking (e.g. `s0:33|s1:50|s2:50+75`).
    pub id: String,
    /// Deterministic numeric ordering key (quantized `pct * 1000` rounded to `u64` per street).
    pub sort_key: Vec<Vec<u64>>,
    /// Human-readable label (e.g. `F33_T50_R50+75`).
    pub display: String,
    /// Selected non-allin `BetSize::PotPct` sizes per street: `[flop, turn, river]`.
    pub bets: [Vec<BetSize>; 3],
}

/// Availability of betting opportunities for the target player on one street.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreetBetStatus {
    /// At least one non-allin, non-donk bet decision node exists.
    NormalBets,
    /// Only legal all-in bets exist (no non-allin bet decision node).
    AllInOnly,
    /// No non-donk bet decision node exists on this street.
    NoBetOpportunity,
}

impl CandidateMenu {
    pub fn from_bets(bets: [Vec<f64>; 3], root_street: u8, active_streets: [bool; 3]) -> Self {
        let status = active_streets.map(|a| {
            if a {
                StreetBetStatus::NormalBets
            } else {
                StreetBetStatus::NoBetOpportunity
            }
        });
        Self::from_bets_with_status(bets, root_street, status)
    }

    pub fn from_bets_with_status(
        bets: [Vec<f64>; 3],
        root_street: u8,
        street_status: [StreetBetStatus; 3],
    ) -> Self {
        let mut clean_bets: [Vec<BetSize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut sort_key = Vec::with_capacity(3);
        let mut id_parts = Vec::new();
        let mut disp_parts = Vec::new();
        let street_tags = ["F", "T", "R"];

        for s in 0..3 {
            let mut vals = bets[s].clone();
            vals.sort_by(f64::total_cmp);
            vals.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            // For positive finite f64, IEEE-754 bit representation preserves strict monotonic order.
            let keys: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
            sort_key.push(keys);
            clean_bets[s] = vals.iter().map(|&v| BetSize::PotPct(v)).collect();

            if s >= root_street as usize {
                let joined = if vals.is_empty() {
                    match street_status[s] {
                        StreetBetStatus::NormalBets | StreetBetStatus::AllInOnly => {
                            "allin".to_string()
                        }
                        StreetBetStatus::NoBetOpportunity => "na".to_string(),
                    }
                } else {
                    vals.iter()
                        .map(|&v| format_pct_exact(v))
                        .collect::<Vec<_>>()
                        .join("+")
                };
                id_parts.push(format!("s{s}:{joined}"));
                let disp_val = if vals.is_empty() {
                    match street_status[s] {
                        StreetBetStatus::NormalBets | StreetBetStatus::AllInOnly => {
                            "AI".to_string()
                        }
                        StreetBetStatus::NoBetOpportunity => "—".to_string(),
                    }
                } else {
                    joined
                };
                disp_parts.push(format!("{}{disp_val}", street_tags[s]));
            }
        }

        Self {
            id: id_parts.join("|"),
            sort_key,
            display: disp_parts.join("_"),
            bets: clean_bets,
        }
    }

    pub fn street_sizes_pct(&self) -> [Vec<f64>; 3] {
        let extract = |v: &[BetSize]| -> Vec<f64> {
            v.iter()
                .filter_map(|b| match b {
                    BetSize::PotPct(p) => Some(*p),
                    _ => None,
                })
                .collect()
        };
        [
            extract(&self.bets[0]),
            extract(&self.bets[1]),
            extract(&self.bets[2]),
        ]
    }
}

/// Issue discovered during preflight validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightIssue {
    /// Machine-readable issue code (e.g. `"rake"`, `"icm"`, `"add_allin_off"`, `"donk_enabled"`, `"line_conflict"`).
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub message: String,
    /// True when the user can explicitly accept a temporary override for this run only.
    pub overridable: bool,
}

/// Preflight check summary returned before starting a simplification job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub ok: bool,
    pub target: SimplifyTarget,
    pub root_street: u8,
    pub active_streets: [bool; 3],
    pub street_status: [StreetBetStatus; 3],
    pub rake_pct: f64,
    pub rake_cap: f64,
    pub available_sizes: [Vec<f64>; 3],
    pub effective_keep: [usize; 3],
    pub candidate_count: usize,
    pub direct_compare: bool,
    pub menus_preview: Vec<String>,
    pub precision: PrecisionSchedule,
    pub issues: Vec<PreflightIssue>,
}

/// Format a bet percentage with exact round-trip precision (no rounding collision).
pub fn format_pct_exact(v: f64) -> String {
    if v.is_finite() && (v - v.round()).abs() < 1e-12 && v.abs() < (i64::MAX as f64 / 2.0) {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

/// Helper to format a bet percentage without noisy trailing `.0`.
pub fn format_pct_short(v: f64) -> String {
    format_pct_exact(v)
}

/// True when two closed intervals `[lo, hi]` overlap.
pub fn intervals_overlap(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 <= b.1 && b.0 <= a.1
}

/// Interval for `EV(a) - EV(b)` given bounds `a = [la, ua]`, `b = [lb, ub]`.
pub fn ev_diff_interval(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 - b.1, a.1 - b.0)
}

/// Extract deduplicated, ascending non-allin `PotPct` bet sizes for one player across 3 streets.
pub fn extract_candidate_bets(config: &SpotConfig, target: SimplifyTarget) -> [Vec<f64>; 3] {
    let streets = match target {
        SimplifyTarget::Oop => &config.tree.oop,
        SimplifyTarget::Ip => &config.tree.ip,
    };
    let mut out: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for s in 0..3 {
        let mut vals: Vec<f64> = streets[s]
            .bet
            .iter()
            .filter_map(|b| match b {
                BetSize::PotPct(p) if p.is_finite() && *p > 0.0 => Some(*p),
                _ => None,
            })
            .collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        out[s] = vals;
    }
    out
}

/// Return a derived `SpotConfig` with only explicitly accepted temporary overrides applied.
/// Never mutates the caller's original `SpotConfig`.
pub fn derive_effective_config(
    original: &SpotConfig,
    cfg: &SimplifyConfig,
    root_street: u8,
) -> SpotConfig {
    let mut eff = original.clone();
    if cfg.allow_temp_add_allin {
        eff.tree.add_allin = true;
    }
    if cfg.allow_temp_no_donk {
        for s in root_street as usize..3 {
            eff.tree.oop[s].donk.clear();
        }
    }
    eff
}

/// Detect whether any street has an OOP donk bet configured on or after `root_street`.
pub fn has_configured_donk(config: &SpotConfig, root_street: u8) -> bool {
    let rs = root_street as usize;
    ((rs + 1)..3).any(|s| !config.tree.oop[s].donk.is_empty())
}

/// Classify each street's non-donk bet opportunities for `target` in `spot`.
/// Distinguishes `NormalBets`, `AllInOnly`, and `NoBetOpportunity`.
pub fn street_bet_status(spot: &Spot, target: SimplifyTarget) -> [StreetBetStatus; 3] {
    let mut has_normal = [false; 3];
    let mut has_allin = [false; 3];
    let target_u8 = target.index() as u8;
    let carry_agg = spot
        .tree
        .config
        .carry_aggressor_through_checks
        .unwrap_or(false);
    let root_street = spot.tree.root_street;
    let half = spot.tree.config.starting_pot / 2.0;

    fn dfs(
        spot: &Spot,
        node_idx: u32,
        st: WalkState,
        target_u8: u8,
        root_street: u8,
        carry_agg: bool,
        half: f64,
        has_normal: &mut [bool; 3],
        has_allin: &mut [bool; 3],
    ) {
        let node = &spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {}
            KIND_CHANCE => {
                let cs = node.children_start as usize;
                for c in 0..node.num_children as usize {
                    let child = spot.tree.children[cs + c];
                    if child != SENTINEL {
                        let next_st = WalkState {
                            to_act: OOP,
                            put: st.put,
                            street_bet: [0.0, 0.0],
                            last_aggressor: st.next_aggressor,
                            next_aggressor: st.next_aggressor,
                            checked: false,
                        };
                        dfs(
                            spot, child, next_st, target_u8, root_street, carry_agg, half,
                            has_normal, has_allin,
                        );
                        break;
                    }
                }
            }
            KIND_ACTION => {
                let cs = node.children_start as usize;
                let a_start = node.actions_start as usize;
                let na = node.num_children as usize;
                let me = node.player as usize;
                let opp = 1 - me;
                let facing = st.street_bet[opp] - st.street_bet[me];
                let is_donk_node = node.player == OOP
                    && node.street > root_street
                    && st.last_aggressor == Some(1)
                    && facing <= 1e-9;

                if node.player == target_u8 && facing <= 1e-9 && !is_donk_node {
                    let stack_me = spot.tree.config.effective_stack - (st.put[me] - half);
                    for a in 0..na {
                        if let Action::Bet(amt) = spot.tree.actions[a_start + a] {
                            let is_allin = amt >= stack_me - 1e-6;
                            if is_allin {
                                has_allin[node.street as usize] = true;
                            } else {
                                has_normal[node.street as usize] = true;
                            }
                        }
                    }
                }

                for a in 0..na {
                    let action = spot.tree.actions[a_start + a];
                    let child = spot.tree.children[cs + a];
                    let next_st = advance_walk_state(st, me, action, carry_agg);
                    dfs(
                        spot, child, next_st, target_u8, root_street, carry_agg, half,
                        has_normal, has_allin,
                    );
                }
            }
            _ => {}
        }
    }

    let init = WalkState {
        to_act: OOP,
        put: [half, half],
        street_bet: [0.0, 0.0],
        last_aggressor: None,
        next_aggressor: None,
        checked: false,
    };
    dfs(
        spot,
        0,
        init,
        target_u8,
        root_street,
        carry_agg,
        half,
        &mut has_normal,
        &mut has_allin,
    );
    let mut out = [StreetBetStatus::NoBetOpportunity; 3];
    for s in 0..3 {
        out[s] = if has_normal[s] {
            StreetBetStatus::NormalBets
        } else if has_allin[s] {
            StreetBetStatus::AllInOnly
        } else {
            StreetBetStatus::NoBetOpportunity
        };
    }
    out
}

/// Check which streets have at least one active non-donk bet decision node for `target`
/// in the given `Spot` tree.
pub fn active_bet_streets(spot: &Spot, target: SimplifyTarget) -> [bool; 3] {
    street_bet_status(spot, target).map(|s| s == StreetBetStatus::NormalBets)
}

#[derive(Clone, Copy)]
struct WalkState {
    to_act: u8,
    put: [f64; 2],
    street_bet: [f64; 2],
    last_aggressor: Option<u8>,
    next_aggressor: Option<u8>,
    checked: bool,
}

fn advance_walk_state(st: WalkState, me: usize, action: Action, carry_agg: bool) -> WalkState {
    match action {
        Action::Fold => st,
        Action::Check => {
            if st.checked {
                let agg = if carry_agg { st.last_aggressor } else { None };
                WalkState {
                    next_aggressor: agg,
                    ..st
                }
            } else {
                WalkState {
                    to_act: st.to_act ^ 1,
                    checked: true,
                    ..st
                }
            }
        }
        Action::Call(to) => {
            let mut put = st.put;
            put[me] += to - st.street_bet[me];
            WalkState {
                put,
                next_aggressor: Some(st.to_act ^ 1),
                ..st
            }
        }
        Action::Bet(to) | Action::Raise(to) => {
            let mut put = st.put;
            put[me] += to - st.street_bet[me];
            let mut street_bet = st.street_bet;
            street_bet[me] = to;
            WalkState {
                to_act: st.to_act ^ 1,
                put,
                street_bet,
                ..st
            }
        }
    }
}

/// Generate all size-`k` combinations (indices ascending) from `items`.
fn combinations(items: &[f64], k: usize) -> Vec<Vec<f64>> {
    if k == 0 {
        return vec![Vec::new()];
    }
    if k >= items.len() {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn rec(items: &[f64], start: usize, k: usize, cur: &mut Vec<f64>, out: &mut Vec<Vec<f64>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        let need = k - cur.len();
        for i in start..=(items.len() - need) {
            cur.push(items[i]);
            rec(items, i + 1, k, cur, out);
            cur.pop();
        }
    }
    rec(items, 0, k, &mut cur, &mut out);
    out
}

/// Enumerate deduplicated, stably ordered candidate menus for `target`.
///
/// `active_streets` indicates whether the target player actually has at least
/// one non-allin non-donk bet decision node on each street (for a multi-board
/// subset, OR across all boards so we only skip a street if ALL boards lack it).
pub fn enumerate_menus(
    config: &SpotConfig,
    cfg: &SimplifyConfig,
    root_street: u8,
    active_streets: [bool; 3],
) -> (Vec<CandidateMenu>, [usize; 3]) {
    let available = extract_candidate_bets(config, cfg.target);
    let mut effective_keep = [0usize; 3];
    let mut per_street: [Vec<Vec<f64>>; 3] = [vec![vec![]], vec![vec![]], vec![vec![]]];

    for s in root_street as usize..3 {
        let n = available[s].len();
        if !active_streets[s] || n == 0 {
            effective_keep[s] = 0;
            per_street[s] = vec![Vec::new()];
        } else {
            let k = cfg.keep[s].min(n);
            effective_keep[s] = k;
            per_street[s] = combinations(&available[s], k);
        }
    }

    let mut menus = Vec::new();
    let mut seen = HashSet::new();
    for f in &per_street[0] {
        for t in &per_street[1] {
            for r in &per_street[2] {
                let menu =
                    CandidateMenu::from_bets([f.clone(), t.clone(), r.clone()], root_street, active_streets);
                if seen.insert(menu.id.clone()) {
                    menus.push(menu);
                }
            }
        }
    }
    menus.sort_by(|a, b| a.sort_key.cmp(&b.sort_key).then_with(|| a.id.cmp(&b.id)));
    (menus, effective_keep)
}

/// Run preflight checks for single-sided simplification on a `SpotConfig`.
/// Does NOT start a solve or mutate the original config.
pub fn preflight_simplify(
    original: &SpotConfig,
    lines: &[LineOp],
    cfg: &SimplifyConfig,
    algo: Algorithm,
    has_locks: bool,
    has_fits: bool,
    has_trust: bool,
    user_final_pct: f64,
    full_spot: Option<&Spot>,
) -> PreflightReport {
    let mut issues = Vec::new();
    let board_len = parse_cards(&original.board).map(|b| b.len()).unwrap_or(3);
    let root_street = board_len.saturating_sub(3).min(2) as u8;

    if !original.tree.rake_pct.is_finite()
        || original.tree.rake_pct < 0.0
        || original.tree.rake_pct >= 1.0
    {
        issues.push(PreflightIssue {
            kind: "rake".to_string(),
            path: Some("Tree Rake %".to_string()),
            message: format!(
                "Invalid rake fraction {} (must be finite and in [0, 1), e.g. 0.05 = 5%).",
                original.tree.rake_pct
            ),
            overridable: false,
        });
    }
    if !original.tree.rake_cap.is_finite() || original.tree.rake_cap < 0.0 {
        issues.push(PreflightIssue {
            kind: "rake".to_string(),
            path: Some("Tree Rake Cap".to_string()),
            message: format!(
                "Invalid rake cap {} (must be finite and >= 0; 0 means uncapped).",
                original.tree.rake_cap
            ),
            overridable: false,
        });
    }
    if original.tree.icm.is_some() {
        issues.push(PreflightIssue {
            kind: "icm".to_string(),
            path: None,
            message: "Simplification v1 does not support ICM payouts. Disable ICM or switch Simplify to Off.".to_string(),
            overridable: false,
        });
    }
    if algo != Algorithm::Dcfr {
        issues.push(PreflightIssue {
            kind: "algorithm".to_string(),
            path: None,
            message: format!(
                "Simplification v1 requires DCFR (current algorithm: {}).",
                algo.name()
            ),
            overridable: false,
        });
    }
    if has_locks || has_fits || has_trust {
        issues.push(PreflightIssue {
            kind: "locks".to_string(),
            path: None,
            message: "Simplification v1 cannot run with active node locks, fits, or Trust the Read.".to_string(),
            overridable: false,
        });
    }
    if !original.tree.add_allin && !cfg.allow_temp_add_allin {
        issues.push(PreflightIssue {
            kind: "add_allin_off".to_string(),
            path: None,
            message: "Legal all-ins are kept separately during simplification, but 'Add all-in' is currently off in Setup.".to_string(),
            overridable: true,
        });
    }
    if has_configured_donk(original, root_street) && !cfg.allow_temp_no_donk {
        issues.push(PreflightIssue {
            kind: "donk_enabled".to_string(),
            path: None,
            message: "Donk bets are disabled during simplification (probes are kept), but OOP has donk sizes configured.".to_string(),
            overridable: true,
        });
    }

    // Reject unsupported or invalid bet size entries in the target's Bet lists without dropping them.
    let target_streets = match cfg.target {
        SimplifyTarget::Oop => &original.tree.oop,
        SimplifyTarget::Ip => &original.tree.ip,
    };
    let street_names = ["Flop", "Turn", "River"];
    for s in root_street as usize..3 {
        for b in &target_streets[s].bet {
            match b {
                BetSize::PotPct(p) if p.is_finite() && *p > 0.0 => {}
                BetSize::AllIn => {
                    // Explicit all-in token is legal in Setup; handled separately from normal bet menu.
                }
                BetSize::PrevMult(m) => {
                    issues.push(PreflightIssue {
                        kind: "invalid_bet_size".to_string(),
                        path: Some(format!("{} {} Bet", cfg.target.label(), street_names[s])),
                        message: format!(
                            "Unsupported bet size multiple ({m}x) in {} {} Bet. Use positive pot percentages only.",
                            cfg.target.label(),
                            street_names[s]
                        ),
                        overridable: false,
                    });
                }
                BetSize::PotPct(p) => {
                    issues.push(PreflightIssue {
                        kind: "invalid_bet_size".to_string(),
                        path: Some(format!("{} {} Bet", cfg.target.label(), street_names[s])),
                        message: format!(
                            "Invalid bet size ({p}) in {} {} Bet. Must be a positive finite pot percentage.",
                            cfg.target.label(),
                            street_names[s]
                        ),
                        overridable: false,
                    });
                }
            }
        }
    }

    let available_sizes = extract_candidate_bets(original, cfg.target);
    let street_status = if let Some(spot) = full_spot {
        street_bet_status(spot, cfg.target)
    } else {
        let mut st = [StreetBetStatus::NoBetOpportunity; 3];
        for s in root_street as usize..3 {
            st[s] = if !available_sizes[s].is_empty() {
                StreetBetStatus::NormalBets
            } else if original.tree.add_allin || cfg.allow_temp_add_allin {
                StreetBetStatus::AllInOnly
            } else {
                StreetBetStatus::NoBetOpportunity
            };
        }
        st
    };
    let active_streets = street_status.map(|s| s == StreetBetStatus::NormalBets);

    let (menus, effective_keep) = enumerate_menus(original, cfg, root_street, active_streets);

    // Check Edit Lines compatibility across ALL candidate menus (no 36-menu truncation).
    if !lines.is_empty() {
        let eff_cfg = derive_effective_config(original, cfg, root_street);
        for m in &menus {
            if let Err(err) = project_lines_for_pruned(&eff_cfg, cfg.target, m, lines, root_street) {
                issues.push(PreflightIssue {
                    kind: "line_conflict".to_string(),
                    path: Some(m.display.clone()),
                    message: format!("Board {}: {err}", eff_cfg.board),
                    overridable: false,
                });
                break;
            }
        }
    }

    let ok = issues.is_empty();
    let precision = PrecisionSchedule::for_root_street(root_street, user_final_pct);
    let menus_preview = menus.iter().take(12).map(|m| m.display.clone()).collect();

    PreflightReport {
        ok,
        target: cfg.target,
        root_street,
        active_streets,
        street_status,
        rake_pct: original.tree.rake_pct,
        rake_cap: original.tree.rake_cap,
        available_sizes,
        effective_keep,
        candidate_count: menus.len(),
        direct_compare: precision.direct_compare,
        menus_preview,
        precision,
        issues,
    }
}

/// Build the semantic allowed-action bitmask vector over `full_spot.tree.nodes`
/// for `target` under `menu`.
///
/// - Opponent nodes receive all-1s over `0..num_children`.
/// - Target nodes keep Fold, Check, Call, Raise, and legal non-donk All-in bets,
///   disallow donk bets, and keep non-allin non-donk bets matching `menu.bets[street]`.
/// - Fails with a descriptive path if any target node ends up with zero allowed actions.
pub fn build_menu_masks(
    full_spot: &Spot,
    target: SimplifyTarget,
    menu: &CandidateMenu,
) -> Result<Vec<u64>, String> {
    let n_nodes = full_spot.tree.nodes.len();
    let mut masks = vec![0u64; n_nodes];
    let target_u8 = target.index() as u8;
    let carry_agg = full_spot
        .tree
        .config
        .carry_aggressor_through_checks
        .unwrap_or(false);
    let root_street = full_spot.tree.root_street;
    let half = full_spot.tree.config.starting_pot / 2.0;
    let eff_stack = full_spot.tree.config.effective_stack;
    let allin_thr = full_spot.tree.config.allin_threshold;

    let mut path_buf: Vec<String> = Vec::new();
    let mut stack: Vec<(u32, WalkState, usize)> = vec![(
        0,
        WalkState {
            to_act: OOP,
            put: [half, half],
            street_bet: [0.0, 0.0],
            last_aggressor: None,
            next_aggressor: None,
            checked: false,
        },
        0,
    )];

    while let Some((node_idx, st, depth)) = stack.pop() {
        path_buf.truncate(depth);
        let node = &full_spot.tree.nodes[node_idx as usize];
        match node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {}
            KIND_CHANCE => {
                let cs = node.children_start as usize;
                for c in 0..node.num_children as usize {
                    let child = full_spot.tree.children[cs + c];
                    if child != SENTINEL {
                        let next_st = WalkState {
                            to_act: OOP,
                            put: st.put,
                            street_bet: [0.0, 0.0],
                            last_aggressor: st.next_aggressor,
                            next_aggressor: st.next_aggressor,
                            checked: false,
                        };
                        stack.push((child, next_st, depth));
                    }
                }
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                if na > 64 {
                    return Err(format!(
                        "node {node_idx} has {na} actions (simplification mask supports at most 64)"
                    ));
                }
                let cs = node.children_start as usize;
                let a_start = node.actions_start as usize;
                let me = node.player as usize;
                let opp = 1 - me;

                if node.player != target_u8 {
                    masks[node_idx as usize] = if na == 64 { u64::MAX } else { (1u64 << na) - 1 };
                } else {
                    let facing = st.street_bet[opp] - st.street_bet[me];
                    let stack_me = eff_stack - (st.put[me] - half);
                    let pot = st.put[0] + st.put[1];
                    let is_donk_node = node.player == OOP
                        && node.street > root_street
                        && st.last_aggressor == Some(1)
                        && facing <= 1e-9;

                    // Precompute the exact non-allin/capped bet amounts allowed by this menu.
                    let mut allowed_bets: Vec<f64> = Vec::new();
                    if facing <= 1e-9 && !is_donk_node && stack_me > 1e-9 {
                        let max_to = stack_me;
                        for size in &menu.bets[node.street as usize] {
                            let mut to = match size {
                                BetSize::PotPct(p) => p / 100.0 * pot,
                                BetSize::AllIn => max_to,
                                BetSize::PrevMult(_) => continue,
                            };
                            if to <= 1e-9 {
                                continue;
                            }
                            if to >= max_to - 1e-9 || to >= allin_thr * max_to - 1e-9 {
                                to = max_to;
                            }
                            allowed_bets.push(to);
                        }
                    }

                    let mut mask = 0u64;
                    for a in 0..na {
                        let action = full_spot.tree.actions[a_start + a];
                        let allow = match action {
                            Action::Fold | Action::Check | Action::Call(_) | Action::Raise(_) => {
                                true
                            }
                            Action::Bet(amt) => {
                                let is_allin = amt >= stack_me - 1e-6;
                                if is_donk_node {
                                    false
                                } else if is_allin {
                                    true
                                } else {
                                    allowed_bets.iter().any(|&t| (t - amt).abs() < 1e-5)
                                }
                            }
                        };
                        if allow {
                            mask |= 1u64 << a;
                        }
                    }
                    if mask == 0 {
                        let path_desc = if path_buf.is_empty() {
                            "root".to_string()
                        } else {
                            path_buf.join(" -> ")
                        };
                        return Err(format!(
                            "{} has no legal actions left under menu {} at path {}",
                            target.label(),
                            menu.display,
                            path_desc
                        ));
                    }
                    masks[node_idx as usize] = mask;
                }

                for a in 0..na {
                    let action = full_spot.tree.actions[a_start + a];
                    let child = full_spot.tree.children[cs + a];
                    let next_st = advance_walk_state(st, me, action, carry_agg);
                    // Only push short action labels on demand? Keep it empty for speed on huge trees.
                    stack.push((child, next_st, depth));
                }
            }
            _ => {}
        }
    }

    Ok(masks)
}

/// Produce a pruned `SpotConfig` where ONLY `target`'s non-allin bet sizes
/// are replaced by `menu.bets` (and donk is cleared if not already).
/// Opponent sizing, raises, `add_allin`, `max_raises`, and `allin_threshold`
/// are kept intact.
pub fn pruned_spot_config(
    effective_cfg: &SpotConfig,
    target: SimplifyTarget,
    menu: &CandidateMenu,
    root_street: u8,
) -> SpotConfig {
    let mut cfg = effective_cfg.clone();
    let target_streets: &mut [StreetSizing; 3] = match target {
        SimplifyTarget::Oop => &mut cfg.tree.oop,
        SimplifyTarget::Ip => &mut cfg.tree.ip,
    };
    for s in root_street as usize..3 {
        target_streets[s].bet = menu.bets[s].clone();
    }
    // Ensure donk bets remain disabled for the simplified tree.
    for s in root_street as usize..3 {
        cfg.tree.oop[s].donk.clear();
    }
    cfg
}

/// Project Edit Lines operations onto the unedited pruned tree.
///
/// - If a `RemovePath` or `RemoveChecked` references a prefix or target bet
///   that the candidate menu itself removed, that edit is dropped (the action
///   is already absent and downstream paths do not exist).
/// - If the path and target action still exist in the pruned tree, the edit is
///   preserved so the action is never resurrected.
/// - If removing a surviving action would leave a node with 0 actions or
///   violates semantic metadata, returns a descriptive error.
pub fn project_lines_for_pruned(
    effective_cfg: &SpotConfig,
    target: SimplifyTarget,
    menu: &CandidateMenu,
    lines: &[LineOp],
    root_street: u8,
) -> Result<Vec<LineOp>, String> {
    if lines.is_empty() {
        return Ok(Vec::new());
    }
    let pruned_cfg = pruned_spot_config(effective_cfg, target, menu, root_street);
    let board = parse_cards(&pruned_cfg.board)?;
    // Build a lightweight unedited tree with dummy hand counts (1, 1) to test paths.
    let unedited_tree = crate::tree::TreeBuilder::build_from_lines(
        &pruned_cfg.tree,
        &board,
        [1, 1],
        &[],
        None,
    )?;

    let mut projected = Vec::new();
    let mut surviving_removals: Vec<Vec<LineStep>> = Vec::new();

    for op in lines {
        match op {
            LineOp::RemovePath(steps) | LineOp::RemoveChecked { steps, .. } => {
                if steps.is_empty() {
                    return Err("Edit Lines rule has an empty path".to_string());
                }
                match trace_steps_in_tree(&unedited_tree, steps) {
                    TraceOutcome::MissingPrefix | TraceOutcome::MissingTarget => {
                        // Already eliminated by this candidate menu.
                    }
                    TraceOutcome::Found { node_idx } => {
                        let node = &unedited_tree.nodes[node_idx as usize];
                        if node.num_children <= 1 {
                            return Err(format!(
                                "Edit Lines rule at {:?} conflicts with the only remaining legal action under menu {}",
                                steps, menu.display
                            ));
                        }
                        if !surviving_removals.iter().any(|p| p == steps) {
                            surviving_removals.push(steps.clone());
                            projected.push(op.clone());
                        }
                    }
                }
            }
            LineOp::Add(_) | LineOp::Remove(_) => {
                return Err(
                    "Legacy Add/Remove line edits are not supported by automatic simplification"
                        .to_string(),
                );
            }
        }
    }

    // Check that multiple surviving removals targeting the same node don't empty it.
    for op_idx in 0..surviving_removals.len() {
        let prefix = &surviving_removals[op_idx][..surviving_removals[op_idx].len() - 1];
        if let TraceOutcome::Found { node_idx } = trace_prefix_in_tree(&unedited_tree, prefix) {
            let na = unedited_tree.nodes[node_idx as usize].num_children as usize;
            let removed_here = surviving_removals
                .iter()
                .filter(|s| s.len() == prefix.len() + 1 && &s[..prefix.len()] == prefix)
                .count();
            if removed_here >= na {
                return Err(format!(
                    "Edit Lines rules remove all {na} actions at path {:?} under menu {}",
                    prefix, menu.display
                ));
            }
        }
    }

    Ok(projected)
}

enum TraceOutcome {
    Found { node_idx: u32 },
    MissingPrefix,
    MissingTarget,
}

fn trace_prefix_in_tree(tree: &crate::tree::Tree, prefix: &[LineStep]) -> TraceOutcome {
    let mut cur = 0u32;
    for step in prefix.iter() {
        loop {
            let node = &tree.nodes[cur as usize];
            if node.kind == KIND_CHANCE {
                let cs = node.children_start as usize;
                let mut next = None;
                for c in 0..node.num_children as usize {
                    let ch = tree.children[cs + c];
                    if ch != SENTINEL {
                        next = Some(ch);
                        break;
                    }
                }
                match next {
                    Some(ch) => cur = ch,
                    None => return TraceOutcome::MissingPrefix,
                }
            } else {
                break;
            }
        }
        let node = &tree.nodes[cur as usize];
        if node.kind != KIND_ACTION {
            return TraceOutcome::MissingPrefix;
        }
        let a_start = node.actions_start as usize;
        let cs = node.children_start as usize;
        let mut found = None;
        for a in 0..node.num_children as usize {
            if step_matches_action(step, tree.actions[a_start + a]) {
                found = Some(tree.children[cs + a]);
                break;
            }
        }
        match found {
            Some(ch) => cur = ch,
            None => return TraceOutcome::MissingPrefix,
        }
    }
    loop {
        let node = &tree.nodes[cur as usize];
        if node.kind == KIND_CHANCE {
            let cs = node.children_start as usize;
            let mut next = None;
            for c in 0..node.num_children as usize {
                let ch = tree.children[cs + c];
                if ch != SENTINEL {
                    next = Some(ch);
                    break;
                }
            }
            match next {
                Some(ch) => cur = ch,
                None => return TraceOutcome::MissingPrefix,
            }
        } else {
            break;
        }
    }
    TraceOutcome::Found { node_idx: cur }
}

fn trace_steps_in_tree(tree: &crate::tree::Tree, steps: &[LineStep]) -> TraceOutcome {
    let prefix = &steps[..steps.len() - 1];
    let target = &steps[steps.len() - 1];
    let node_idx = match trace_prefix_in_tree(tree, prefix) {
        TraceOutcome::Found { node_idx } => node_idx,
        other => return other,
    };
    let node = &tree.nodes[node_idx as usize];
    if node.kind != KIND_ACTION {
        return TraceOutcome::MissingTarget;
    }
    let a_start = node.actions_start as usize;
    for a in 0..node.num_children as usize {
        if step_matches_action(target, tree.actions[a_start + a]) {
            return TraceOutcome::Found { node_idx };
        }
    }
    TraceOutcome::MissingTarget
}

/// Build a physically pruned `Spot` for `menu` and return `(spot, projected_lines)`.
pub fn build_pruned_spot(
    effective_cfg: &SpotConfig,
    target: SimplifyTarget,
    menu: &CandidateMenu,
    original_lines: &[LineOp],
    max_nodes: Option<usize>,
) -> Result<(Spot, Vec<LineOp>), String> {
    let board = parse_cards(&effective_cfg.board)?;
    let root_street = board.len().saturating_sub(3).min(2) as u8;
    let projected = project_lines_for_pruned(effective_cfg, target, menu, original_lines, root_street)?;
    let pruned_cfg = pruned_spot_config(effective_cfg, target, menu, root_street);
    let spot = Spot::new_with_lines(pruned_cfg, &projected, max_nodes)?;
    Ok((spot, projected))
}

/// Audit a physically pruned `Spot` against the Full `Spot` and its semantic `menu_masks`.
///
/// Verifies:
/// 1. Every reachable opponent action node has the EXACT same action list as Full.
/// 2. Every reachable target action node has the EXACT actions permitted by `menu_masks`.
/// 3. No Edit Lines deleted action was resurrected, and no legal all-in/raise/probe disappeared.
pub fn audit_pruned_tree(
    full_spot: &Spot,
    pruned_spot: &Spot,
    target: SimplifyTarget,
    menu_masks: &[u64],
) -> Result<(), String> {
    let target_u8 = target.index() as u8;
    let mut stack: Vec<(u32, u32)> = vec![(0, 0)];

    while let Some((fi, pi)) = stack.pop() {
        let fn_node = &full_spot.tree.nodes[fi as usize];
        let pn_node = &pruned_spot.tree.nodes[pi as usize];
        if fn_node.kind != pn_node.kind || fn_node.street != pn_node.street {
            return Err(format!(
                "audit mismatch: full node {fi} (kind={}, st={}) vs pruned node {pi} (kind={}, st={})",
                fn_node.kind, fn_node.street, pn_node.kind, pn_node.street
            ));
        }
        match fn_node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {}
            KIND_CHANCE => {
                // Verify one representative card child (tree shape is identical across cards).
                let fcs = fn_node.children_start as usize;
                let pcs = pn_node.children_start as usize;
                for c in 0..fn_node.num_children as usize {
                    let fc = full_spot.tree.children[fcs + c];
                    let pc = pruned_spot.tree.children[pcs + c];
                    if (fc == SENTINEL) != (pc == SENTINEL) {
                        return Err(format!(
                            "audit mismatch: chance slot {c} sentinel differs at full {fi} vs pruned {pi}"
                        ));
                    }
                    if fc != SENTINEL {
                        stack.push((fc, pc));
                        break;
                    }
                }
            }
            KIND_ACTION => {
                if fn_node.player != pn_node.player {
                    return Err(format!(
                        "audit mismatch: player differs at full {fi} vs pruned {pi}"
                    ));
                }
                let mask = menu_masks[fi as usize];
                let fa_start = fn_node.actions_start as usize;
                let pa_start = pn_node.actions_start as usize;
                let fcs = fn_node.children_start as usize;
                let pcs = pn_node.children_start as usize;

                let mut expected: Vec<(u32, Action)> = Vec::new();
                for a in 0..fn_node.num_children as usize {
                    if ((mask >> a) & 1) != 0 {
                        expected.push((
                            full_spot.tree.children[fcs + a],
                            full_spot.tree.actions[fa_start + a],
                        ));
                    }
                }

                let p_na = pn_node.num_children as usize;
                if p_na != expected.len() {
                    return Err(format!(
                        "audit mismatch at full {fi} (player={}, target={}): expected {} actions, pruned has {p_na}",
                        fn_node.player, target_u8, expected.len()
                    ));
                }

                for (a, &(f_child, f_act)) in expected.iter().enumerate() {
                    let p_act = pruned_spot.tree.actions[pa_start + a];
                    if !actions_equiv(f_act, p_act) {
                        return Err(format!(
                            "audit mismatch at full {fi} slot {a}: expected {f_act:?}, pruned has {p_act:?}"
                        ));
                    }
                    let p_child = pruned_spot.tree.children[pcs + a];
                    stack.push((f_child, p_child));
                }
            }
            _ => {}
        }
    }

    Ok(())
}

fn actions_equiv(a: Action, b: Action) -> bool {
    match (a, b) {
        (Action::Fold, Action::Fold) | (Action::Check, Action::Check) => true,
        (Action::Call(x), Action::Call(y))
        | (Action::Bet(x), Action::Bet(y))
        | (Action::Raise(x), Action::Raise(y)) => (x - y).abs() < 1e-5,
        _ => false,
    }
}

/// Validate and normalize non-negative board weights summing to a positive finite value.
/// Returns normalized probabilities `p[b] = w[b] / sum(w)`.
pub fn normalize_weights(raw_weights: &[f64]) -> Result<Vec<f64>, String> {
    if raw_weights.is_empty() {
        return Err("weight list is empty".to_string());
    }
    let mut sum = 0.0f64;
    for (i, &w) in raw_weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(format!("invalid weight at board {i}: {w} (must be finite and >= 0)"));
        }
        sum += w;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err("sum of board weights must be positive and finite".to_string());
    }
    Ok(raw_weights.iter().map(|&w| w / sum).collect())
}

/// Compute global weighted scores `sum_b p[b] * scores[b][m]`.
/// Refuses missing/mismatched boards or non-finite values (never silently renormalizes).
pub fn aggregate_weighted_scores(
    norm_weights: &[f64],
    per_board_scores: &[Vec<f64>],
    num_menus: usize,
) -> Result<Vec<f64>, String> {
    if per_board_scores.len() != norm_weights.len() {
        return Err(format!(
            "cannot aggregate: got {} boards of scores, expected {}",
            per_board_scores.len(),
            norm_weights.len()
        ));
    }
    let mut totals = vec![0.0f64; num_menus];
    for (b, row) in per_board_scores.iter().enumerate() {
        if row.len() != num_menus {
            return Err(format!(
                "board {b} has {} menu scores, expected {num_menus}",
                row.len()
            ));
        }
        let p = norm_weights[b];
        if p == 0.0 {
            continue;
        }
        for (m, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!("non-finite score at board {b} menu {m}: {val}"));
            }
            totals[m] += p * val;
        }
    }
    Ok(totals)
}

/// Select the top `k` menu indices sorted by descending score (unrounded `f64`),
/// breaking exact ties by ascending stable menu ID.
pub fn pick_top_k_indices(scores: &[f64], menus: &[CandidateMenu], k: usize) -> Vec<usize> {
    assert_eq!(scores.len(), menus.len());
    let mut idxs: Vec<usize> = (0..scores.len()).collect();
    idxs.sort_by(|&a, &b| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| menus[a].sort_key.cmp(&menus[b].sort_key))
            .then_with(|| menus[a].id.cmp(&menus[b].id))
    });
    idxs.truncate(k.min(idxs.len()));
    idxs
}

/// Select the unique winning candidate index from `scores` (unrounded `f64`),
/// breaking exact ties by ascending stable menu ID.
pub fn pick_winner_index(scores: &[f64], menus: &[CandidateMenu]) -> Option<usize> {
    pick_top_k_indices(scores, menus, 1).into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cfr::Solver,
        game::SpotConfig,
        tree::{parse_sizes, LineOp, LineRemovalMeta, LineStep, StreetSizing, TreeConfig},
    };
    use std::sync::Arc;

    fn make_ref_config(board: &str) -> SpotConfig {
        SpotConfig {
            board: board.to_string(),
            range_oop: "AA,KK,QQ,AKs,AQs,KQs,JTs".to_string(),
            range_ip: "AA,KK,QQ,JJ,AQs,AJs,KQs,T9s".to_string(),
            tree: TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
                starting_pot: 20.0,
                effective_stack: 60.0,
                rake_pct: 0.0,
                rake_cap: 0.0,
                oop: [
                    StreetSizing {
                        bet: parse_sizes("33 75").unwrap(),
                        raise: parse_sizes("60").unwrap(),
                        donk: vec![],
                    },
                    StreetSizing {
                        bet: parse_sizes("50 75 150").unwrap(),
                        raise: parse_sizes("60").unwrap(),
                        donk: vec![],
                    },
                    StreetSizing {
                        bet: parse_sizes("50 75 100 150").unwrap(),
                        raise: parse_sizes("60").unwrap(),
                        donk: vec![],
                    },
                ],
                ip: [
                    StreetSizing {
                        bet: parse_sizes("33 75").unwrap(),
                        raise: parse_sizes("60").unwrap(),
                        donk: vec![],
                    },
                    StreetSizing {
                        bet: parse_sizes("50 75 150").unwrap(),
                        raise: parse_sizes("60").unwrap(),
                        donk: vec![],
                    },
                    StreetSizing {
                        bet: parse_sizes("50 75 100 150").unwrap(),
                        raise: parse_sizes("60").unwrap(),
                        donk: vec![],
                    },
                ],
                allin_threshold: 0.85,
                add_allin: true,
                max_raises: 1,
                carry_aggressor_through_checks: Some(false),
                icm: None,
            },
        }
    }

    #[test]
    fn default_enumeration_yields_36_menus() {
        let spot_cfg = make_ref_config("Ad8c3s");
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 2],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let (menus, eff_keep) = enumerate_menus(&spot_cfg, &s_cfg, 0, [true, true, true]);
        assert_eq!(eff_keep, [1, 1, 2]);
        assert_eq!(menus.len(), 2 * 3 * 6);
        // Verify deterministic ordering and unique IDs
        let ids: HashSet<_> = menus.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids.len(), 36);
        assert_eq!(menus[0].display, "F33_T50_R50+75");
        assert_eq!(menus[35].display, "F75_T150_R100+150");
    }

    #[test]
    fn inactive_street_and_empty_bets_collapse() {
        let mut spot_cfg = make_ref_config("Ad8c3s");
        spot_cfg.tree.ip[1].bet.clear(); // Turn has only all-in (via add_allin)
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 2],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let (menus, eff_keep) = enumerate_menus(&spot_cfg, &s_cfg, 0, [true, true, true]);
        assert_eq!(eff_keep, [1, 0, 2]);
        assert_eq!(menus.len(), 2 * 1 * 6);

        // Single-menu shortcut when keep >= available
        let mut single_cfg = s_cfg.clone();
        single_cfg.keep = [5, 5, 5];
        let (single, _) = enumerate_menus(&spot_cfg, &single_cfg, 0, [true, true, true]);
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn unmasked_rbr_matches_br_and_restricted_never_exceeds_full() {
        let cfg = make_ref_config("AcKd7s5h2c");
        let spot = Arc::new(Spot::new(cfg.clone()).unwrap());
        let mut solver = Solver::new(spot.clone());
        for _ in 0..10 {
            solver.iterate();
        }
        let full_masks: Vec<u64> = spot
            .tree
            .nodes
            .iter()
            .map(|n| {
                if n.kind == KIND_ACTION {
                    (1u64 << n.num_children) - 1
                } else {
                    0
                }
            })
            .collect();

        for p in [0usize, 1usize] {
            let br_cfv = solver.traverse_br(0, p, &spot.weights[1 - p], Default::default());
            let denom = solver.pair_weight_sum();
            let br_ev: f64 = spot.weights[p]
                .iter()
                .zip(br_cfv.iter())
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom;
            let rbr_full = solver.rbr_ev(p, &full_masks);
            assert!(
                (br_ev - rbr_full).abs() < 1e-6,
                "player {p}: full RBR {rbr_full} != BR {br_ev}"
            );

            let target = if p == 0 {
                SimplifyTarget::Oop
            } else {
                SimplifyTarget::Ip
            };
            let s_cfg = SimplifyConfig {
                target,
                keep: [1, 1, 2],
                allow_temp_add_allin: false,
                allow_temp_no_donk: false,
            };
            let (menus, _) = enumerate_menus(&cfg, &s_cfg, 2, active_bet_streets(&spot, target));
            for m in &menus {
                let masks = build_menu_masks(&spot, target, m).unwrap();
                let rbr_m = solver.rbr_ev(p, &masks);
                assert!(
                    rbr_m <= br_ev + 1e-6,
                    "player {p} menu {}: restricted RBR {rbr_m} > full BR {br_ev}",
                    m.display
                );
            }
        }
    }

    #[test]
    fn pruned_tree_audit_and_opponent_unchanged_for_both_sides() {
        let cfg = make_ref_config("AcKd7s5h");
        let full_spot = Spot::new(cfg.clone()).unwrap();
        for target in [SimplifyTarget::Oop, SimplifyTarget::Ip] {
            let s_cfg = SimplifyConfig {
                target,
                keep: [1, 1, 2],
                allow_temp_add_allin: false,
                allow_temp_no_donk: false,
            };
            let active = active_bet_streets(&full_spot, target);
            let (menus, _) = enumerate_menus(&cfg, &s_cfg, 1, active);
            assert!(menus.len() > 1);
            let m = &menus[0];
            let masks = build_menu_masks(&full_spot, target, m).unwrap();
            let (pruned, projected) = build_pruned_spot(&cfg, target, m, &[], None).unwrap();
            assert!(projected.is_empty());
            audit_pruned_tree(&full_spot, &pruned, target, &masks).unwrap();
        }
    }

    #[test]
    fn edit_lines_projection_drops_pruned_and_keeps_surviving() {
        let cfg = make_ref_config("AcKd7s5h2c");
        // River pot=20, 50%=10, 75%=15, 100%=20, 150%=30
        let lines = vec![
            LineOp::RemoveChecked {
                steps: vec![LineStep::Bet(30.0)], // removed when menu keeps 50+75
                meta: LineRemovalMeta {
                    root_street: 2,
                    target_street: 2,
                    player: 0,
                    action_kind: "bet".to_string(),
                    pot_pct: Some(150.0),
                    all_in: false,
                    is_donk: false,
                },
            },
            LineOp::RemoveChecked {
                steps: vec![LineStep::Bet(10.0)], // survives when menu keeps 50+75
                meta: LineRemovalMeta {
                    root_street: 2,
                    target_street: 2,
                    player: 0,
                    action_kind: "bet".to_string(),
                    pot_pct: Some(50.0),
                    all_in: false,
                    is_donk: false,
                },
            },
        ];
        let menu = CandidateMenu::from_bets(
            [vec![], vec![], vec![50.0, 75.0]],
            2,
            [false, false, true],
        );
        let projected =
            project_lines_for_pruned(&cfg, SimplifyTarget::Oop, &menu, &lines, 2).unwrap();
        assert_eq!(projected.len(), 1);
        assert!(matches!(&projected[0], LineOp::RemoveChecked { steps, .. } if steps == &[LineStep::Bet(10.0)]));
        let (pruned, _) = build_pruned_spot(&cfg, SimplifyTarget::Oop, &menu, &lines, None).unwrap();
        // Verify root OOP does NOT have Bet(10.0) (resurrected Edit Lines removal) or Bet(30.0)
        let root = &pruned.tree.nodes[0];
        let acts: Vec<Action> = (0..root.num_children as usize)
            .map(|i| pruned.tree.actions[root.actions_start as usize + i])
            .collect();
        assert!(acts.iter().any(|a| matches!(a, Action::Check)));
        assert!(acts.iter().any(|a| matches!(a, Action::Bet(x) if (*x - 15.0).abs() < 1e-5)));
        assert!(acts.iter().any(|a| matches!(a, Action::Bet(x) if (*x - 60.0).abs() < 1e-5))); // all-in kept
        assert!(!acts.iter().any(|a| matches!(a, Action::Bet(x) if (*x - 10.0).abs() < 1e-5)));
        assert!(!acts.iter().any(|a| matches!(a, Action::Bet(x) if (*x - 30.0).abs() < 1e-5)));
    }

    #[test]
    fn weighted_subset_aggregates_globally_not_by_board_vote() {
        let menus = vec![
            CandidateMenu::from_bets([vec![33.0], vec![50.0], vec![50.0, 75.0]], 0, [true; 3]),
            CandidateMenu::from_bets([vec![75.0], vec![50.0], vec![50.0, 75.0]], 0, [true; 3]),
        ];
        // Board 0 prefers menu 0 slightly (weight 0.2), Board 1 prefers menu 1 strongly (weight 0.8).
        let weights = normalize_weights(&[2.0, 8.0]).unwrap();
        let scores = vec![vec![10.1, 10.0], vec![9.0, 10.0]];
        let global = aggregate_weighted_scores(&weights, &scores, 2).unwrap();
        assert!((global[0] - 9.22).abs() < 1e-9);
        assert!((global[1] - 10.0).abs() < 1e-9);
        assert_eq!(pick_winner_index(&global, &menus), Some(1));
        // Zero-weight board does not affect selection
        let weights_z = normalize_weights(&[2.0, 0.0]).unwrap();
        let global_z = aggregate_weighted_scores(&weights_z, &scores, 2).unwrap();
        assert_eq!(pick_winner_index(&global_z, &menus), Some(0));
        // Invalid weights rejected
        assert!(normalize_weights(&[0.0, 0.0]).is_err());
        assert!(normalize_weights(&[-1.0, 2.0]).is_err());
        assert!(normalize_weights(&[f64::NAN, 1.0]).is_err());
    }

    #[test]
    fn preflight_flags_rake_icm_donk_allin_without_mutating() {
        let mut cfg = make_ref_config("Ad8c3s");
        cfg.tree.rake_pct = 0.05;
        cfg.tree.rake_cap = 50.0;
        cfg.tree.add_allin = false;
        cfg.tree.oop[1].donk = parse_sizes("33").unwrap();
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 2],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let rep = preflight_simplify(&cfg, &[], &s_cfg, Algorithm::Dcfr, false, false, false, 0.5, None);
        assert!(!rep.ok);
        // Valid positive rake is NOW ALLOWED in V2.
        assert!(!rep.issues.iter().any(|i| i.kind == "rake"));
        assert_eq!(rep.rake_pct, 0.05);
        assert_eq!(rep.rake_cap, 50.0);
        assert!(rep.issues.iter().any(|i| i.kind == "add_allin_off" && i.overridable));
        assert!(rep.issues.iter().any(|i| i.kind == "donk_enabled" && i.overridable));
        assert!(!cfg.tree.add_allin);
        assert!(!cfg.tree.oop[1].donk.is_empty());
    }

    #[test]
    fn raked_preflight_allows_valid_rake_and_rejects_invalid_rake() {
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 2],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        for (pct, cap) in [(0.0, 0.0), (0.05, 50.0), (0.05, 0.0), (0.0, 50.0)] {
            let mut cfg = make_ref_config("Ad8c3s");
            cfg.tree.rake_pct = pct;
            cfg.tree.rake_cap = cap;
            let rep = preflight_simplify(&cfg, &[], &s_cfg, Algorithm::Dcfr, false, false, false, 0.5, None);
            assert!(rep.ok, "valid rake ({pct}, {cap}) rejected: {:?}", rep.issues);
            assert_eq!(rep.rake_pct, pct);
            assert_eq!(rep.rake_cap, cap);
        }
        for (pct, cap) in [(-0.05, 0.0), (1.0, 0.0), (5.0, 50.0), (f64::NAN, 0.0), (0.05, -1.0)] {
            let mut cfg = make_ref_config("Ad8c3s");
            cfg.tree.rake_pct = pct;
            cfg.tree.rake_cap = cap;
            let rep = preflight_simplify(&cfg, &[], &s_cfg, Algorithm::Dcfr, false, false, false, 0.5, None);
            assert!(!rep.ok, "invalid rake ({pct}, {cap}) should be rejected");
            assert!(rep.issues.iter().any(|i| i.kind == "rake" && !i.overridable));
        }
    }

    #[test]
    fn raked_tiny_river_payoffs_and_rbr_match_independent_calculation() {
        let cases = [
            (0.0, 0.0, false),
            (0.05, 50.0, true),
            (0.05, 1.0, true),
            (0.05, 0.0, true),
            (0.0, 50.0, false),
        ];
        for (rake_pct, rake_cap, expect_general_sum) in cases {
            let mut cfg = make_ref_config("AcKd7s5h2c");
            cfg.tree.rake_pct = rake_pct;
            cfg.tree.rake_cap = rake_cap;
            cfg.tree.oop[2].bet = parse_sizes("50 100").unwrap();
            cfg.tree.ip[2].bet = parse_sizes("50 100").unwrap();
            let full_spot = Arc::new(Spot::new(cfg.clone()).unwrap());
            assert_eq!(full_spot.tree.config.general_sum(), expect_general_sum);

            // Verify hand-calculated showdown payoff for check-check (pot=20) vs bet50-call (pot=40).
            let check_rake = if rake_cap > 0.0 {
                (20.0 * rake_pct).min(rake_cap)
            } else {
                20.0 * rake_pct
            };
            let b50_rake = if rake_cap > 0.0 {
                (40.0 * rake_pct).min(rake_cap)
            } else {
                40.0 * rake_pct
            };
            let root = &full_spot.tree.nodes[0];
            let a_start = root.actions_start as usize;
            let cs = root.children_start as usize;
            let mut check_sd = None;
            let mut b50_sd = None;
            for a in 0..root.num_children as usize {
                match full_spot.tree.actions[a_start + a] {
                    Action::Check => {
                        let ip_node = &full_spot.tree.nodes[full_spot.tree.children[cs + a] as usize];
                        let ip_cs = ip_node.children_start as usize;
                        let ip_as = ip_node.actions_start as usize;
                        for ia in 0..ip_node.num_children as usize {
                            if matches!(full_spot.tree.actions[ip_as + ia], Action::Check) {
                                check_sd = Some(&full_spot.tree.nodes[full_spot.tree.children[ip_cs + ia] as usize]);
                            }
                        }
                    }
                    Action::Bet(amt) if (amt - 10.0).abs() < 1e-5 => {
                        let ip_node = &full_spot.tree.nodes[full_spot.tree.children[cs + a] as usize];
                        let ip_cs = ip_node.children_start as usize;
                        let ip_as = ip_node.actions_start as usize;
                        for ia in 0..ip_node.num_children as usize {
                            if matches!(full_spot.tree.actions[ip_as + ia], Action::Call(_)) {
                                b50_sd = Some(&full_spot.tree.nodes[full_spot.tree.children[ip_cs + ia] as usize]);
                            }
                        }
                    }
                    _ => {}
                }
            }
            let c_node = check_sd.expect("check-check showdown");
            let b_node = b50_sd.expect("bet50-call showdown");
            assert!((c_node.t_win - (10.0 - check_rake)).abs() < 1e-6);
            assert!((c_node.t_lose - (-10.0)).abs() < 1e-6);
            assert!((b_node.t_win - (20.0 - b50_rake)).abs() < 1e-6);
            assert!((b_node.t_lose - (-20.0)).abs() < 1e-6);

            let mut solver = Solver::new(full_spot.clone());
            for _ in 0..10 {
                solver.iterate();
            }
            let diag = solver.root_eval_diagnostics(1);
            if expect_general_sum {
                assert!(diag.zero_sum_bounds.is_none(), "raked game must NEVER emit zero_sum_bounds");
                assert!((diag.exploit_chips - (diag.gain_self + diag.gain_opp) / 2.0).abs() < 1e-9);
            } else {
                assert!(diag.zero_sum_bounds.is_some(), "zero-rake game must emit zero_sum_bounds");
            }

            // Pruned tree preserves exact rake config through build and save/load.
            let menu = CandidateMenu::from_bets([vec![], vec![], vec![50.0]], 2, [false, false, true]);
            let (pruned, _) = build_pruned_spot(&cfg, SimplifyTarget::Ip, &menu, &[], None).unwrap();
            assert_eq!(pruned.config.tree.rake_pct, rake_pct);
            assert_eq!(pruned.config.tree.rake_cap, rake_cap);
            let masks = build_menu_masks(&full_spot, SimplifyTarget::Ip, &menu).unwrap();
            audit_pruned_tree(&full_spot, &pruned, SimplifyTarget::Ip, &masks).unwrap();
            let rbr = solver.rbr_ev(1, &masks);
            assert!(rbr <= diag.br_ev_self + 1e-6);
        }
    }

    #[test]
    fn pruned_spot_save_load_and_resolve_roundtrip() {
        let cfg = make_ref_config("AcKd7s5h2c");
        let menu = CandidateMenu::from_bets([vec![], vec![], vec![50.0, 75.0]], 2, [false, false, true]);
        let (pruned, _) = build_pruned_spot(&cfg, SimplifyTarget::Ip, &menu, &[], None).unwrap();
        let mut solver = Solver::new(Arc::new(pruned));
        solver.positions = Some(["UTG".to_string(), "BTN".to_string()]);
        for _ in 0..5 {
            solver.iterate();
        }
        let path = std::env::temp_dir().join(format!("gtopen-simplify-rt-{}.gto", std::process::id()));
        solver.save(path.to_str().unwrap()).unwrap();
        let mut loaded = Solver::load(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded.positions, Some(["UTG".to_string(), "BTN".to_string()]));
        assert_eq!(loaded.iteration, 5);
        assert_eq!(loaded.spot.config.tree.ip[2].bet, parse_sizes("50 75").unwrap());
        assert_eq!(loaded.spot.config.tree.oop[2].bet, parse_sizes("50 75 100 150").unwrap());
        loaded.iterate();
        assert_eq!(loaded.iteration, 6);
    }

    #[test]
    fn close_bet_sizes_33_331_and_33_332_preserved_without_collision() {
        let mut cfg = make_ref_config("AcKd7s5h2c");
        cfg.tree.ip[2].bet = parse_sizes("33.332 33.331 33.331").unwrap();
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 1],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let (menus, eff_keep) = enumerate_menus(&cfg, &s_cfg, 2, [false, false, true]);
        assert_eq!(eff_keep, [0, 0, 1]);
        assert_eq!(menus.len(), 2, "expected 2 distinct menus for 33.331 vs 33.332, got {:?}", menus);
        assert_ne!(menus[0].id, menus[1].id);
        assert_ne!(menus[0].sort_key, menus[1].sort_key);
        assert_ne!(menus[0].display, menus[1].display);
        assert_eq!(menus[0].street_sizes_pct()[2], vec![33.331]);
        assert_eq!(menus[1].street_sizes_pct()[2], vec![33.332]);

        // Reordered input yields identical canonical menus.
        cfg.tree.ip[2].bet = parse_sizes("33.331 33.332").unwrap();
        let (menus_reordered, _) = enumerate_menus(&cfg, &s_cfg, 2, [false, false, true]);
        assert_eq!(menus, menus_reordered);
    }

    #[test]
    fn preflight_edit_lines_checks_beyond_36_menus() {
        let mut cfg = make_ref_config("Ad8c3s");
        // 3 * 4 * C(4,2) = 72 menus (> 36).
        // Index >= 36 starts at Flop 75 (Flop 25 = 0..24, Flop 50 = 24..48, Flop 75 = 48..72).
        cfg.tree.oop[0].bet = parse_sizes("25 50 75").unwrap();
        cfg.tree.oop[1].bet = parse_sizes("33 50 75 100").unwrap();
        cfg.tree.oop[2].bet = parse_sizes("33 50 75 100").unwrap();
        cfg.tree.add_allin = false;
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Oop,
            keep: [1, 1, 2],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let (menus, _) = enumerate_menus(&cfg, &s_cfg, 0, [true, true, true]);
        assert_eq!(menus.len(), 72);
        assert!(menus[48].display.starts_with("F75_"));

        // Pot = 20, OOP Flop bet 75% = 15.0. Removing Check + Bet(15.0) empties root under F75_*
        // while leaving F25_* and F50_* intact (since Bet(15.0) does not exist there).
        let lines = vec![
            LineOp::RemoveChecked {
                steps: vec![LineStep::Check],
                meta: LineRemovalMeta {
                    root_street: 0,
                    target_street: 0,
                    player: 0,
                    action_kind: "check".to_string(),
                    pot_pct: None,
                    all_in: false,
                    is_donk: false,
                },
            },
            LineOp::RemoveChecked {
                steps: vec![LineStep::Bet(15.0)],
                meta: LineRemovalMeta {
                    root_street: 0,
                    target_street: 0,
                    player: 0,
                    action_kind: "bet".to_string(),
                    pot_pct: Some(75.0),
                    all_in: false,
                    is_donk: false,
                },
            },
        ];
        // Allow temp add_allin = false so only F75_* has Check + Bet(15.0) = all actions.
        let mut s_cfg_check = s_cfg.clone();
        s_cfg_check.allow_temp_add_allin = false;
        let eff_cfg = derive_effective_config(&cfg, &s_cfg_check, 0);
        let full_spot = Spot::new(eff_cfg).unwrap();
        let rep = preflight_simplify(
            &cfg,
            &lines,
            &s_cfg_check,
            Algorithm::Dcfr,
            false,
            false,
            false,
            0.5,
            Some(&full_spot),
        );
        let conflict = rep
            .issues
            .iter()
            .find(|i| i.kind == "line_conflict")
            .expect("expected line_conflict beyond menu index 36");
        assert!(
            conflict.message.contains("Ad8c3s"),
            "conflict should name board: {}",
            conflict.message
        );
        assert!(
            conflict.path.as_deref().unwrap_or("").starts_with("F75_"),
            "conflict should point to F75_* menu: {:?}",
            conflict
        );

        // Removing only Bet(15.0) (keeping Check) is NOT a conflict on F75_*, and naturally vanishes on F25_*/F50_*.
        let benign = vec![lines[1].clone()];
        let rep_ok = preflight_simplify(
            &cfg,
            &benign,
            &s_cfg_check,
            Algorithm::Dcfr,
            false,
            false,
            false,
            0.5,
            Some(&full_spot),
        );
        assert!(
            !rep_ok.issues.iter().any(|i| i.kind == "line_conflict"),
            "benign pruned edit should not be flagged: {:?}",
            rep_ok.issues
        );
    }

    #[test]
    fn preflight_rejects_unsupported_bet_types_without_dropping() {
        let mut cfg = make_ref_config("Ad8c3s");
        cfg.tree.ip[0].bet.push(BetSize::PrevMult(2.5));
        cfg.tree.ip[0].raise = vec![BetSize::PrevMult(2.5)]; // raises allow PrevMult
        let s_cfg = SimplifyConfig {
            target: SimplifyTarget::Ip,
            keep: [1, 1, 2],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let rep = preflight_simplify(&cfg, &[], &s_cfg, Algorithm::Dcfr, false, false, false, 0.5, None);
        assert!(!rep.ok);
        let bad = rep
            .issues
            .iter()
            .find(|i| i.kind == "invalid_bet_size" && !i.overridable)
            .expect("expected blocking invalid_bet_size issue");
        assert!(
            bad.path.as_deref().unwrap_or("").contains("IP")
                && bad.path.as_deref().unwrap_or("").contains("Flop"),
            "unexpected issue path: {:?}",
            bad
        );
    }

    #[test]
    fn street_bet_status_distinguishes_allin_only_and_no_bet() {
        let mut cfg = make_ref_config("AcKd7s5h2c");
        // Stack = 60, pot = 20, add_allin = true, allin_threshold = 0.85 (allin >= 51).
        // River bet = 300% (60 chips) -> only all-in exists on river.
        cfg.tree.ip[2].bet = parse_sizes("300").unwrap();
        let spot = Spot::new(cfg.clone()).unwrap();
        let status = street_bet_status(&spot, SimplifyTarget::Ip);
        assert_eq!(status[0], StreetBetStatus::NoBetOpportunity);
        assert_eq!(status[1], StreetBetStatus::NoBetOpportunity);
        assert_eq!(status[2], StreetBetStatus::AllInOnly);
    }

    #[test]
    fn independent_bruteforce_rbr_matches_solver_for_zero_and_raked_modes() {
        // Standalone recursive evaluator: does NOT call rbr_ev, traverse_br_masked, or build_menu_masks.
        fn standalone_rbr_cfv(
            solver: &Solver,
            node_idx: u32,
            target_p: usize,
            opp_reach: &[f64],
            allowed_bet_amt: Option<f64>,
            rake_pct: f64,
            rake_cap: f64,
        ) -> Vec<f64> {
            let spot = &*solver.spot;
            let node = &spot.tree.nodes[node_idx as usize];
            let nh_p = spot.hands[target_p].len();
            let nh_o = spot.hands[1 - target_p].len();
            let mut out = vec![0.0f64; nh_p];
            match node.kind {
                KIND_TERM_FOLD => {
                    let put_loser = if node.player as usize == target_p {
                        node.put[target_p]
                    } else {
                        node.put[1 - target_p]
                    };
                    let pot = 2.0 * put_loser;
                    let rake = if rake_cap > 0.0 {
                        (pot * rake_pct).min(rake_cap)
                    } else {
                        pot * rake_pct
                    };
                    let payoff = if node.player as usize == target_p {
                        -put_loser
                    } else {
                        put_loser - rake
                    };
                    for i in 0..nh_p {
                        let mi = spot.hands[target_p][i].mask;
                        let mut s = 0.0;
                        for j in 0..nh_o {
                            if (mi & spot.hands[1 - target_p][j].mask) == 0 {
                                s += opp_reach[j] * payoff;
                            }
                        }
                        out[i] = s;
                    }
                }
                KIND_TERM_SHOWDOWN => {
                    let put_each = node.put[0];
                    let pot = 2.0 * put_each;
                    let rake = if rake_cap > 0.0 {
                        (pot * rake_pct).min(rake_cap)
                    } else {
                        pot * rake_pct
                    };
                    let river_eval = spot.river.get(&Default::default());
                    let mut rank_p = vec![0u32; nh_p];
                    let mut rank_o = vec![0u32; nh_o];
                    for &(st, idx) in &river_eval.sorted[target_p] {
                        rank_p[idx as usize] = st;
                    }
                    for &(st, idx) in &river_eval.sorted[1 - target_p] {
                        rank_o[idx as usize] = st;
                    }
                    for i in 0..nh_p {
                        let hi = &spot.hands[target_p][i];
                        let ri = rank_p[i];
                        let mut s = 0.0;
                        for j in 0..nh_o {
                            let hj = &spot.hands[1 - target_p][j];
                            if (hi.mask & hj.mask) != 0 {
                                continue;
                            }
                            let rj = rank_o[j];
                            let pay = if ri > rj {
                                put_each - rake
                            } else if ri < rj {
                                -put_each
                            } else {
                                -rake / 2.0
                            };
                            s += opp_reach[j] * pay;
                        }
                        out[i] = s;
                    }
                }
                KIND_ACTION => {
                    let na = node.num_children as usize;
                    let a_start = node.actions_start as usize;
                    let cs = node.children_start as usize;
                    if node.player as usize == target_p {
                        let mut first = true;
                        for a in 0..na {
                            let act = spot.tree.actions[a_start + a];
                            let allowed = match act {
                                Action::Bet(amt) => {
                                    let is_allin = amt >= spot.tree.config.effective_stack - 1e-6;
                                    is_allin
                                        || allowed_bet_amt
                                            .is_none_or(|t| (amt - t).abs() < 1e-5)
                                }
                                _ => true,
                            };
                            if !allowed {
                                continue;
                            }
                            let vals = standalone_rbr_cfv(
                                solver,
                                spot.tree.children[cs + a],
                                target_p,
                                opp_reach,
                                allowed_bet_amt,
                                rake_pct,
                                rake_cap,
                            );
                            if first {
                                out = vals;
                                first = false;
                            } else {
                                for i in 0..nh_p {
                                    if vals[i] > out[i] {
                                        out[i] = vals[i];
                                    }
                                }
                            }
                        }
                    } else {
                        let mut sigma = vec![0.0f32; na * nh_o];
                        solver.average_strategy_view(node_idx, node, &mut sigma, false);
                        for a in 0..na {
                            let mut next_reach = vec![0.0f64; nh_o];
                            for j in 0..nh_o {
                                next_reach[j] = opp_reach[j] * sigma[a * nh_o + j] as f64;
                            }
                            let vals = standalone_rbr_cfv(
                                solver,
                                spot.tree.children[cs + a],
                                target_p,
                                &next_reach,
                                allowed_bet_amt,
                                rake_pct,
                                rake_cap,
                            );
                            for i in 0..nh_p {
                                out[i] += vals[i];
                            }
                        }
                    }
                }
                _ => unreachable!("tiny river has no chance nodes"),
            }
            out
        }

        for (rake_pct, rake_cap) in [(0.0, 0.0), (0.05, 1.0), (0.05, 0.0)] {
            let mut cfg = make_ref_config("AcKd7s5h2c");
            cfg.tree.rake_pct = rake_pct;
            cfg.tree.rake_cap = rake_cap;
            cfg.tree.oop[2].bet = parse_sizes("50 100").unwrap();
            cfg.tree.ip[2].bet = parse_sizes("50 100").unwrap();
            let spot = Arc::new(Spot::new(cfg).unwrap());
            let mut solver = Solver::new(spot.clone());
            for _ in 0..12 {
                solver.iterate();
            }
            for target in [SimplifyTarget::Oop, SimplifyTarget::Ip] {
                let p = target.index();
                let opp_w: Vec<f64> = spot.weights[1 - p].iter().map(|&w| w as f64).collect();
                let mut denom = 0.0;
                for i in 0..spot.hands[p].len() {
                    for j in 0..spot.hands[1 - p].len() {
                        if (spot.hands[p][i].mask & spot.hands[1 - p][j].mask) == 0 {
                            denom += spot.weights[p][i] as f64 * spot.weights[1 - p][j] as f64;
                        }
                    }
                }
                let menu = CandidateMenu::from_bets([vec![], vec![], vec![50.0]], 2, [false, false, true]);
                let masks = build_menu_masks(&spot, target, &menu).unwrap();
                let prod_rbr = solver.rbr_ev(p, &masks);
                let cfv = standalone_rbr_cfv(&solver, 0, p, &opp_w, Some(10.0), rake_pct, rake_cap);
                let indep_rbr: f64 = spot.weights[p]
                    .iter()
                    .zip(cfv.iter())
                    .map(|(&w, &v)| w as f64 * v)
                    .sum::<f64>()
                    / denom;
                assert!(
                    (prod_rbr - indep_rbr).abs() < 1e-4,
                    "rake=({rake_pct},{rake_cap}) target={}: prod={prod_rbr:.6} indep={indep_rbr:.6}",
                    target.label()
                );
            }
        }
    }
}
