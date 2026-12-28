//! Game tree construction from the spot configuration (board, ranges, sizes).
//!
//! Streets are indexed 0 = flop, 1 = turn, 2 = river. Players: 0 = OOP, 1 = IP.
//! All chip amounts are tracked as f64 during construction.

use serde::{Deserialize, Serialize};

pub const OOP: u8 = 0;
pub const IP: u8 = 1;
pub const SENTINEL: u32 = u32::MAX;

/// A bet size specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BetSize {
    /// Percentage of the pot (e.g. 75.0 = 75% pot).
    PotPct(f64),
    /// Multiple of the opponent's bet (raises only), e.g. 3.0 = raise to 3x.
    PrevMult(f64),
    /// All-in.
    AllIn,
}

/// Parse a size list like "33 75" / "50, a" / "2.5x, 100".
pub fn parse_sizes(s: &str) -> Result<Vec<BetSize>, String> {
    let mut out = Vec::new();
    for tok in s.split([',', ' ', ';']) {
        let tok = tok.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        if tok == "a" || tok == "allin" || tok == "all-in" {
            out.push(BetSize::AllIn);
        } else if let Some(mult) = tok.strip_suffix('x') {
            let m: f64 = mult
                .parse()
                .map_err(|_| format!("invalid size token {tok:?}"))?;
            // f64::from_str accepts "nan"/"inf", and NaN passes every `<=`
            // comparison — admitted here it used to panic the amount sort
            // during tree build, so reject anything non-finite by name.
            if !m.is_finite() || m <= 1.0 {
                return Err(format!(
                    "raise multiple must be a finite number > 1: {tok:?}"
                ));
            }
            out.push(BetSize::PrevMult(m));
        } else {
            let p: f64 = tok
                .parse()
                .map_err(|_| format!("invalid size token {tok:?}"))?;
            if !p.is_finite() || p <= 0.0 {
                return Err(format!(
                    "bet size must be a positive finite number: {tok:?}"
                ));
            }
            out.push(BetSize::PotPct(p));
        }
    }
    Ok(out)
}

/// Bet sizing options for one player on one street.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreetSizing {
    #[serde(default)]
    pub bet: Vec<BetSize>,
    #[serde(default)]
    pub raise: Vec<BetSize>,
    /// OOP only: lead sizes when the opponent was the last street's aggressor.
    #[serde(default)]
    pub donk: Vec<BetSize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeConfig {
    /// Total chips in the pot at the root (both players' prior contributions).
    pub starting_pot: f64,
    /// Effective remaining stack behind for each player.
    pub effective_stack: f64,
    /// Rake percentage of the final pot (0.05 = 5%).
    #[serde(default)]
    pub rake_pct: f64,
    /// Rake cap in chips (0 = no cap).
    #[serde(default)]
    pub rake_cap: f64,
    /// Sizing per street for each player: [flop, turn, river].
    pub oop: [StreetSizing; 3],
    pub ip: [StreetSizing; 3],
    /// If a bet/raise commits more than this fraction of the player's total
    /// stack, it becomes all-in instead (the "all-in threshold"). 1.0
    /// disables the conversion except for exact overshoots.
    #[serde(default = "default_allin_threshold")]
    pub allin_threshold: f64,
    /// Always offer an all-in option in addition to configured sizes.
    #[serde(default)]
    pub add_allin: bool,
    /// Maximum number of raises per street (all-in always terminates anyway).
    #[serde(default = "default_max_raises")]
    pub max_raises: u8,
    /// Tree shape switch for save compatibility. Trees built before
    /// September 2026 carried the previous street's aggressor across a
    /// check-through street, so after e.g. flop bet/call + turn check/check
    /// OOP's river lead counted as a "donk" into an aggressor who no longer
    /// had the initiative — and vanished unless donk sizes were configured.
    /// New builds leave this unset and get `Some(false)`: a check-through
    /// street clears the initiative and OOP leads with its normal bet sizes.
    /// Saves from before the fix are loaded with `Some(true)` so their node
    /// numbering still matches the arenas on disk.
    #[serde(default)]
    pub carry_aggressor_through_checks: Option<bool>,
    /// Tournament payouts: terminals pay each player's ICM prize-equity
    /// change instead of chips (see `icm::postflop`). The tree is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icm: Option<crate::icm::postflop::PostflopIcm>,
    /// A side game of the table (`side_game`): `[w][p]` is what player p
    /// gains, in bb, when player w wins the pot (OOP first). Paid on top of
    /// the chips, never raked; a split pot pays nothing of it. Not with
    /// `icm`. The tree is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_gains: Option<crate::side_game::Gains>,
    /// The seven-deuce prize (`seven_deuce`), in bb: what a player gets for
    /// winning the pot alone with 7-2, and what the other one pays of it. On
    /// top of the chips, never raked. Not with `icm`. The tree is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seven_deuce: Option<crate::seven_deuce::SevenDeucePrize>,
}

fn default_allin_threshold() -> f64 {
    0.85
}
fn default_max_raises() -> u8 {
    10
}

impl TreeConfig {
    /// Only these EVs can be divided by the chip pot for equity realization.
    pub fn chip_ev(&self) -> bool {
        self.side_gains.is_none()
            && self.seven_deuce.is_none()
            && self.icm.as_ref().is_none_or(|icm| icm.winner_take_all())
    }

    /// Rake, ICM payoffs or a side game make the game general-sum:
    /// exploitability compares best responses with the players' actual values.
    pub fn general_sum(&self) -> bool {
        self.rake_pct > 0.0
            || self.icm.is_some()
            || self.side_gains.is_some()
            || self.seven_deuce.is_some()
    }
}

impl Default for TreeConfig {
    fn default() -> Self {
        TreeConfig {
            starting_pot: 60.0,
            effective_stack: 970.0,
            rake_pct: 0.0,
            rake_cap: 0.0,
            oop: Default::default(),
            ip: Default::default(),
            allin_threshold: default_allin_threshold(),
            add_allin: false,
            max_raises: default_max_raises(),
            carry_aggressor_through_checks: None,
            icm: None,
            side_gains: None,
            seven_deuce: None,
        }
    }
}

/// Player action at a decision node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "amount")]
pub enum Action {
    Fold,
    Check,
    /// Call, matching the opponent's street contribution.
    Call(f64),
    /// Bet to this street-total amount.
    Bet(f64),
    /// Raise to this street-total amount.
    Raise(f64),
}

impl Action {
    pub fn is_aggressive(&self) -> bool {
        matches!(self, Action::Bet(_) | Action::Raise(_))
    }

    pub fn label(&self, pot_before: f64, all_in: bool) -> String {
        match self {
            Action::Fold => "Fold".to_string(),
            Action::Check => "Check".to_string(),
            Action::Call(_) => "Call".to_string(),
            Action::Bet(amt) => {
                let pct = (amt / pot_before * 100.0).round();
                if all_in {
                    format!("All-in {}", trim_num(*amt))
                } else {
                    format!("Bet {} ({}%)", trim_num(*amt), pct)
                }
            }
            Action::Raise(amt) => {
                if all_in {
                    format!("All-in {}", trim_num(*amt))
                } else {
                    format!("Raise {}", trim_num(*amt))
                }
            }
        }
    }
}

fn trim_num(x: f64) -> String {
    if (x - x.round()).abs() < 1e-6 {
        format!("{}", x.round() as i64)
    } else {
        format!("{:.2}", x)
    }
}

pub const KIND_ACTION: u8 = 0;
pub const KIND_CHANCE: u8 = 1;
pub const KIND_TERM_FOLD: u8 = 2;
pub const KIND_TERM_SHOWDOWN: u8 = 3;

/// Compact node. Children / actions live in shared arenas in `Tree`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub kind: u8,
    /// Action node: acting player. Fold terminal: the player who folded.
    pub player: u8,
    /// Street of this node (0/1/2). For chance nodes: street being dealt INTO.
    pub street: u8,
    pub num_children: u8,
    /// Index into `Tree::children`. Chance nodes own 52 slots (card -> child).
    pub children_start: u32,
    /// Action nodes: index into `Tree::actions` (num_children entries).
    pub actions_start: u32,
    /// Action nodes: offset (in f32 elements) into the regret/strategy arenas.
    pub data_offset: u64,
    /// Total contribution of each player when this node is reached.
    pub put: [f64; 2],
    /// Showdown: payoff for winner (+), loser (-), and tie delta.
    /// Fold terminal: t_win = winner's net gain, t_lose = folder's net loss (negative).
    pub t_win: f64,
    pub t_lose: f64,
    pub t_tie: f64,
}

impl Tree {
    /// Heap bytes of the tree arrays (nodes, child slots, actions).
    pub fn bytes(&self) -> u64 {
        (self.nodes.len() * std::mem::size_of::<Node>()
            + self.children.len() * std::mem::size_of::<u32>()
            + self.actions.len() * std::mem::size_of::<Action>()) as u64
    }
}

#[derive(Serialize, Deserialize)]
pub struct Tree {
    pub config: TreeConfig,
    /// Street of the root (0 if solving from the flop, 1 from turn, 2 from river).
    pub root_street: u8,
    pub nodes: Vec<Node>,
    pub children: Vec<u32>,
    pub actions: Vec<Action>,
    /// Total f32 elements needed per data arena, per player perspective:
    /// data_size[p] counts elements of action nodes where `player == p`.
    pub data_size: [u64; 2],
}

/// Exact action step along a line from the root node.
/// Street-total `f64` amounts are used for `Bet` and `Raise` to preserve
/// decimal sizes without rounding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "amount")]
pub enum LineStep {
    Fold,
    Check,
    Call,
    Bet(f64),
    Raise(f64),
}

/// Semantic fingerprint captured when a line-removal rule is created in Edit
/// Lines, used to detect when global configuration changes alter what the same
/// chip amount or action path means (pot/stack/root street/all-in/donk/size%).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineRemovalMeta {
    /// Board root street when the rule was created (0 = flop, 1 = turn, 2 = river).
    pub root_street: u8,
    /// Street of the target decision node (0 = flop, 1 = turn, 2 = river).
    pub target_street: u8,
    /// Acting player at the target decision node (0 = OOP, 1 = IP).
    pub player: u8,
    /// Original action kind: "bet" | "raise" | "donk".
    pub action_kind: String,
    /// Original pot percentage (bet % of pot, or raise % of pot-after-call) when not all-in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pot_pct: Option<f64>,
    /// Whether the removed action was all-in when created.
    pub all_in: bool,
    /// Whether the removed action was a donk bet when created.
    #[serde(default)]
    pub is_donk: bool,
}

/// Whole-hand cumulative chip amounts, starting at the root. A zero facing
/// a bet means fold. Edits are applied in order, before dealing chance cards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LineOp {
    Add(Vec<i32>),
    Remove(Vec<i32>),
    /// Remove a specific aggressive action (Bet/Raise) at an exact action
    /// path from the root. Uses f64 street-total amounts for exact decimal
    /// matching and strictly rejects missing intermediate paths.
    RemovePath(Vec<LineStep>),
    /// Semantically checked removal rule: verifies both exact path/amount AND
    /// original meaning (starting street, target street, player, action kind,
    /// donk/all-in status, and pot percentage).
    RemoveChecked {
        steps: Vec<LineStep>,
        meta: LineRemovalMeta,
    },
}

#[derive(Debug, Clone)]
struct BuildState {
    street: u8,
    to_act: u8,
    put: [f64; 2],
    street_bet: [f64; 2],
    last_increment: f64,
    num_raises: u8,
    /// Previous street's final aggressor — None after a check-through street
    /// (legacy trees carry it over, see `carry_aggressor_through_checks`).
    last_aggressor: Option<u8>,
    /// Whether the first player already checked this street.
    checked: bool,
}

/// How strictly the builder validates the sizing config.
///
/// `Strict` is for every NEW build: a raise-only size ("2.5x") in a
/// consumed bet/donk list is a build error, because the size the user
/// configured would otherwise silently vanish from the solved tree.
///
/// `LenientLoad` is for rebuilding a tree from a SAVED config only: it
/// reproduces the legacy pre-validation behavior exactly (the raise-only
/// size is silently dropped at action generation), so a .gto file written
/// before the validation existed rebuilds the byte-identical tree layout
/// its arenas were sized against and keeps loading. It relaxes only this
/// check — configs whose pre-fix solve was itself invalid (e.g. bad rake)
/// are still rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strictness {
    Strict,
    LenientLoad,
}

pub struct TreeBuilder<'a> {
    config: &'a TreeConfig,
    root_street: u8,
    /// Cards that can never appear as chance cards (the initial board).
    board_mask: u64,
    /// Abort the build once `nodes` grows past this budget (None = no cap).
    max_nodes: Option<usize>,
    nodes: Vec<Node>,
    children: Vec<u32>,
    actions: Vec<Action>,
    /// Number of hands per player; used to compute data offsets.
    num_hands: [u64; 2],
    data_size: [u64; 2],
}

impl<'a> TreeBuilder<'a> {
    pub fn build(
        config: &'a TreeConfig,
        board: &[u8],
        num_hands: [usize; 2],
    ) -> Result<Tree, String> {
        Self::build_with_limit(config, board, num_hands, None)
    }

    /// [`TreeBuilder::build`] with a node budget: the build aborts with an
    /// error once the tree grows past `max_nodes` nodes (None = no cap), so
    /// an oversized config fails fast instead of exhausting memory before
    /// any post-build size check can run.
    pub fn build_with_limit(
        config: &'a TreeConfig,
        board: &[u8],
        num_hands: [usize; 2],
        max_nodes: Option<usize>,
    ) -> Result<Tree, String> {
        Self::build_with_options(config, board, num_hands, max_nodes, Strictness::Strict)
    }

    /// [`TreeBuilder::build_with_limit`] with explicit [`Strictness`]. Every
    /// new build must use `Strict` (the wrappers above do); `LenientLoad` is
    /// reserved for rebuilding a tree from a saved config, where layout
    /// compatibility with the pre-validation builder matters more than
    /// flagging a size the legacy builder silently dropped.
    pub fn build_with_options(
        config: &'a TreeConfig,
        board: &[u8],
        num_hands: [usize; 2],
        max_nodes: Option<usize>,
        strictness: Strictness,
    ) -> Result<Tree, String> {
        Self::build_with_lines_options(config, board, num_hands, &[], max_nodes, strictness)
    }

    /// Build a tree from `config` plus explicit whole-hand cumulative betting
    /// lines (`add_line` / `remove_line`).
    pub fn build_from_lines(
        config: &'a TreeConfig,
        board: &[u8],
        num_hands: [usize; 2],
        lines: &[LineOp],
        max_nodes: Option<usize>,
    ) -> Result<Tree, String> {
        Self::build_with_lines_options(config, board, num_hands, lines, max_nodes, Strictness::Strict)
    }

    pub(crate) fn build_with_lines_options(
        config: &'a TreeConfig,
        board: &[u8],
        num_hands: [usize; 2],
        lines: &[LineOp],
        max_nodes: Option<usize>,
        strictness: Strictness,
    ) -> Result<Tree, String> {
        if !(3..=5).contains(&board.len()) {
            return Err("board must have 3 to 5 cards".to_string());
        }
        // `<= 0.0` alone lets NaN through (every comparison on NaN is
        // false), and a non-finite pot/stack poisons every derived amount.
        if !(config.starting_pot > 0.0 && config.starting_pot.is_finite())
            || !(config.effective_stack > 0.0 && config.effective_stack.is_finite())
        {
            return Err("pot and stacks must be positive finite numbers".to_string());
        }
        let root_street = (board.len() - 3) as u8;
        // Reject non-finite sizes (NaN/inf) in EVERY list regardless of
        // strictness: they used to panic dedupe_amounts' sort mid-build, and
        // no legacy save can carry one (such a config could never finish a
        // build, so it could never have been saved). parse_sizes already
        // rejects them; this guards sizes built without it.
        for (player, streets) in [("OOP", &config.oop), ("IP", &config.ip)] {
            for (street, sizing) in streets.iter().enumerate() {
                for (field, list) in [
                    ("bet", &sizing.bet),
                    ("raise", &sizing.raise),
                    ("donk", &sizing.donk),
                ] {
                    for size in list.iter() {
                        let v = match size {
                            BetSize::PotPct(p) => *p,
                            BetSize::PrevMult(m) => *m,
                            BetSize::AllIn => continue,
                        };
                        if !v.is_finite() {
                            let street_name = ["flop", "turn", "river"][street];
                            return Err(format!(
                                "{street_name} {player} {field}: size {v} is not a \
                                 finite number"
                            ));
                        }
                    }
                }
            }
        }
        // Strict-only checks: LenientLoad stays permissive so legacy .gto saves
        // continue rebuilding byte-identical trees against their stored arenas.
        if strictness == Strictness::Strict {
            if !config.allin_threshold.is_finite()
                || config.allin_threshold <= 0.0
                || config.allin_threshold > 1.0
            {
                return Err(format!(
                    "allin_threshold must be a finite fraction in (0, 1], got {}",
                    config.allin_threshold
                ));
            }
            for (player, streets) in [("OOP", &config.oop), ("IP", &config.ip)] {
                for (street, sizing) in streets.iter().enumerate() {
                    for (field, list) in [
                        ("bet", &sizing.bet),
                        ("raise", &sizing.raise),
                        ("donk", &sizing.donk),
                    ] {
                        for size in list {
                            let bad = match size {
                                BetSize::PotPct(p) if *p <= 0.0 => {
                                    Some(format!("size {p} must be a positive finite number"))
                                }
                                BetSize::PrevMult(m) if *m <= 1.0 => {
                                    Some(format!("raise multiple '{m}x' must be > 1"))
                                }
                                _ => None,
                            };
                            if let Some(msg) = bad {
                                let street_name = ["flop", "turn", "river"][street];
                                return Err(format!("{street_name} {player} {field}: {msg}"));
                            }
                        }
                    }
                }
            }
            // Reject raise-multiple sizes ("2.5x") in bet/donk lists up front:
            // with no prior bet to multiply they are meaningless there, and they
            // used to be dropped silently, solving a tree missing a size the
            // user configured. Only lists the build can consume are checked
            // (nothing below the root street is read, and IP never donks).
            // LenientLoad skips the check: saves written before it existed carry
            // such configs, and their arenas match the tree with the size
            // dropped, which `legal_actions` still reproduces.
            for (player, streets) in [("OOP", &config.oop), ("IP", &config.ip)] {
                for street in root_street as usize..3 {
                    let sizing = &streets[street];
                    let donk_used = player == "OOP" && street > root_street as usize;
                    for (field, list, used) in [
                        ("bet", &sizing.bet, true),
                        ("donk", &sizing.donk, donk_used),
                    ] {
                        if !used {
                            continue;
                        }
                        for size in list {
                            if let BetSize::PrevMult(m) = size {
                                let street_name = ["flop", "turn", "river"][street];
                                return Err(format!(
                                    "{street_name} {player} {field}: '{m}x' is a \
                                     raise-only size — use % of pot or 'a'"
                                ));
                            }
                        }
                    }
                }
            }
        }
        let mut board_mask = 0u64;
        for &c in board {
            board_mask |= 1u64 << c;
        }
        let mut builder = TreeBuilder {
            config,
            root_street,
            board_mask,
            max_nodes,
            nodes: Vec::new(),
            children: Vec::new(),
            actions: Vec::new(),
            num_hands: [num_hands[0] as u64, num_hands[1] as u64],
            data_size: [0, 0],
        };
        let half = config.starting_pot / 2.0;
        let state = BuildState {
            street: root_street,
            to_act: OOP,
            put: [half, half],
            street_bet: [0.0, 0.0],
            last_increment: 0.0,
            num_raises: 0,
            last_aggressor: None,
            checked: false,
        };
        if lines.is_empty() {
            builder.action_node(state)?;
        } else {
            let mut draft = builder.draft_action_node(state)?;
            let all_remove_path = lines.iter().all(|op| {
                matches!(op, LineOp::RemovePath(_) | LineOp::RemoveChecked { .. })
            });
            if all_remove_path {
                // Validate every rule against the unmodified tree first so an
                // invalid rule from changed global settings fails fast and is
                // never silently ignored or shadowed by an ancestor removal.
                let mut unique_paths: Vec<&[LineStep]> = Vec::new();
                for op in lines {
                    let (steps, meta) = match op {
                        LineOp::RemovePath(s) => (s.as_slice(), None),
                        LineOp::RemoveChecked { steps, meta } => (steps.as_slice(), Some(meta)),
                        _ => unreachable!(),
                    };
                    validate_remove_path_on_draft(&builder, &draft, steps, meta)?;
                    if !unique_paths.iter().any(|p| steps_equal(p, steps)) {
                        unique_paths.push(steps);
                    }
                }
                // Apply deepest removals first so removing an ancestor never
                // invalidates a deeper path that was already validated.
                unique_paths.sort_by(|a, b| b.len().cmp(&a.len()));
                for steps in unique_paths {
                    apply_remove_path(&mut draft, steps)?;
                }
            } else {
                for op in lines {
                    match op {
                        LineOp::Add(line) => apply_draft_line(&builder, &mut draft, line, false)?,
                        LineOp::Remove(line) => apply_draft_line(&builder, &mut draft, line, true)?,
                        LineOp::RemovePath(steps) => {
                            validate_remove_path_on_draft(&builder, &draft, steps, None)?;
                            apply_remove_path(&mut draft, steps)?;
                        }
                        LineOp::RemoveChecked { steps, meta } => {
                            validate_remove_path_on_draft(&builder, &draft, steps, Some(meta))?;
                            apply_remove_path(&mut draft, steps)?;
                        }
                    }
                }
            }
            builder.flatten_draft(&draft)?;
        }
        Ok(Tree {
            config: config.clone(),
            root_street,
            nodes: builder.nodes,
            children: builder.children,
            actions: builder.actions,
            data_size: builder.data_size,
        })
    }

    fn push_node(&mut self, node: Node) -> u32 {
        let idx = self.nodes.len() as u32;
        self.nodes.push(node);
        idx
    }

    /// Enforce the optional node budget. Called on every growth path so an
    /// oversized config aborts mid-build instead of thrashing into OOM.
    fn check_budget(&self) -> Result<(), String> {
        match self.max_nodes {
            Some(cap) if self.nodes.len() >= cap => Err(format!(
                "tree too large: over the max_nodes budget of {cap}; \
                 reduce bet/raise sizes, max_raises, or effective stack"
            )),
            _ => Ok(()),
        }
    }

    fn sizing(&self, player: u8, street: u8) -> &StreetSizing {
        let arr = if player == OOP {
            &self.config.oop
        } else {
            &self.config.ip
        };
        &arr[street as usize]
    }

    /// Generate the list of legal actions for the given state.
    fn legal_actions(&self, st: &BuildState) -> Vec<Action> {
        let me = st.to_act as usize;
        let opp = 1 - me;
        let stack_me = self.config.effective_stack - (st.put[me] - self.config.starting_pot / 2.0);
        let mut actions = Vec::new();

        let facing = st.street_bet[opp] - st.street_bet[me];
        debug_assert!(facing >= -1e-9);

        if facing > 1e-9 {
            // Facing a bet/raise: fold, call, raise.
            actions.push(Action::Fold);
            actions.push(Action::Call(st.street_bet[opp]));
            let can_raise = stack_me > facing + 1e-9 && st.num_raises < self.config.max_raises;
            if can_raise {
                let pot_after_call = st.put[0] + st.put[1] + facing;
                let max_to = st.street_bet[me] + stack_me; // all-in "to" amount
                let mut candidates: Vec<f64> = Vec::new();
                let sizing = self.sizing(st.to_act, st.street);
                for size in &sizing.raise {
                    let to = match size {
                        BetSize::PotPct(p) => st.street_bet[opp] + p / 100.0 * pot_after_call,
                        BetSize::PrevMult(m) => st.street_bet[opp] * m,
                        BetSize::AllIn => max_to,
                    };
                    candidates.push(to);
                }
                if self.config.add_allin {
                    candidates.push(max_to);
                }
                let min_to = st.street_bet[opp] + st.last_increment.max(1e-9);
                let mut tos: Vec<f64> = Vec::new();
                for mut to in candidates {
                    if to < min_to {
                        to = min_to;
                    }
                    if to >= max_to - 1e-6 || to >= self.config.allin_threshold * max_to - 1e-6 {
                        to = max_to;
                    }
                    if to > st.street_bet[opp] + 1e-9 {
                        tos.push(to);
                    }
                }
                dedupe_amounts(&mut tos);
                for to in tos {
                    actions.push(Action::Raise(to));
                }
            }
        } else {
            // No bet yet this street: check or bet.
            actions.push(Action::Check);
            if stack_me > 1e-9 {
                let sizing = self.sizing(st.to_act, st.street);
                // Donk situation: OOP leading into the previous street's aggressor.
                let donking = st.to_act == OOP
                    && st.street > self.root_street
                    && st.last_aggressor == Some(IP);
                let size_list = if donking { &sizing.donk } else { &sizing.bet };
                let pot = st.put[0] + st.put[1];
                let max_to = stack_me;
                let mut candidates: Vec<f64> = Vec::new();
                for size in size_list {
                    let to = match size {
                        BetSize::PotPct(p) => p / 100.0 * pot,
                        // Raise-only: rejected up front in strict builds. The
                        // silent drop must stay for LenientLoad — old saves'
                        // arenas were sized against the dropped-size tree.
                        BetSize::PrevMult(_) => continue,
                        BetSize::AllIn => max_to,
                    };
                    candidates.push(to);
                }
                if self.config.add_allin && (!size_list.is_empty() || !donking) {
                    candidates.push(max_to);
                }
                let mut tos: Vec<f64> = Vec::new();
                for mut to in candidates {
                    if to <= 1e-9 {
                        continue;
                    }
                    if to >= max_to - 1e-6 || to >= self.config.allin_threshold * max_to - 1e-6 {
                        to = max_to;
                    }
                    tos.push(to);
                }
                dedupe_amounts(&mut tos);
                for to in tos {
                    actions.push(Action::Bet(to));
                }
            }
        }
        actions
    }

    fn rake(&self, pot: f64) -> f64 {
        let r = self.config.rake_pct * pot;
        if self.config.rake_cap > 0.0 {
            r.min(self.config.rake_cap)
        } else {
            r
        }
    }

    fn action_node(&mut self, st: BuildState) -> Result<u32, String> {
        self.check_budget()?;
        let actions = self.legal_actions(&st);
        let n = actions.len();
        if n == 0 || n > 250 {
            return Err(format!("invalid action count {n} during tree build"));
        }

        let actions_start = self.actions.len() as u32;
        self.actions.extend(actions.iter().copied());

        let me = st.to_act as usize;
        let data_offset = self.data_size[me];
        self.data_size[me] += (n as u64) * self.num_hands[me];

        // Reserve the node before children so parents precede children.
        let node_idx = self.push_node(Node {
            kind: KIND_ACTION,
            player: st.to_act,
            street: st.street,
            num_children: n as u8,
            children_start: 0, // patched below
            actions_start,
            data_offset,
            put: st.put,
            t_win: 0.0,
            t_lose: 0.0,
            t_tie: 0.0,
        });

        let mut child_indices = Vec::with_capacity(n);
        for action in &actions {
            let child = self.apply_action(&st, *action)?;
            child_indices.push(child);
        }
        let children_start = self.children.len() as u32;
        self.children.extend(child_indices);
        self.nodes[node_idx as usize].children_start = children_start;
        Ok(node_idx)
    }

    fn apply_action(&mut self, st: &BuildState, action: Action) -> Result<u32, String> {
        let me = st.to_act as usize;
        let opp = 1 - me;
        match action {
            Action::Fold => {
                // Folder loses what they've put in beyond the start... net loss is
                // their full contribution relative to pre-hand stack; in our EV
                // convention payoffs are measured from the node's pot, so the
                // winner gains the folder's total contribution minus rake.
                let f = st.put[me];
                let pot_raked = 2.0 * f; // matched portion of the pot
                let rake = self.rake(pot_raked);
                Ok(self.push_node(Node {
                    kind: KIND_TERM_FOLD,
                    player: st.to_act, // who folded
                    street: st.street,
                    num_children: 0,
                    children_start: 0,
                    actions_start: 0,
                    data_offset: 0,
                    put: st.put,
                    t_win: f - rake,
                    t_lose: -f,
                    t_tie: 0.0,
                }))
            }
            Action::Check => {
                if st.checked {
                    // Second check: street is over (see check_behind).
                    self.check_behind(st)
                } else {
                    // First check: pass action to the other player.
                    let new_st = BuildState {
                        to_act: st.to_act ^ 1,
                        checked: true,
                        put: st.put,
                        street_bet: st.street_bet,
                        last_increment: st.last_increment,
                        num_raises: st.num_raises,
                        last_aggressor: st.last_aggressor,
                        street: st.street,
                    };
                    self.action_node(new_st)
                }
            }
            Action::Call(to) => {
                let mut put = st.put;
                put[me] += to - st.street_bet[me];
                let stack_after =
                    self.config.effective_stack - (put[me] - self.config.starting_pot / 2.0);
                let opp_stack_after =
                    self.config.effective_stack - (put[opp] - self.config.starting_pot / 2.0);
                let allin = stack_after <= 1e-6 || opp_stack_after <= 1e-6;
                let aggressor = Some(st.to_act ^ 1);
                self.street_end(st.street, put, aggressor, allin)
            }
            Action::Bet(to) | Action::Raise(to) => {
                let mut put = st.put;
                let add = to - st.street_bet[me];
                put[me] += add;
                let mut street_bet = st.street_bet;
                street_bet[me] = to;
                let increment = to - st.street_bet[opp].max(st.street_bet[me]);
                let new_st = BuildState {
                    street: st.street,
                    to_act: st.to_act ^ 1,
                    put,
                    street_bet,
                    last_increment: increment.max(st.last_increment),
                    num_raises: st.num_raises + matches!(action, Action::Raise(_)) as u8,
                    last_aggressor: st.last_aggressor,
                    checked: st.checked,
                };
                self.action_node(new_st)
            }
        }
    }

    /// Handle the second check of a street (called from action_node when the
    /// IP player checks behind, or check-check ends the street).
    fn check_behind(&mut self, st: &BuildState) -> Result<u32, String> {
        // A check-through street clears the initiative: nobody bet, so on the
        // next street OOP leads with its normal bet sizes (a "donk" is a lead
        // INTO the previous street's aggressor). Legacy trees carried the
        // aggressor across and muted OOP's lead unless donk sizes existed —
        // after flop bet/call + turn check/check the default tree gave OOP a
        // lone Check on the river.
        let aggressor = if self.config.carry_aggressor_through_checks.unwrap_or(false) {
            st.last_aggressor
        } else {
            None
        };
        self.street_end(st.street, st.put, aggressor, false)
    }

    /// Street is over: showdown, all-in runout, or next street chance node.
    fn street_end(
        &mut self,
        street: u8,
        put: [f64; 2],
        aggressor: Option<u8>,
        allin: bool,
    ) -> Result<u32, String> {
        if street == 2 {
            return Ok(self.showdown_node(2, put));
        }
        if allin {
            // Runout: chance chain with no action until showdown.
            return self.runout_chance(street, put);
        }
        self.check_budget()?;
        // Chance node into next street, then a fresh action round.
        let next_street = street + 1;
        let node_idx = self.push_node(Node {
            kind: KIND_CHANCE,
            player: 0,
            street: next_street,
            num_children: 0,
            children_start: 0,
            actions_start: 0,
            data_offset: 0,
            put,
            t_win: 0.0,
            t_lose: 0.0,
            t_tie: 0.0,
        });
        // Known waste, kept deliberately: only the static root board is
        // excluded below, so e.g. the river chance node under turn card T
        // still builds a subtree in T's own slot even though traversal
        // (cfr, best_response, gpu) skips already-dealt cards and never
        // visits it (~2% of nodes/arena on flop solves). Excluding ancestor
        // cards would renumber every node and break existing .gto saves.
        let mut child_indices = vec![SENTINEL; 52];
        for card in 0..52u8 {
            if self.board_mask & (1 << card) != 0 {
                continue;
            }
            let child_state = BuildState {
                street: next_street,
                to_act: OOP,
                put,
                street_bet: [0.0, 0.0],
                last_increment: 0.0,
                num_raises: 0,
                last_aggressor: aggressor,
                checked: false,
            };
            let _ = card;
            let child = self.action_node(child_state)?;
            child_indices[card as usize] = child;
        }
        let children_start = self.children.len() as u32;
        self.children.extend(child_indices);
        let node = &mut self.nodes[node_idx as usize];
        node.children_start = children_start;
        node.num_children = 52;
        Ok(node_idx)
    }

    fn runout_chance(&mut self, street: u8, put: [f64; 2]) -> Result<u32, String> {
        self.check_budget()?;
        let next_street = street + 1;
        let node_idx = self.push_node(Node {
            kind: KIND_CHANCE,
            player: 0,
            street: next_street,
            num_children: 0,
            children_start: 0,
            actions_start: 0,
            data_offset: 0,
            put,
            t_win: 0.0,
            t_lose: 0.0,
            t_tie: 0.0,
        });
        let mut child_indices = vec![SENTINEL; 52];
        for card in 0..52u8 {
            if self.board_mask & (1 << card) != 0 {
                continue;
            }
            let child = if next_street == 2 {
                self.showdown_node(2, put)
            } else {
                self.runout_chance(next_street, put)?
            };
            child_indices[card as usize] = child;
        }
        let children_start = self.children.len() as u32;
        self.children.extend(child_indices);
        let node = &mut self.nodes[node_idx as usize];
        node.children_start = children_start;
        node.num_children = 52;
        Ok(node_idx)
    }

    fn showdown_node(&mut self, street: u8, put: [f64; 2]) -> u32 {
        debug_assert!((put[0] - put[1]).abs() < 1e-6);
        let pot = put[0] + put[1];
        let rake = self.rake(pot);
        self.push_node(Node {
            kind: KIND_TERM_SHOWDOWN,
            player: 0,
            street,
            num_children: 0,
            children_start: 0,
            actions_start: 0,
            data_offset: 0,
            put,
            t_win: put[0] - rake,
            t_lose: -put[0],
            t_tie: -rake / 2.0,
        })
    }
}

fn dedupe_amounts(v: &mut Vec<f64>) {
    // total_cmp: amounts are validated finite at build entry, but a NaN that
    // ever slipped through must not panic the sort (defense in depth — this
    // used to be partial_cmp().unwrap(), which panicked on NaN sizes).
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
}

enum DraftNode {
    Action {
        st: BuildState,
        actions: Vec<Action>,
        children: Vec<DraftNode>,
    },
    Chance {
        street: u8,
        put: [f64; 2],
        child: Box<DraftNode>,
    },
    Runout {
        street: u8,
        put: [f64; 2],
    },
    Fold {
        player: u8,
        street: u8,
        put: [f64; 2],
        t_win: f64,
        t_lose: f64,
    },
    Showdown {
        street: u8,
        put: [f64; 2],
    },
}

impl<'a> TreeBuilder<'a> {
    fn draft_action_node(&self, st: BuildState) -> Result<DraftNode, String> {
        let actions = self.legal_actions(&st);
        let n = actions.len();
        if n == 0 || n > 250 {
            return Err(format!("invalid action count {n} during tree build"));
        }
        let mut children = Vec::with_capacity(n);
        for &action in &actions {
            children.push(self.draft_apply_action(&st, action)?);
        }
        Ok(DraftNode::Action { st, actions, children })
    }

    fn draft_apply_action(&self, st: &BuildState, action: Action) -> Result<DraftNode, String> {
        let me = st.to_act as usize;
        let opp = 1 - me;
        match action {
            Action::Fold => {
                let f = st.put[me];
                let rake = self.rake(2.0 * f);
                Ok(DraftNode::Fold {
                    player: st.to_act,
                    street: st.street,
                    put: st.put,
                    t_win: f - rake,
                    t_lose: -f,
                })
            }
            Action::Check => {
                if st.checked {
                    let aggressor = if self.config.carry_aggressor_through_checks.unwrap_or(false) {
                        st.last_aggressor
                    } else {
                        None
                    };
                    self.draft_street_end(st.street, st.put, aggressor, false)
                } else {
                    self.draft_action_node(BuildState {
                        to_act: st.to_act ^ 1,
                        checked: true,
                        put: st.put,
                        street_bet: st.street_bet,
                        last_increment: st.last_increment,
                        num_raises: st.num_raises,
                        last_aggressor: st.last_aggressor,
                        street: st.street,
                    })
                }
            }
            Action::Call(to) => {
                let mut put = st.put;
                put[me] += to - st.street_bet[me];
                let stack_after =
                    self.config.effective_stack - (put[me] - self.config.starting_pot / 2.0);
                let opp_stack_after =
                    self.config.effective_stack - (put[opp] - self.config.starting_pot / 2.0);
                let allin = stack_after <= 1e-9 || opp_stack_after <= 1e-9;
                let aggressor = Some(st.to_act ^ 1);
                self.draft_street_end(st.street, put, aggressor, allin)
            }
            Action::Bet(to) | Action::Raise(to) => {
                let mut put = st.put;
                put[me] += to - st.street_bet[me];
                let mut street_bet = st.street_bet;
                street_bet[me] = to;
                let increment = to - st.street_bet[opp].max(st.street_bet[me]);
                self.draft_action_node(BuildState {
                    street: st.street,
                    to_act: st.to_act ^ 1,
                    put,
                    street_bet,
                    last_increment: increment.max(st.last_increment),
                    num_raises: st.num_raises + matches!(action, Action::Raise(_)) as u8,
                    last_aggressor: st.last_aggressor,
                    checked: st.checked,
                })
            }
        }
    }

    fn draft_street_end(
        &self,
        street: u8,
        put: [f64; 2],
        aggressor: Option<u8>,
        allin: bool,
    ) -> Result<DraftNode, String> {
        if street == 2 {
            return Ok(DraftNode::Showdown { street: 2, put });
        }
        if allin {
            return Ok(DraftNode::Runout { street, put });
        }
        let next_street = street + 1;
        let child = self.draft_action_node(BuildState {
            street: next_street,
            to_act: OOP,
            put,
            street_bet: [0.0, 0.0],
            last_increment: 0.0,
            num_raises: 0,
            last_aggressor: aggressor,
            checked: false,
        })?;
        Ok(DraftNode::Chance {
            street: next_street,
            put,
            child: Box::new(child),
        })
    }

    fn flatten_draft(&mut self, draft: &DraftNode) -> Result<u32, String> {
        match draft {
            DraftNode::Fold {
                player,
                street,
                put,
                t_win,
                t_lose,
            } => Ok(self.push_node(Node {
                kind: KIND_TERM_FOLD,
                player: *player,
                street: *street,
                num_children: 0,
                children_start: 0,
                actions_start: 0,
                data_offset: 0,
                put: *put,
                t_win: *t_win,
                t_lose: *t_lose,
                t_tie: 0.0,
            })),
            DraftNode::Showdown { street, put } => Ok(self.showdown_node(*street, *put)),
            DraftNode::Runout { street, put } => self.runout_chance(*street, *put),
            DraftNode::Action {
                st,
                actions,
                children,
            } => {
                self.check_budget()?;
                let n = actions.len();
                if n == 0 || n > 250 {
                    return Err(format!("invalid action count {n} during tree build"));
                }
                let actions_start = self.actions.len() as u32;
                self.actions.extend(actions.iter().copied());
                let me = st.to_act as usize;
                let data_offset = self.data_size[me];
                self.data_size[me] += (n as u64) * self.num_hands[me];
                let node_idx = self.push_node(Node {
                    kind: KIND_ACTION,
                    player: st.to_act,
                    street: st.street,
                    num_children: n as u8,
                    children_start: 0,
                    actions_start,
                    data_offset,
                    put: st.put,
                    t_win: 0.0,
                    t_lose: 0.0,
                    t_tie: 0.0,
                });
                let mut child_indices = Vec::with_capacity(n);
                for ch in children {
                    child_indices.push(self.flatten_draft(ch)?);
                }
                let children_start = self.children.len() as u32;
                self.children.extend(child_indices);
                self.nodes[node_idx as usize].children_start = children_start;
                Ok(node_idx)
            }
            DraftNode::Chance { street, put, child } => {
                self.check_budget()?;
                let node_idx = self.push_node(Node {
                    kind: KIND_CHANCE,
                    player: 0,
                    street: *street,
                    num_children: 0,
                    children_start: 0,
                    actions_start: 0,
                    data_offset: 0,
                    put: *put,
                    t_win: 0.0,
                    t_lose: 0.0,
                    t_tie: 0.0,
                });
                let mut child_indices = vec![SENTINEL; 52];
                for card in 0..52u8 {
                    if self.board_mask & (1 << card) != 0 {
                        continue;
                    }
                    child_indices[card as usize] = self.flatten_draft(child)?;
                }
                let children_start = self.children.len() as u32;
                self.children.extend(child_indices);
                let node = &mut self.nodes[node_idx as usize];
                node.children_start = children_start;
                node.num_children = 52;
                Ok(node_idx)
            }
        }
    }
}

fn action_matches(a: Action, b: Action) -> bool {
    match (a, b) {
        (Action::Fold, Action::Fold) | (Action::Check, Action::Check) => true,
        (Action::Call(_), Action::Call(_)) => true,
        (Action::Bet(x), Action::Bet(y)) | (Action::Raise(x), Action::Raise(y)) => {
            (x - y).abs() < 1e-6
        }
        _ => false,
    }
}

fn action_sort_pos(actions: &[Action], target: Action) -> usize {
    let target_amt = match target {
        Action::Bet(x) | Action::Raise(x) => x,
        _ => return actions.len(),
    };
    actions
        .iter()
        .position(|a| match *a {
            Action::Bet(x) | Action::Raise(x) => x > target_amt,
            _ => false,
        })
        .unwrap_or(actions.len())
}

fn apply_draft_line(
    builder: &TreeBuilder<'_>,
    root: &mut DraftNode,
    line: &[i32],
    is_remove: bool,
) -> Result<(), String> {
    if line.is_empty() {
        return Err("line cannot be empty".to_string());
    }
    let half = builder.config.starting_pot / 2.0;
    let mut cur = root;
    for (k, &amount) in line.iter().enumerate() {
        while let DraftNode::Chance { child, .. } = cur {
            cur = child.as_mut();
        }
        let DraftNode::Action {
            st,
            actions,
            children,
        } = cur
        else {
            return Err("line continues beyond a terminal node".to_string());
        };
        let me = st.to_act as usize;
        let opp = 1 - me;
        let own = st.put[me] - half;
        let other = st.put[opp] - half;
        let street_base = st.put[me] - st.street_bet[me] - half;
        let amt = amount as f64;
        let want = if (amt - own).abs() < 1e-6 && (own - other).abs() < 1e-6 {
            Action::Check
        } else if amount == 0 && other > own + 1e-6 {
            Action::Fold
        } else if (amt - other).abs() < 1e-6 && other > own + 1e-6 {
            Action::Call(st.street_bet[opp])
        } else if amt > own.max(other) + 1e-6 && amt <= builder.config.effective_stack + 1e-6 {
            let to = amt - street_base;
            if other > own + 1e-6 {
                Action::Raise(to)
            } else {
                Action::Bet(to)
            }
        } else {
            return Err(format!("invalid line element {amount}"));
        };

        if is_remove && k + 1 == line.len() {
            let idx = actions
                .iter()
                .position(|&a| action_matches(a, want))
                .ok_or_else(|| format!("action {want:?} is not in the tree"))?;
            if actions.len() <= 1 {
                return Err("cannot remove the last remaining action at a node".to_string());
            }
            actions.remove(idx);
            children.remove(idx);
            return Ok(());
        }

        if let Some(idx) = actions.iter().position(|&a| action_matches(a, want)) {
            cur = &mut children[idx];
        } else if !is_remove && matches!(want, Action::Bet(_) | Action::Raise(_)) {
            let child = builder.draft_apply_action(st, want)?;
            let pos = action_sort_pos(actions, want);
            actions.insert(pos, want);
            children.insert(pos, child);
            cur = &mut children[pos];
        } else {
            return Err(format!("action {want:?} is not in the tree"));
        }
    }
    Ok(())
}

/// Convert a concrete tree [`Action`] into a [`LineStep`].
pub fn action_to_step(action: Action) -> LineStep {
    match action {
        Action::Fold => LineStep::Fold,
        Action::Check => LineStep::Check,
        Action::Call(_) => LineStep::Call,
        Action::Bet(x) => LineStep::Bet(x),
        Action::Raise(x) => LineStep::Raise(x),
    }
}

/// Exact matching between a [`LineStep`] and a concrete tree [`Action`].
pub fn step_matches_action(step: &LineStep, action: Action) -> bool {
    match (step, action) {
        (LineStep::Fold, Action::Fold) | (LineStep::Check, Action::Check) => true,
        (LineStep::Call, Action::Call(_)) => true,
        (LineStep::Bet(x), Action::Bet(y)) | (LineStep::Raise(x), Action::Raise(y)) => {
            x.is_finite() && (x - y).abs() < 1e-6
        }
        _ => false,
    }
}

fn step_eq(a: &LineStep, b: &LineStep) -> bool {
    match (a, b) {
        (LineStep::Fold, LineStep::Fold)
        | (LineStep::Check, LineStep::Check)
        | (LineStep::Call, LineStep::Call) => true,
        (LineStep::Bet(x), LineStep::Bet(y)) | (LineStep::Raise(x), LineStep::Raise(y)) => {
            x.is_finite() && y.is_finite() && (x - y).abs() < 1e-6
        }
        _ => false,
    }
}

fn steps_equal(a: &[LineStep], b: &[LineStep]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| step_eq(x, y))
}

fn validate_remove_target(step: &LineStep) -> Result<(), String> {
    match step {
        LineStep::Bet(x) | LineStep::Raise(x) => {
            if !x.is_finite() || *x <= 0.0 {
                return Err(format!("invalid bet/raise amount {x}"));
            }
            Ok(())
        }
        LineStep::Check => Err("cannot remove Check action".to_string()),
        LineStep::Call => Err("cannot remove Call action".to_string()),
        LineStep::Fold => Err("cannot remove Fold action".to_string()),
    }
}

fn format_step_raw(step: &LineStep) -> String {
    match step {
        LineStep::Fold => "Fold".to_string(),
        LineStep::Check => "Check".to_string(),
        LineStep::Call => "Call".to_string(),
        LineStep::Bet(x) => format!("Bet {}", trim_num(*x)),
        LineStep::Raise(x) => format!("Raise {}", trim_num(*x)),
    }
}

fn validate_semantic_meta(
    root_street: u8,
    st: &BuildState,
    desc: &ActionMeta,
    meta: &LineRemovalMeta,
) -> Result<(), String> {
    if meta.root_street != root_street {
        return Err(format!(
            "Starting street changed (rule created for {}, current board is {})",
            street_name(meta.root_street),
            street_name(root_street)
        ));
    }
    if meta.target_street != st.street {
        return Err(format!(
            "Target street changed (rule was for {}, now {})",
            street_name(meta.target_street),
            street_name(st.street)
        ));
    }
    if meta.player != st.to_act {
        return Err(format!(
            "Acting player changed (rule was for {}, now {})",
            player_name(meta.player),
            player_name(st.to_act)
        ));
    }
    if meta.all_in != desc.all_in {
        return Err(if desc.all_in {
            "All-in status changed (rule was a normal bet/raise, now All-in)".to_string()
        } else {
            "All-in status changed (rule was All-in, now a normal bet/raise)".to_string()
        });
    }
    if meta.is_donk != desc.is_donk {
        return Err(if desc.is_donk {
            "Action type changed (rule was a normal bet, now a donk bet)".to_string()
        } else {
            "Action type changed (rule was a donk bet, now a normal bet)".to_string()
        });
    }
    if meta.action_kind != desc.kind {
        return Err(format!(
            "Action kind changed (rule was {}, now {})",
            meta.action_kind, desc.kind
        ));
    }
    if !meta.all_in {
        if let (Some(orig), Some(cur)) = (meta.pot_pct, desc.pot_pct) {
            if !orig.is_finite() || !cur.is_finite() || (orig - cur).abs() > 0.25 {
                return Err(format!(
                    "Sizing percentage changed (rule was {}% pot, same chip amount is now {}% pot)",
                    format_pct_num(orig),
                    format_pct_num(cur)
                ));
            }
        }
    }
    Ok(())
}

fn validate_remove_path_on_draft(
    builder: &TreeBuilder<'_>,
    root: &DraftNode,
    steps: &[LineStep],
    meta: Option<&LineRemovalMeta>,
) -> Result<(), String> {
    if let Some(m) = meta {
        if m.root_street != builder.root_street {
            return Err(format!(
                "Starting street changed (rule created for {}, current board is {})",
                street_name(m.root_street),
                street_name(builder.root_street)
            ));
        }
    }
    if steps.is_empty() {
        return Err("line removal path cannot be empty".to_string());
    }
    let target = steps.last().unwrap();
    validate_remove_target(target)?;

    let mut cur = root;
    for (k, step) in steps.iter().enumerate() {
        while let DraftNode::Chance { child, .. } = cur {
            cur = child.as_ref();
        }
        let DraftNode::Action {
            st,
            actions,
            children,
        } = cur
        else {
            return Err(format!(
                "line ends before step {} ({})",
                k + 1,
                format_step_raw(step)
            ));
        };
        let Some(idx) = actions.iter().position(|&a| step_matches_action(step, a)) else {
            return Err(format!(
                "action {} is not in the tree at step {}",
                format_step_raw(step),
                k + 1
            ));
        };
        if k + 1 == steps.len() {
            if actions.len() <= 1 {
                return Err("cannot remove the last remaining action at a node".to_string());
            }
            if let Some(m) = meta {
                let desc = builder.describe_action(st, actions[idx]);
                validate_semantic_meta(builder.root_street, st, &desc, m)?;
            }
            return Ok(());
        }
        cur = &children[idx];
    }
    Ok(())
}

fn apply_remove_path(root: &mut DraftNode, steps: &[LineStep]) -> Result<(), String> {
    if steps.is_empty() {
        return Err("line removal path cannot be empty".to_string());
    }
    let target = steps.last().unwrap();
    validate_remove_target(target)?;

    let mut cur = root;
    for (k, step) in steps.iter().enumerate() {
        while let DraftNode::Chance { child, .. } = cur {
            cur = child.as_mut();
        }
        let DraftNode::Action {
            actions, children, ..
        } = cur
        else {
            return Err(format!(
                "line ends before step {} ({})",
                k + 1,
                format_step_raw(step)
            ));
        };
        let Some(idx) = actions.iter().position(|&a| step_matches_action(step, a)) else {
            return Err(format!(
                "action {} is not in the tree at step {}",
                format_step_raw(step),
                k + 1
            ));
        };
        if k + 1 == steps.len() {
            if actions.len() <= 1 {
                return Err("cannot remove the last remaining action at a node".to_string());
            }
            actions.remove(idx);
            children.remove(idx);
            return Ok(());
        }
        cur = &mut children[idx];
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Lightweight action-tree preview & validation (no board cards / no arenas)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinePreviewAction {
    pub step: LineStep,
    pub kind: String,
    pub amount: f64,
    pub pot_pct: Option<f64>,
    pub all_in: bool,
    pub is_donk: bool,
    pub removable: bool,
    pub removed: bool,
    pub selected: bool,
    pub terminal: bool,
    pub short_label: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinePreviewColumn {
    pub depth: usize,
    pub street: u8,
    pub player: u8,
    pub pot: f64,
    pub stack: f64,
    pub facing: f64,
    pub is_donk: bool,
    pub node_path: Vec<LineStep>,
    pub actions: Vec<LinePreviewAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineModificationInfo {
    pub index: usize,
    pub valid: bool,
    pub error: Option<String>,
    pub under_removed_ancestor: bool,
    pub node_path: Vec<LineStep>,
    pub action: LineStep,
    pub street: Option<u8>,
    pub player: Option<u8>,
    pub line_label: String,
    pub action_label: String,
    pub short_action_label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineRemovedItem {
    pub index: usize,
    pub action: LineStep,
    pub label: String,
    pub short_label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModifiedNodeSummary {
    pub node_path: Vec<LineStep>,
    pub street: u8,
    pub player: u8,
    pub line_label: String,
    pub removed: Vec<LineRemovedItem>,
    pub remaining: Vec<String>,
    pub under_removed_ancestor: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinePreviewResponse {
    pub root_street: u8,
    pub path: Vec<LineStep>,
    pub current_line_label: String,
    pub terminal_label: Option<String>,
    pub columns: Vec<LinePreviewColumn>,
    pub modifications: Vec<LineModificationInfo>,
    pub modified_nodes: Vec<ModifiedNodeSummary>,
    pub valid_count: usize,
    pub invalid_count: usize,
}

enum StepOutcome {
    Action(BuildState),
    Fold,
    Showdown,
    AllInRunout,
}

struct ActionMeta {
    kind: &'static str,
    amount: f64,
    pot_pct: Option<f64>,
    all_in: bool,
    is_donk: bool,
    removable: bool,
    short_label: String,
    label: String,
}

fn street_name(street: u8) -> &'static str {
    match street {
        0 => "Flop",
        1 => "Turn",
        _ => "River",
    }
}

fn player_name(player: u8) -> &'static str {
    if player == OOP { "OOP" } else { "IP" }
}

fn format_pct_num(p: f64) -> String {
    let r = p.round();
    if (p - r).abs() < 0.05 {
        format!("{}", r as i64)
    } else {
        format!("{:.1}", p)
    }
}

fn trim_num_clean(x: f64) -> String {
    if (x - x.round()).abs() < 1e-6 {
        format!("{}", x.round() as i64)
    } else {
        let s = format!("{:.2}", x);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

impl<'a> TreeBuilder<'a> {
    fn step_state(&self, st: &BuildState, action: Action) -> StepOutcome {
        let me = st.to_act as usize;
        let opp = 1 - me;
        match action {
            Action::Fold => StepOutcome::Fold,
            Action::Check => {
                if st.checked {
                    let aggressor = if self.config.carry_aggressor_through_checks.unwrap_or(false) {
                        st.last_aggressor
                    } else {
                        None
                    };
                    if st.street == 2 {
                        StepOutcome::Showdown
                    } else {
                        StepOutcome::Action(BuildState {
                            street: st.street + 1,
                            to_act: OOP,
                            put: st.put,
                            street_bet: [0.0, 0.0],
                            last_increment: 0.0,
                            num_raises: 0,
                            last_aggressor: aggressor,
                            checked: false,
                        })
                    }
                } else {
                    StepOutcome::Action(BuildState {
                        to_act: st.to_act ^ 1,
                        checked: true,
                        put: st.put,
                        street_bet: st.street_bet,
                        last_increment: st.last_increment,
                        num_raises: st.num_raises,
                        last_aggressor: st.last_aggressor,
                        street: st.street,
                    })
                }
            }
            Action::Call(to) => {
                let mut put = st.put;
                put[me] += to - st.street_bet[me];
                let stack_after =
                    self.config.effective_stack - (put[me] - self.config.starting_pot / 2.0);
                let opp_stack_after =
                    self.config.effective_stack - (put[opp] - self.config.starting_pot / 2.0);
                let allin = stack_after <= 1e-9 || opp_stack_after <= 1e-9;
                if st.street == 2 {
                    StepOutcome::Showdown
                } else if allin {
                    StepOutcome::AllInRunout
                } else {
                    StepOutcome::Action(BuildState {
                        street: st.street + 1,
                        to_act: OOP,
                        put,
                        street_bet: [0.0, 0.0],
                        last_increment: 0.0,
                        num_raises: 0,
                        last_aggressor: Some(st.to_act ^ 1),
                        checked: false,
                    })
                }
            }
            Action::Bet(to) | Action::Raise(to) => {
                let mut put = st.put;
                put[me] += to - st.street_bet[me];
                let mut street_bet = st.street_bet;
                street_bet[me] = to;
                let increment = to - st.street_bet[opp].max(st.street_bet[me]);
                StepOutcome::Action(BuildState {
                    street: st.street,
                    to_act: st.to_act ^ 1,
                    put,
                    street_bet,
                    last_increment: increment.max(st.last_increment),
                    num_raises: st.num_raises + matches!(action, Action::Raise(_)) as u8,
                    last_aggressor: st.last_aggressor,
                    checked: st.checked,
                })
            }
        }
    }

    fn is_donk_state(&self, st: &BuildState) -> bool {
        st.to_act == OOP
            && st.street > self.root_street
            && st.last_aggressor == Some(IP)
    }

    fn describe_action(&self, st: &BuildState, action: Action) -> ActionMeta {
        let me = st.to_act as usize;
        let opp = 1 - me;
        let stack_me = self.config.effective_stack - (st.put[me] - self.config.starting_pot / 2.0);
        let pot = st.put[0] + st.put[1];
        let facing = (st.street_bet[opp] - st.street_bet[me]).max(0.0);
        let max_to = st.street_bet[me] + stack_me;
        let donking = self.is_donk_state(st) && facing <= 1e-9;

        match action {
            Action::Fold => ActionMeta {
                kind: "fold",
                amount: 0.0,
                pot_pct: None,
                all_in: false,
                is_donk: false,
                removable: false,
                short_label: "F".to_string(),
                label: "Fold".to_string(),
            },
            Action::Check => ActionMeta {
                kind: "check",
                amount: 0.0,
                pot_pct: None,
                all_in: false,
                is_donk: false,
                removable: false,
                short_label: "X".to_string(),
                label: "Check".to_string(),
            },
            Action::Call(to) => {
                let all_in = to >= max_to - 1e-6;
                ActionMeta {
                    kind: "call",
                    amount: to,
                    pot_pct: None,
                    all_in,
                    is_donk: false,
                    removable: false,
                    short_label: "C".to_string(),
                    label: if all_in {
                        format!("Call All-in ({})", trim_num_clean(to))
                    } else {
                        "Call".to_string()
                    },
                }
            }
            Action::Bet(amt) => {
                let all_in = amt >= max_to - 1e-6;
                let pct = if pot > 1e-9 { Some(amt / pot * 100.0) } else { None };
                let pct_str = pct.map(format_pct_num).unwrap_or_else(|| "?".to_string());
                let short_label = if all_in {
                    "All-in".to_string()
                } else if donking {
                    format!("D{pct_str}")
                } else {
                    format!("B{pct_str}")
                };
                let label = if all_in {
                    format!("All-in ({})", trim_num_clean(amt))
                } else if donking {
                    format!("Donk {pct_str}% ({})", trim_num_clean(amt))
                } else {
                    format!("Bet {pct_str}% ({})", trim_num_clean(amt))
                };
                ActionMeta {
                    kind: if donking { "donk" } else { "bet" },
                    amount: amt,
                    pot_pct: pct,
                    all_in,
                    is_donk: donking,
                    removable: true,
                    short_label,
                    label,
                }
            }
            Action::Raise(to) => {
                let all_in = to >= max_to - 1e-6;
                let pot_after_call = pot + facing;
                let pct = if pot_after_call > 1e-9 {
                    Some((to - st.street_bet[opp]) / pot_after_call * 100.0)
                } else {
                    None
                };
                let pct_str = pct.map(format_pct_num).unwrap_or_else(|| "?".to_string());
                let short_label = if all_in {
                    "All-in".to_string()
                } else {
                    format!("R{pct_str}")
                };
                let label = if all_in {
                    format!("All-in ({})", trim_num_clean(to))
                } else {
                    format!("Raise {pct_str}% ({})", trim_num_clean(to))
                };
                ActionMeta {
                    kind: "raise",
                    amount: to,
                    pot_pct: pct,
                    all_in,
                    is_donk: false,
                    removable: true,
                    short_label,
                    label,
                }
            }
        }
    }

    fn root_state(&self) -> BuildState {
        let half = self.config.starting_pot / 2.0;
        BuildState {
            street: self.root_street,
            to_act: OOP,
            put: [half, half],
            street_bet: [0.0, 0.0],
            last_increment: 0.0,
            num_raises: 0,
            last_aggressor: None,
            checked: false,
        }
    }
}

fn validate_tree_config_for_build(
    config: &TreeConfig,
    root_street: u8,
    strictness: Strictness,
) -> Result<(), String> {
    if !(config.starting_pot > 0.0 && config.starting_pot.is_finite())
        || !(config.effective_stack > 0.0 && config.effective_stack.is_finite())
    {
        return Err("pot and stacks must be positive finite numbers".to_string());
    }
    if root_street > 2 {
        return Err(format!("invalid root street {root_street}"));
    }
    for (player, streets) in [("OOP", &config.oop), ("IP", &config.ip)] {
        for (street, sizing) in streets.iter().enumerate() {
            for (field, list) in [
                ("bet", &sizing.bet),
                ("raise", &sizing.raise),
                ("donk", &sizing.donk),
            ] {
                for size in list.iter() {
                    let v = match size {
                        BetSize::PotPct(p) => *p,
                        BetSize::PrevMult(m) => *m,
                        BetSize::AllIn => continue,
                    };
                    if !v.is_finite() {
                        let sn = ["flop", "turn", "river"][street];
                        return Err(format!(
                            "{sn} {player} {field}: size {v} is not a finite number"
                        ));
                    }
                }
            }
        }
    }
    if strictness == Strictness::Strict {
        for (player, streets) in [("OOP", &config.oop), ("IP", &config.ip)] {
            for street in root_street as usize..3 {
                let sizing = &streets[street];
                let donk_used = player == "OOP" && street > root_street as usize;
                for (field, list, used) in [
                    ("bet", &sizing.bet, true),
                    ("donk", &sizing.donk, donk_used),
                ] {
                    if !used {
                        continue;
                    }
                    for size in list {
                        if let BetSize::PrevMult(m) = size {
                            let sn = ["flop", "turn", "river"][street];
                            return Err(format!(
                                "{sn} {player} {field}: '{m}x' is a raise-only size — use % of pot or 'a'"
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn format_street_tokens(segments: &[(u8, Vec<String>)], tail: Option<(u8, u8)>) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (street, toks) in segments {
        if !toks.is_empty() {
            parts.push(format!("{} {}", street_name(*street), toks.join("-")));
        }
    }
    if let Some((street, player)) = tail {
        let ends_same_street = segments.last().is_some_and(|(s, _)| *s == street);
        if ends_same_street {
            parts.push(player_name(player).to_string());
        } else {
            parts.push(format!("{} {}", street_name(street), player_name(player)));
        }
    }
    if parts.is_empty() {
        return String::new();
    }
    parts.join(" → ")
}

fn push_street_token(segments: &mut Vec<(u8, Vec<String>)>, street: u8, token: String) {
    if let Some((last_s, toks)) = segments.last_mut() {
        if *last_s == street {
            toks.push(token);
            return;
        }
    }
    segments.push((street, vec![token]));
}

/// Lightweight, zero-arena action-tree preview and validation for Edit Lines.
/// Never expands chance cards or allocates solver arenas.
pub fn preview_line_tree(
    config: &TreeConfig,
    root_street: u8,
    path: &[LineStep],
    lines: &[LineOp],
) -> Result<LinePreviewResponse, String> {
    validate_tree_config_for_build(config, root_street, Strictness::Strict)?;
    let builder = TreeBuilder {
        config,
        root_street,
        board_mask: 0,
        max_nodes: None,
        nodes: Vec::new(),
        children: Vec::new(),
        actions: Vec::new(),
        num_hands: [0, 0],
        data_size: [0, 0],
    };

    // 1. Validate every LineOp against the unmodified tree in O(depth).
    let mut modifications: Vec<LineModificationInfo> = Vec::with_capacity(lines.len());
    let mut valid_full_paths: Vec<Vec<LineStep>> = Vec::new();
    let mut valid_count = 0usize;
    let mut invalid_count = 0usize;

    for (index, op) in lines.iter().enumerate() {
        match op {
            LineOp::RemovePath(_) | LineOp::RemoveChecked { .. } => {
                let (steps, semantic_meta) = match op {
                    LineOp::RemovePath(s) => (s.as_slice(), None),
                    LineOp::RemoveChecked { steps, meta } => (steps.as_slice(), Some(meta)),
                    _ => unreachable!(),
                };
                if steps.is_empty() {
                    invalid_count += 1;
                    modifications.push(LineModificationInfo {
                        index,
                        valid: false,
                        error: Some("Line removal path cannot be empty".to_string()),
                        under_removed_ancestor: false,
                        node_path: Vec::new(),
                        action: LineStep::Check,
                        street: None,
                        player: None,
                        line_label: "(empty)".to_string(),
                        action_label: "—".to_string(),
                        short_action_label: "—".to_string(),
                    });
                    continue;
                }
                let node_path = steps[..steps.len() - 1].to_vec();
                let target = steps.last().unwrap().clone();
                let root_street_err = semantic_meta.and_then(|m| {
                    (m.root_street != root_street).then(|| {
                        format!(
                            "Starting street changed (rule created for {}, current board is {})",
                            street_name(m.root_street),
                            street_name(root_street)
                        )
                    })
                });
                let target_err = root_street_err.or_else(|| validate_remove_target(&target).err());

                let mut st = builder.root_state();
                let mut segments: Vec<(u8, Vec<String>)> = Vec::new();
                let mut walk_err: Option<String> = target_err;
                let mut target_street: Option<u8> = semantic_meta.map(|m| m.target_street);
                let mut target_player: Option<u8> = semantic_meta.map(|m| m.player);
                let mut action_label = format_step_raw(&target);
                let mut short_action_label = match &target {
                    LineStep::Bet(x) => format!("B{}", trim_num_clean(*x)),
                    LineStep::Raise(x) => format!("R{}", trim_num_clean(*x)),
                    _ => format_step_raw(&target),
                };

                if semantic_meta.is_none_or(|m| m.root_street == root_street) {
                    for (k, step) in steps.iter().enumerate() {
                        let legal = builder.legal_actions(&st);
                        if k + 1 == steps.len() {
                            target_street = Some(st.street);
                            target_player = Some(st.to_act);
                            if walk_err.is_none() {
                                if let Some(&act) = legal.iter().find(|&&a| step_matches_action(step, a)) {
                                    if legal.len() <= 1 {
                                        walk_err = Some("Cannot remove the last remaining action at a node".to_string());
                                    } else {
                                        let desc = builder.describe_action(&st, act);
                                        action_label = desc.label.clone();
                                        short_action_label = desc.short_label.clone();
                                        if let Some(m) = semantic_meta {
                                            if let Err(sem_err) = validate_semantic_meta(root_street, &st, &desc, m) {
                                                walk_err = Some(sem_err);
                                            }
                                        }
                                    }
                                } else {
                                    walk_err = Some(format!(
                                        "Action {} no longer exists at {} {}",
                                        format_step_raw(step),
                                        street_name(st.street),
                                        player_name(st.to_act)
                                    ));
                                }
                            }
                            break;
                        }
                        if let Some(&act) = legal.iter().find(|&&a| step_matches_action(step, a)) {
                            let desc = builder.describe_action(&st, act);
                            push_street_token(&mut segments, st.street, desc.short_label);
                            match builder.step_state(&st, act) {
                                StepOutcome::Action(next_st) => st = next_st,
                                _ => {
                                    if walk_err.is_none() {
                                        walk_err = Some(format!(
                                            "Line ends before step {} ({})",
                                            k + 2,
                                            format_step_raw(&steps[k + 1])
                                        ));
                                    }
                                    break;
                                }
                            }
                        } else {
                            if walk_err.is_none() {
                                walk_err = Some(format!(
                                    "Path step {} ({}) no longer exists at {} {}",
                                    k + 1,
                                    format_step_raw(step),
                                    street_name(st.street),
                                    player_name(st.to_act)
                                ));
                            }
                            break;
                        }
                    }
                }

                let line_label = format_street_tokens(
                    &segments,
                    match (target_street, target_player) {
                        (Some(s), Some(p)) => Some((s, p)),
                        _ => None,
                    },
                );

                let valid = walk_err.is_none();
                if valid {
                    valid_count += 1;
                    valid_full_paths.push(steps.to_vec());
                } else {
                    invalid_count += 1;
                }

                modifications.push(LineModificationInfo {
                    index,
                    valid,
                    error: walk_err,
                    under_removed_ancestor: false,
                    node_path,
                    action: target,
                    street: target_street,
                    player: target_player,
                    line_label: if line_label.is_empty() {
                        format!(
                            "{} {}",
                            street_name(semantic_meta.map_or(root_street, |m| m.root_street)),
                            player_name(semantic_meta.map_or(OOP, |m| m.player))
                        )
                    } else {
                        line_label
                    },
                    action_label,
                    short_action_label,
                });
            }
            LineOp::Add(_) | LineOp::Remove(_) => {
                // Legacy line ops are preserved as-is; Edit Lines UI manages RemovePath/RemoveChecked rules.
                valid_count += 1;
            }
        }
    }

    // Mark rules whose ancestor action is also removed.
    for m in &mut modifications {
        if !m.valid {
            continue;
        }
        let mut full = m.node_path.clone();
        full.push(m.action.clone());
        m.under_removed_ancestor = valid_full_paths
            .iter()
            .any(|p| p.len() < full.len() && steps_equal(p, &full[..p.len()]));
    }

    let is_removed = |node_path: &[LineStep], step: &LineStep| -> bool {
        let mut full = Vec::with_capacity(node_path.len() + 1);
        full.extend_from_slice(node_path);
        full.push(step.clone());
        valid_full_paths.iter().any(|p| steps_equal(p, &full))
    };

    // 2. Group valid modifications by node_path.
    let mut modified_nodes: Vec<ModifiedNodeSummary> = Vec::new();
    for m in &modifications {
        if !m.valid {
            continue;
        }
        if let Some(group) = modified_nodes
            .iter_mut()
            .find(|g| steps_equal(&g.node_path, &m.node_path))
        {
            if !group.removed.iter().any(|r| step_eq(&r.action, &m.action)) {
                group.removed.push(LineRemovedItem {
                    index: m.index,
                    action: m.action.clone(),
                    label: m.action_label.clone(),
                    short_label: m.short_action_label.clone(),
                });
            }
            group.under_removed_ancestor |= m.under_removed_ancestor;
        } else {
            // Recompute remaining actions at this node.
            let mut st = builder.root_state();
            let mut ok = true;
            for step in &m.node_path {
                let legal = builder.legal_actions(&st);
                if let Some(&act) = legal.iter().find(|&&a| step_matches_action(step, a)) {
                    match builder.step_state(&st, act) {
                        StepOutcome::Action(next) => st = next,
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            let remaining = if ok {
                builder
                    .legal_actions(&st)
                    .into_iter()
                    .filter(|&a| !is_removed(&m.node_path, &action_to_step(a)))
                    .map(|a| builder.describe_action(&st, a).label)
                    .collect()
            } else {
                Vec::new()
            };
            modified_nodes.push(ModifiedNodeSummary {
                node_path: m.node_path.clone(),
                street: m.street.unwrap_or(root_street),
                player: m.player.unwrap_or(OOP),
                line_label: m.line_label.clone(),
                removed: vec![LineRemovedItem {
                    index: m.index,
                    action: m.action.clone(),
                    label: m.action_label.clone(),
                    short_label: m.short_action_label.clone(),
                }],
                remaining,
                under_removed_ancestor: m.under_removed_ancestor,
            });
        }
    }

    // 3. Walk `path` from root to build column list (clamping cleanly if a step is missing or removed).
    let mut columns: Vec<LinePreviewColumn> = Vec::new();
    let mut effective_path: Vec<LineStep> = Vec::new();
    let mut cur_segments: Vec<(u8, Vec<String>)> = Vec::new();
    let mut terminal_label: Option<String> = None;
    let mut st = builder.root_state();
    let mut tail: Option<(u8, u8)> = Some((st.street, st.to_act));

    for depth in 0..=path.len() {
        let legal = builder.legal_actions(&st);
        let me = st.to_act as usize;
        let opp = 1 - me;
        let stack_me = config.effective_stack - (st.put[me] - config.starting_pot / 2.0);
        let pot = st.put[0] + st.put[1];
        let facing = (st.street_bet[opp] - st.street_bet[me]).max(0.0);
        let donking = builder.is_donk_state(&st) && facing <= 1e-9;

        let requested = path.get(depth);
        let chosen_idx = requested.and_then(|req_step| {
            let idx = legal.iter().position(|&a| step_matches_action(req_step, a))?;
            let act_step = action_to_step(legal[idx]);
            if is_removed(&effective_path, &act_step) {
                None
            } else {
                Some(idx)
            }
        });

        let mut col_actions: Vec<LinePreviewAction> = Vec::with_capacity(legal.len());
        for (i, &act) in legal.iter().enumerate() {
            let step = action_to_step(act);
            let meta = builder.describe_action(&st, act);
            let removed = is_removed(&effective_path, &step);
            let selected = chosen_idx == Some(i);
            let terminal = !matches!(builder.step_state(&st, act), StepOutcome::Action(_));
            col_actions.push(LinePreviewAction {
                step,
                kind: meta.kind.to_string(),
                amount: meta.amount,
                pot_pct: meta.pot_pct,
                all_in: meta.all_in,
                is_donk: meta.is_donk,
                removable: meta.removable,
                removed,
                selected,
                terminal,
                short_label: meta.short_label,
                label: meta.label,
            });
        }

        columns.push(LinePreviewColumn {
            depth,
            street: st.street,
            player: st.to_act,
            pot,
            stack: stack_me,
            facing,
            is_donk: donking,
            node_path: effective_path.clone(),
            actions: col_actions,
        });

        if let Some(idx) = chosen_idx {
            let act = legal[idx];
            let step = action_to_step(act);
            let meta = builder.describe_action(&st, act);
            effective_path.push(step);
            push_street_token(&mut cur_segments, st.street, meta.short_label);
            match builder.step_state(&st, act) {
                StepOutcome::Action(next_st) => {
                    st = next_st;
                    tail = Some((st.street, st.to_act));
                }
                StepOutcome::Fold => {
                    terminal_label = Some("Fold".to_string());
                    tail = None;
                    break;
                }
                StepOutcome::Showdown => {
                    terminal_label = Some("Showdown".to_string());
                    tail = None;
                    break;
                }
                StepOutcome::AllInRunout => {
                    terminal_label = Some("All-in Runout".to_string());
                    tail = None;
                    break;
                }
            }
        } else {
            tail = Some((st.street, st.to_act));
            break;
        }
    }

    let current_line_label = format_street_tokens(&cur_segments, tail);

    Ok(LinePreviewResponse {
        root_street,
        path: effective_path,
        current_line_label: if current_line_label.is_empty() {
            format!("{} {}", street_name(root_street), player_name(OOP))
        } else {
            current_line_label
        },
        terminal_label,
        columns,
        modifications,
        modified_nodes,
        valid_count,
        invalid_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_from_lines_adds_and_removes_explicit_lines() {
        let mut cfg = TreeConfig::default();
        cfg.starting_pot = 55.0;
        cfg.effective_stack = 100.0;
        cfg.allin_threshold = 1.0;
        let board = [0u8, 4, 8, 12]; // 4-card turn board
        let lines = vec![
            LineOp::Add(vec![20, 20, 50, 50]),
            LineOp::Add(vec![20, 60, 60]),
            LineOp::Remove(vec![20, 60]),
        ];
        let tree = TreeBuilder::build_from_lines(&cfg, &board, [10, 10], &lines, None).unwrap();
        let root = &tree.nodes[0];
        let root_acts = &tree.actions[root.actions_start as usize..root.actions_start as usize + root.num_children as usize];
        assert_eq!(root_acts, &[Action::Check, Action::Bet(20.0)]);
        // Under Bet(20), Raise(60) was removed so only Fold and Call remain.
        let bet_child = tree.children[root.children_start as usize + 1];
        let ip = &tree.nodes[bet_child as usize];
        let ip_acts = &tree.actions[ip.actions_start as usize..ip.actions_start as usize + ip.num_children as usize];
        assert_eq!(ip_acts, &[Action::Fold, Action::Call(20.0)]);
    }
}
