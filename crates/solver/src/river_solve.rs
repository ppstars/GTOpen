//! On-demand single-river CPU subgame re-solve and thread-safe LRU cache.
//!
//! When a solver is loaded from a Small Save (`is_small_save == true`), river
//! action-node arenas are omitted to shrink save files dramatically. Browsing
//! into any river card triggers `get_or_solve_river`, which extracts the exact
//! OOP/IP ranges reaching that Turn->River chance node, constructs a tiny
//! 5-card single-street `Spot`, solves it on CPU with DCFR to <= 0.2% pot
//! exploitability (capped at 200 iterations / 450 ms), and caches the result
//! in an LRU cache (capacity 32) keyed by `(turn_chance_node_idx, river_card)`.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use crate::{
    cards::{card_mask, card_to_string, combo_index, combo_to_string, permute_card, Card},
    cfr::{Algorithm, Solver},
    game::{Dealt, Spot, SpotConfig},
    query::{ExploitHandView, ExploitView, HandView, NodeView, PathStep, PlayerView},
    store::Storage,
    tree::{IP, KIND_ACTION, KIND_CHANCE, OOP, SENTINEL},
};

/// Maximum number of solved single-river subgames retained per `Solver`.
pub const RIVER_CACHE_CAPACITY: usize = 32;

/// Target exploitability (% of river pot) for on-demand river subgame solves.
const TARGET_EXPLOIT_PCT: f64 = 0.2;
/// Hard iteration cap for on-demand river subgame solves.
const MAX_ITERS: u32 = 200;
/// Hard wall-clock cap (ms) so river re-solve stays under 0.5 s.
const MAX_WALL_MS: u128 = 450;

/// A solved single-river subgame cached for instant repeated queries.
pub struct SolvedRiver {
    pub solver: Solver,
    /// Scale factor applied to each player's entering reach so max weight = 1.
    pub max_reach: [f32; 2],
    /// Maps parent hand index -> river subgame hand index (None if blocked or 0 reach).
    pub parent_to_sub: [Vec<Option<usize>>; 2],
    /// Whether the subgame root had an extra all-in action locked to 0% because
    /// the parent tree was in an empty-donk + add_allin situation.
    pub strip_root_extra_allin: bool,
}

/// Thread-safe LRU cache of solved single-river subgames.
pub struct RiverCache {
    entries: Mutex<Vec<((u32, u8), Arc<SolvedRiver>)>>,
}

impl Default for RiverCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RiverCache {
    pub fn new() -> Self {
        RiverCache {
            entries: Mutex::new(Vec::with_capacity(RIVER_CACHE_CAPACITY)),
        }
    }

    pub fn get(&self, key: (u32, u8)) -> Option<Arc<SolvedRiver>> {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos);
            let val = Arc::clone(&entry.1);
            guard.insert(0, entry);
            Some(val)
        } else {
            None
        }
    }

    pub fn insert(&self, key: (u32, u8), val: Arc<SolvedRiver>) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard.remove(pos);
        }
        guard.insert(0, (key, val));
        if guard.len() > RIVER_CACHE_CAPACITY {
            guard.truncate(RIVER_CACHE_CAPACITY);
        }
    }

    pub fn clear(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    pub fn len(&self) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Information about a path that crosses a Turn->River chance node.
pub struct RiverCrossing<'a> {
    pub turn_chance_idx: u32,
    pub river_card: Card,
    pub river_root_idx: u32,
    pub reach_at_chance: [Vec<f32>; 2],
    pub dealt_before_river: Dealt,
    pub last_aggressor: Option<u8>,
    pub river_subpath: &'a [PathStep],
}

/// Inspect `path` from the root. If `path` crosses a Turn->River chance node
/// (`KIND_CHANCE` with `street == 2`) that leads to a river betting tree (not
/// an all-in showdown runout), returns `Ok(Some(RiverCrossing))`.
/// Otherwise returns `Ok(None)`.
pub fn find_river_crossing<'a>(
    solver: &Solver,
    path: &'a [PathStep],
) -> Result<Option<RiverCrossing<'a>>, String> {
    let spot = &*solver.spot;
    let carry = spot
        .tree
        .config
        .carry_aggressor_through_checks
        .unwrap_or(false);
    let mut node_idx = 0u32;
    let mut reach = [spot.weights[0].clone(), spot.weights[1].clone()];
    let mut dealt = Dealt::default();
    let mut last_aggressor: Option<u8> = None;
    let mut street_aggressor: Option<u8> = None;

    for (step_idx, step) in path.iter().enumerate() {
        let node = &spot.tree.nodes[node_idx as usize];
        match (node.kind, step) {
            (KIND_ACTION, PathStep::Action { index }) => {
                let na = node.num_children as usize;
                if *index >= na {
                    return Err(format!("action index {index} out of range"));
                }
                let action = spot.tree.actions[node.actions_start as usize + *index];
                if action.is_aggressive() {
                    street_aggressor = Some(node.player);
                }
                let p = node.player as usize;
                let nh = spot.hands[p].len();
                let sigma = solver.average_strategy(node_idx, node);
                for i in 0..nh {
                    reach[p][i] *= sigma[index * nh + i];
                }
                node_idx = spot.tree.children[node.children_start as usize + *index];
            }
            (KIND_CHANCE, PathStep::Card { card }) => {
                let c = crate::cards::card_from_str(card)?;
                let child = spot.tree.children[node.children_start as usize + c as usize];
                if child == SENTINEL || dealt.contains(c) {
                    return Err(format!("card {card} not available here"));
                }
                // Street transition: update last_aggressor the same way TreeBuilder does.
                let next_last_aggressor = if street_aggressor.is_some() {
                    street_aggressor
                } else if carry {
                    last_aggressor
                } else {
                    None
                };
                if node.street == 2 {
                    // Turn -> River chance node!
                    let child_node = &spot.tree.nodes[child as usize];
                    if child_node.kind == KIND_ACTION {
                        return Ok(Some(RiverCrossing {
                            turn_chance_idx: node_idx,
                            river_card: c,
                            river_root_idx: child,
                            reach_at_chance: reach,
                            dealt_before_river: dealt,
                            last_aggressor: next_last_aggressor,
                            river_subpath: &path[step_idx + 1..],
                        }));
                    }
                    // All-in showdown runout: no river betting, handle normally.
                    return Ok(None);
                }
                last_aggressor = next_last_aggressor;
                street_aggressor = None;
                let cm = card_mask(c);
                for p in 0..2 {
                    for (i, h) in spot.hands[p].iter().enumerate() {
                        if h.mask & cm != 0 {
                            reach[p][i] = 0.0;
                        }
                    }
                }
                dealt = dealt.push(c);
                node_idx = child;
            }
            _ => return Err("path step does not match node type".to_string()),
        }
    }
    Ok(None)
}

/// Fetch a cached single-river subgame solve, or build and solve it on CPU.
pub fn get_or_solve_river(
    parent: &Solver,
    turn_chance_idx: u32,
    river_card: Card,
    reach_at_chance: &[Vec<f32>; 2],
    dealt_before_river: Dealt,
    last_aggressor: Option<u8>,
) -> Result<Arc<SolvedRiver>, String> {
    let key = (turn_chance_idx, river_card);
    if let Some(cached) = parent.river_cache.get(key) {
        return Ok(cached);
    }

    let spot = &*parent.spot;
    let chance_node = &spot.tree.nodes[turn_chance_idx as usize];
    let river_root_idx =
        spot.tree.children[chance_node.children_start as usize + river_card as usize];
    if river_root_idx == SENTINEL {
        return Err("river card not available at this chance node".to_string());
    }
    let river_root_node = &spot.tree.nodes[river_root_idx as usize];

    // 1. Assemble 5-card board string.
    let mut board_cards: Vec<Card> = spot.board.clone();
    for i in 0..dealt_before_river.len as usize {
        board_cards.push(dealt_before_river.cards[i]);
    }
    board_cards.push(river_card);
    // Solve equivalent runouts in the same suit order. Otherwise floating
    // point summation and the convergence check can diverge on mirrored boards.
    // Keep the original board for display and map the hands back below.
    let perm = spot
        .suit_perms
        .iter()
        .filter(|pm| parent.use_isomorphism && spot.board.iter().all(|&c| permute_card(c, pm) == c))
        .min_by_key(|pm| {
            board_cards
                .iter()
                .map(|&c| permute_card(c, pm))
                .collect::<Vec<_>>()
        })
        .copied()
        .unwrap_or([0, 1, 2, 3]);
    let card = |c| permute_card(c, &perm);
    let board_str: String = board_cards
        .iter()
        .map(|&c| card_to_string(card(c)))
        .collect();

    // 2. Build normalized range strings for OOP and IP entering this river.
    let cm = card_mask(river_card);
    let mut max_reach = [0.0f32; 2];
    let mut range_strs = [String::new(), String::new()];
    for p in 0..2 {
        let mut mr = 0.0f32;
        for (i, h) in spot.hands[p].iter().enumerate() {
            if h.mask & cm == 0 {
                let r = reach_at_chance[p][i];
                if r > mr {
                    mr = r;
                }
            }
        }
        if mr <= 1e-12 {
            return Err(format!(
                "{} has zero reach entering river {}",
                if p == 0 { "OOP" } else { "IP" },
                card_to_string(river_card)
            ));
        }
        max_reach[p] = mr;

        let mut parts = Vec::new();
        for (i, h) in spot.hands[p].iter().enumerate() {
            if h.mask & cm != 0 {
                continue;
            }
            let r = reach_at_chance[p][i];
            if r <= 1e-12 {
                continue;
            }
            let w = (r / mr).clamp(1e-6, 1.0);
            if (w - 1.0).abs() < 1e-6 {
                parts.push(combo_to_string(card(h.c1), card(h.c2)));
            } else {
                parts.push(format!(
                    "{}:{:.6}",
                    combo_to_string(card(h.c1), card(h.c2)),
                    w
                ));
            }
        }
        range_strs[p] = parts.join(",");
    }

    // 3. Configure the single-river tree matching the parent tree's geometry.
    let river_pot = river_root_node.put[0] + river_root_node.put[1];
    let spent = river_root_node.put[0] - spot.tree.config.starting_pot / 2.0;
    let rem_stack = (spot.tree.config.effective_stack - spent).max(0.0);
    if rem_stack <= 1e-9 {
        return Err("no remaining stack on river".to_string());
    }

    let mut tree_cfg = spot.tree.config.clone();
    tree_cfg.starting_pot = river_pot;
    tree_cfg.effective_stack = rem_stack;
    if let Some(ref mut icm) = tree_cfg.icm {
        let mut behind = icm.behind_for(2, spot.tree.config.effective_stack);
        for b in &mut behind {
            *b = (*b - spent).max(rem_stack);
        }
        icm.behind = Some(behind);
    }

    // Match OOP's river-root donk vs bet sizing from the parent tree.
    let donking = last_aggressor == Some(IP);
    let mut strip_root_extra_allin = false;
    if donking {
        tree_cfg.oop[2].bet = spot.tree.config.oop[2].donk.clone();
        if tree_cfg.oop[2].bet.is_empty() && tree_cfg.add_allin {
            // In the parent tree, empty donk + add_allin gives OOP check-only;
            // on a river-root spot TreeBuilder adds all-in when add_allin=true.
            // We'll lock the extra all-in to 0% below so the equilibrium is exact.
            strip_root_extra_allin = true;
        }
    }

    let sub_config = SpotConfig {
        board: board_str,
        range_oop: std::mem::take(&mut range_strs[0]),
        range_ip: std::mem::take(&mut range_strs[1]),
        tree: tree_cfg,
    };

    let sub_spot = Arc::new(Spot::new_lenient(sub_config)?);
    let mut sub_solver = Solver::with_storage(sub_spot, Storage::F32);
    sub_solver.algo = Algorithm::Dcfr;
    sub_solver.use_isomorphism = false;

    // If the parent tree had check-only at the river root due to empty donk + add_allin,
    // lock node 0 of the subgame to 100% Check.
    if strip_root_extra_allin {
        let root_node = &sub_solver.spot.tree.nodes[0];
        if root_node.kind == KIND_ACTION
            && root_node.player == OOP
            && root_node.num_children > river_root_node.num_children
        {
            let na = root_node.num_children as usize;
            let nh = sub_solver.spot.hands[0].len();
            let mut lock_sigma = vec![0.0f32; na * nh];
            for i in 0..nh {
                lock_sigma[i] = 1.0; // action 0 is Check
            }
            sub_solver.locks.insert(0, lock_sigma);
        } else {
            strip_root_extra_allin = false;
        }
    }

    // 4. Solve single-river subgame with fast CPU DCFR.
    let t0 = Instant::now();
    if sub_solver.spot.tree.nodes.len() > 1 {
        let mut iter = 0u32;
        while iter < MAX_ITERS {
            sub_solver.iterate();
            iter += 1;
            if iter % 20 == 0 || iter == MAX_ITERS {
                let expl_pct = sub_solver.exploitability() / river_pot * 100.0;
                if expl_pct <= TARGET_EXPLOIT_PCT {
                    break;
                }
            }
            if iter % 10 == 0 && t0.elapsed().as_millis() >= MAX_WALL_MS {
                break;
            }
        }
    }

    // 5. Build parent <-> subgame hand index mappings.
    let mut parent_to_sub: [Vec<Option<usize>>; 2] = [Vec::new(), Vec::new()];
    for p in 0..2 {
        let mut sub_map: HashMap<usize, usize> =
            HashMap::with_capacity(sub_solver.spot.hands[p].len());
        for (j, h) in sub_solver.spot.hands[p].iter().enumerate() {
            sub_map.insert(combo_index(h.c1, h.c2), j);
        }
        parent_to_sub[p] = spot.hands[p]
            .iter()
            .map(|h| sub_map.get(&combo_index(card(h.c1), card(h.c2))).copied())
            .collect();
    }

    let solved = Arc::new(SolvedRiver {
        solver: sub_solver,
        max_reach,
        parent_to_sub,
        strip_root_extra_allin,
    });
    parent.river_cache.insert(key, Arc::clone(&solved));
    Ok(solved)
}

/// Serve a full `NodeView` for a River path on a Small Save using the cached
/// or on-demand re-solved single-river subgame.
pub fn river_node_view(
    parent: &Solver,
    full_path: &[PathStep],
    crossing: &RiverCrossing<'_>,
) -> Result<NodeView, String> {
    let solved = get_or_solve_river(
        parent,
        crossing.turn_chance_idx,
        crossing.river_card,
        &crossing.reach_at_chance,
        crossing.dealt_before_river,
        crossing.last_aggressor,
    )?;

    let mut sub_view = solved.solver.node_view(crossing.river_subpath)?;
    let strip_here = solved.strip_root_extra_allin && crossing.river_subpath.is_empty();
    if strip_here && sub_view.actions.len() > 1 {
        sub_view.actions.truncate(1);
    }
    let na = sub_view.actions.len();
    let is_action = sub_view.node_type == "action";
    let actor = sub_view.player;

    let mut players: Vec<PlayerView> = Vec::with_capacity(2);
    for p in 0..2usize {
        let is_actor = is_action && actor == Some(p as u8);
        let nh_parent = parent.spot.hands[p].len();
        let mut hands = Vec::with_capacity(nh_parent);
        for i in 0..nh_parent {
            let h = &parent.spot.hands[p][i];
            if let Some(j) = solved.parent_to_sub[p][i] {
                let sh = &sub_view.players[p].hands[j];
                let strategy = sh.strategy.as_ref().map(|s| {
                    if strip_here && s.len() > 1 {
                        vec![1.0f32]
                    } else {
                        s.clone()
                    }
                });
                let evs = sh.evs.as_ref().map(|e| {
                    if strip_here && e.len() > 1 {
                        vec![e[0]]
                    } else {
                        e.clone()
                    }
                });
                hands.push(HandView {
                    combo: combo_to_string(h.c1, h.c2),
                    c1: h.c1,
                    c2: h.c2,
                    weight: h.weight,
                    reach: sh.reach * solved.max_reach[p],
                    valid: sh.valid * solved.max_reach[1 - p],
                    eq: sh.eq,
                    ev: sh.ev,
                    strategy,
                    evs,
                });
            } else {
                hands.push(HandView {
                    combo: combo_to_string(h.c1, h.c2),
                    c1: h.c1,
                    c2: h.c2,
                    weight: h.weight,
                    reach: 0.0,
                    valid: 0.0,
                    eq: None,
                    ev: None,
                    strategy: if is_actor && na > 0 {
                        Some(vec![1.0 / na as f32; na])
                    } else {
                        None
                    },
                    evs: if is_actor && na > 0 {
                        Some(vec![None; na])
                    } else {
                        None
                    },
                });
            }
        }
        players.push(PlayerView { hands });
    }
    let players: [PlayerView; 2] = players.try_into().map_err(|_| "internal".to_string())?;

    Ok(NodeView {
        node_type: sub_view.node_type,
        street: sub_view.street,
        board: parent
            .spot
            .board
            .iter()
            .copied()
            .chain(
                crossing.dealt_before_river.cards[..crossing.dealt_before_river.len as usize]
                    .iter()
                    .copied(),
            )
            .chain([crossing.river_card])
            .map(card_to_string)
            .collect(),
        pot: sub_view.pot,
        put: sub_view.put,
        player: sub_view.player,
        actions: sub_view.actions,
        available_cards: sub_view.available_cards,
        players,
        locked: false,
        fit: None,
        history: parent.build_history(full_path)?,
    })
}

/// Serve a full `ExploitView` for a River path on a Small Save using the cached
/// or on-demand re-solved single-river subgame.
pub fn river_exploit_view(
    parent: &Solver,
    crossing: &RiverCrossing<'_>,
    p: usize,
) -> Result<ExploitView, String> {
    let solved = get_or_solve_river(
        parent,
        crossing.turn_chance_idx,
        crossing.river_card,
        &crossing.reach_at_chance,
        crossing.dealt_before_river,
        crossing.last_aggressor,
    )?;

    let mut sub_view = solved.solver.exploit_view(crossing.river_subpath, p)?;
    let strip_here = solved.strip_root_extra_allin && crossing.river_subpath.is_empty();
    if strip_here && sub_view.actions.len() > 1 {
        sub_view.actions.truncate(1);
    }
    let na = sub_view.actions.len();
    let is_actor = sub_view.node_type == "action" && sub_view.player == Some(p as u8);

    let nh_parent = parent.spot.hands[p].len();
    let mut hands = Vec::with_capacity(nh_parent);
    for i in 0..nh_parent {
        let h = &parent.spot.hands[p][i];
        if let Some(j) = solved.parent_to_sub[p][i] {
            let sh = &sub_view.hands[j];
            let br_strategy = sh.br_strategy.as_ref().map(|s| {
                if strip_here && s.len() > 1 {
                    vec![1.0f32]
                } else {
                    s.clone()
                }
            });
            let evs = sh.evs.as_ref().map(|e| {
                if strip_here && e.len() > 1 {
                    vec![e[0]]
                } else {
                    e.clone()
                }
            });
            hands.push(ExploitHandView {
                combo: combo_to_string(h.c1, h.c2),
                c1: h.c1,
                c2: h.c2,
                weight: h.weight,
                reach: sh.reach * solved.max_reach[p],
                valid: sh.valid * solved.max_reach[1 - p],
                br_ev: sh.br_ev,
                cur_ev: sh.cur_ev,
                gain: sh.gain,
                br_strategy,
                evs,
            });
        } else {
            hands.push(ExploitHandView {
                combo: combo_to_string(h.c1, h.c2),
                c1: h.c1,
                c2: h.c2,
                weight: h.weight,
                reach: 0.0,
                valid: 0.0,
                br_ev: None,
                cur_ev: None,
                gain: None,
                br_strategy: if is_actor && na > 0 {
                    Some(vec![1.0 / na as f32; na])
                } else {
                    None
                },
                evs: if is_actor && na > 0 {
                    Some(vec![None; na])
                } else {
                    None
                },
            });
        }
    }

    Ok(ExploitView {
        node_type: sub_view.node_type,
        exploiter: p as u8,
        player: sub_view.player,
        actions: sub_view.actions,
        locked: false,
        hands,
        avg_br_ev: sub_view.avg_br_ev,
        avg_cur_ev: sub_view.avg_cur_ev,
        avg_gain: sub_view.avg_gain,
    })
}
