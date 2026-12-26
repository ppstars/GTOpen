use std::sync::Arc;

use solver::{
    game::Dealt,
    query::PathStep,
    save::SaveMode,
    tree::{KIND_ACTION, KIND_CHANCE, SENTINEL},
    BetSize, Solver, Spot, SpotConfig, Storage, StreetSizing, TreeConfig,
};

fn make_spot(board: &str, rake_pct: f64, rake_cap: f64) -> Arc<Spot> {
    let sizing = StreetSizing {
        bet: vec![BetSize::PotPct(50.0)],
        raise: vec![BetSize::AllIn],
        donk: vec![],
    };
    let turn_river = StreetSizing {
        bet: vec![BetSize::PotPct(50.0)],
        raise: vec![],
        donk: vec![],
    };
    let cfg = SpotConfig {
        board: board.to_string(),
        range_oop: "AA,KK,QQ,AKs,AQs,KQs".to_string(),
        range_ip: "AA,KK,QQ,JJ,AKs,AKo".to_string(),
        tree: TreeConfig {
            starting_pot: 55.0,
            effective_stack: 120.0,
            rake_pct,
            rake_cap,
            oop: [sizing.clone(), turn_river.clone(), turn_river.clone()],
            ip: [sizing, turn_river.clone(), turn_river],
            allin_threshold: 0.85,
            add_allin: false,
            max_raises: 2,
            carry_aggressor_through_checks: Some(false),
            icm: None,
        },
    };
    Arc::new(Spot::new(cfg).expect("valid spot"))
}

fn unfused_exploitability(solver: &Solver) -> (f64, f64, f64, f64, f64) {
    let spot = &*solver.spot;
    let denom = solver.pair_weight_sum();
    let eval_br = |p: usize| -> f64 {
        let cfv = solver.traverse_br(0, p, &spot.weights[1 - p], Dealt::default());
        spot.weights[p]
            .iter()
            .zip(cfv.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>()
            / denom
    };
    let eval_avg = |p: usize| -> f64 {
        let cfv = solver.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
        spot.weights[p]
            .iter()
            .zip(cfv.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>()
            / denom
    };
    let br0 = eval_br(0);
    let br1 = eval_br(1);
    let v0 = eval_avg(0);
    let v1 = eval_avg(1);
    let expl = ((br0 - v0) + (br1 - v1)) / 2.0;
    (expl, br0, br1, v0, v1)
}

#[test]
fn fused_vs_unfused_br_avg_matches_across_boards_rake_and_storage() {
    let cases = [
        ("TsTh7s", 0.05, 50.0, true, Storage::F32),
        ("TsTh7s", 0.05, 50.0, true, Storage::Compressed),
        ("TsTh7s", 0.0, 0.0, true, Storage::F32),
        ("TsTh7s", 0.0, 0.0, true, Storage::Compressed),
        ("AsKh7d", 0.05, 50.0, false, Storage::F32),
        ("AsKh7d", 0.05, 50.0, false, Storage::Compressed),
        ("AsKh7d", 0.0, 0.0, false, Storage::F32),
        ("AsKs7h", 0.05, 10.0, true, Storage::Compressed),
    ];

    for (board, rake_pct, rake_cap, expect_iso, storage) in cases {
        let spot = make_spot(board, rake_pct, rake_cap);
        assert_eq!(spot.suit_perms.len() > 1, expect_iso, "iso check for {board}");

        let mut solver = Solver::with_storage(spot.clone(), storage);
        assert_eq!(solver.has_compact_iso(), expect_iso);
        for _ in 0..10 {
            solver.iterate();
        }

        // solver.exploitability() uses fused br_and_avg_into_s on raked unlocked/unfit games.
        let fused_expl = solver.exploitability();
        let (unfused_expl, br0, br1, v0, v1) = unfused_exploitability(&solver);
        let diff = (fused_expl - unfused_expl).abs();
        assert!(
            diff < 1e-6,
            "board={board} rake={rake_pct} storage={storage:?}: fused={fused_expl} unfused={unfused_expl} diff={diff} (br=({br0},{br1}), avg=({v0},{v1}))"
        );

        // Check zero-sum identity when unraked (GTOpen EVs are centered at 0).
        if rake_pct == 0.0 {
            let sum = v0 + v1;
            assert!(
                sum.abs() < 1e-3,
                "board={board} storage={storage:?}: unraked EV sum {sum} != 0"
            );
        }

        // Also confirm uncompacted copy produces identical exploitability & pair_weight_sum.
        if expect_iso {
            let mut expanded = solver.fork().expect("fork");
            expanded.expand_compact_iso();
            assert!(!expanded.has_compact_iso());
            assert_eq!(solver.pair_weight_sum(), expanded.pair_weight_sum());
            let exp_expl = expanded.exploitability();
            assert!(
                (fused_expl - exp_expl).abs() < 1e-5,
                "board={board} storage={storage:?}: compact={fused_expl} expanded={exp_expl}"
            );
        }
    }
}

#[test]
fn average_strategy_on_unreachable_duplicate_river_node_is_uniform() {
    let spot = make_spot("AsKs7h", 0.05, 10.0);
    let mut solver = Solver::with_storage(spot.clone(), Storage::Compressed);
    assert!(solver.has_compact_iso());
    for _ in 0..8 {
        solver.iterate();
    }

    // Find an unreachable duplicate-card river action node (turn card T, river card T).
    let tree = &solver.spot.tree;
    let n0 = &tree.nodes[0];
    let n1 = &tree.nodes[tree.children[n0.children_start as usize] as usize];
    let n_turn_chance = &tree.nodes[tree.children[n1.children_start as usize] as usize];
    assert_eq!(n_turn_chance.kind, KIND_CHANCE);

    let mut checked = 0usize;
    for c in 0..52u8 {
        let turn_root = tree.children[n_turn_chance.children_start as usize + c as usize];
        if turn_root == SENTINEL {
            continue;
        }
        let t0 = &tree.nodes[turn_root as usize];
        let t1 = &tree.nodes[tree.children[t0.children_start as usize] as usize];
        let n_river_chance = &tree.nodes[tree.children[t1.children_start as usize] as usize];
        assert_eq!(n_river_chance.kind, KIND_CHANCE);
        let dup_idx = tree.children[n_river_chance.children_start as usize + c as usize];
        if dup_idx == SENTINEL {
            continue;
        }
        let dup_node = &tree.nodes[dup_idx as usize];
        if dup_node.kind != KIND_ACTION || dup_node.num_children <= 1 {
            continue;
        }
        let na = dup_node.num_children as usize;
        let expected_u = 1.0 / na as f32;
        let s = solver.average_strategy(dup_idx, dup_node);
        for (i, &v) in s.iter().enumerate() {
            assert!(
                (v - expected_u).abs() < 1e-6,
                "card {c} dup node {dup_idx} idx {i}: expected uniform {expected_u}, got {v}"
            );
        }
        checked += 1;
        if checked >= 4 {
            break;
        }
    }
    assert!(checked > 0, "expected to find at least one duplicate-card river node");
}

#[test]
fn compact_iso_save_load_browse_and_continue_all_v4_modes() {
    let spot = make_spot("TsTh7s", 0.05, 50.0);
    assert!(spot.suit_perms.len() >= 2);
    let mut solver = Solver::with_storage(spot.clone(), Storage::Compressed);
    assert!(solver.has_compact_iso());
    for _ in 0..12 {
        solver.iterate();
    }
    let root_path: Vec<PathStep> = vec![];
    let turn_mirrored = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card {
            card: "2h".to_string(),
        },
    ];
    let orig_root = solver.node_view(&root_path).expect("orig root");
    let orig_turn = solver.node_view(&turn_mirrored).expect("orig mirrored turn");
    let orig_iter = solver.iteration;

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    for (name, mode, check_turn_only) in [
        ("full", SaveMode::Full, false),
        ("small", SaveMode::Small, true),
        ("compact", SaveMode::Compact, false),
        ("small_compact", SaveMode::SmallCompact, true),
    ] {
        let path = tmp_dir
            .join(format!("gtopen_ci_compat_{pid}_{name}.gto"))
            .to_string_lossy()
            .into_owned();
        solver.save_v4(&path, mode, |_| {}).expect("save_v4");
        let mut loaded = Solver::load_with_storage(&path, Storage::F32).expect("load_with_storage");
        assert_eq!(loaded.iteration, orig_iter, "{name}: iteration mismatch");

        let lr = loaded.node_view(&root_path).expect("loaded root");
        assert_eq!(lr.actions.len(), orig_root.actions.len());
        let lt = loaded.node_view(&turn_mirrored).expect("loaded mirrored turn");
        assert_eq!(lt.actions.len(), orig_turn.actions.len());

        // Verify root strategy matches closely.
        for (ha, hb) in orig_root.players[0]
            .hands
            .iter()
            .zip(lr.players[0].hands.iter())
        {
            if ha.reach <= 1e-5 {
                continue;
            }
            if let (Some(sa), Some(sb)) = (&ha.strategy, &hb.strategy) {
                for (&x, &y) in sa.iter().zip(sb.iter()) {
                    assert!((x - y).abs() < 2e-2, "{name}: root strat diff {} vs {}", x, y);
                }
            }
        }

        // Verify full-tree modes can continue iterating cleanly (no panic / NaN).
        if !check_turn_only && mode == SaveMode::Full {
            loaded.iterate();
            assert_eq!(loaded.iteration, orig_iter + 1);
            let e = loaded.exploitability();
            assert!(e.is_finite() && e >= 0.0, "{name}: post-continue expl={e}");
        }
        let _ = std::fs::remove_file(&path);
    }
}
