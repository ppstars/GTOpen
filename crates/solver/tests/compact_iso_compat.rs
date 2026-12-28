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
            seven_deuce: Default::default(),
            side_gains: Default::default(),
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
    use solver::cards::permute_card;
    use std::collections::HashMap;

    let spot = make_spot("TsTh7s", 0.05, 50.0);
    // Find the suit permutation that actually swaps clubs (0) <-> diamonds (1).
    let swap_cd = *spot
        .suit_perms
        .iter()
        .find(|pm| pm[0] == 1 && pm[1] == 0)
        .expect("TsTh7s must have c<->d suit permutation");

    let combo_key = |c1: u8, c2: u8| -> (u8, u8) {
        if c1 > c2 { (c1, c2) } else { (c2, c1) }
    };
    let assert_mirrored_pair = |canon: &solver::NodeView, mirror: &solver::NodeView, tag: &str| {
        assert_eq!(canon.actions.len(), mirror.actions.len(), "{tag}: action len");
        assert!(canon.actions.len() >= 2, "{tag}: expected >= 2 actions");
        for (a, b) in canon.actions.iter().zip(mirror.actions.iter()) {
            assert_eq!(a.label, b.label, "{tag}: action label");
            assert_eq!(a.amount, b.amount, "{tag}: action amount");
        }
        for p in 0..2 {
            let ch = &canon.players[p].hands;
            let mh = &mirror.players[p].hands;
            assert_eq!(ch.len(), mh.len(), "{tag} p{p}: hand count");
            assert!(!ch.is_empty(), "{tag} p{p}: empty hands");
            let by_key: HashMap<(u8, u8), _> = mh
                .iter()
                .map(|h| (combo_key(h.c1, h.c2), h))
                .collect();
            let mut n_strat = 0usize;
            let mut n_ev = 0usize;
            for hc in ch {
                let k = combo_key(permute_card(hc.c1, &swap_cd), permute_card(hc.c2, &swap_cd));
                let hm = by_key
                    .get(&k)
                    .unwrap_or_else(|| panic!("{tag} p{p}: missing permuted combo {k:?}"));
                if hc.reach > 1e-5 {
                    if let (Some(sc), Some(sm)) = (&hc.strategy, &hm.strategy) {
                        assert_eq!(sc.len(), canon.actions.len());
                        assert_eq!(sc.len(), sm.len());
                        for (&x, &y) in sc.iter().zip(sm.iter()) {
                            assert!(x.is_finite() && y.is_finite());
                            assert!((x - y).abs() < 3e-2, "{tag} p{p} {k:?}: strat {x} vs {y}");
                        }
                        n_strat += 1;
                    }
                }
                if let (Some(ec), Some(em)) = (hc.ev, hm.ev) {
                    assert!(ec.is_finite() && em.is_finite());
                    if hc.reach > 1e-5 && hc.valid > 1e-5 {
                        assert!((ec - em).abs() < 0.15, "{tag} p{p} {k:?}: EV {ec} vs {em}");
                        n_ev += 1;
                    }
                }
            }
            assert!(n_ev > 0, "{tag} p{p}: no valid EV samples checked");
            if canon.player == Some(p as u8) {
                assert!(n_strat > 0, "{tag} p{p}: no valid strategy samples checked");
            }
        }
    };

    let root_path: Vec<PathStep> = vec![];
    // On TsTh7s, 2c is canonical and 2d is its real c<->d mirrored twin;
    // 2c->3c and 2d->3d form a legal 2-deal mirrored river pair.
    let turn_canon = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card { card: "2c".to_string() },
    ];
    let turn_mirrored = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card { card: "2d".to_string() },
    ];
    let river_canon = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card { card: "2c".to_string() },
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card { card: "3c".to_string() },
    ];
    let river_mirrored = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card { card: "2d".to_string() },
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card { card: "3d".to_string() },
    ];

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    for (src_label, src_storage, dst_storage) in [
        ("cmp_to_f32", Storage::Compressed, Storage::F32),
        ("f32_to_cmp", Storage::F32, Storage::Compressed),
    ] {
        let mut solver = Solver::with_storage(spot.clone(), src_storage);
        assert!(solver.has_compact_iso());
        for _ in 0..12 {
            solver.iterate();
        }
        let orig_root = solver.node_view(&root_path).expect("orig root");
        let orig_canon = solver.node_view(&turn_canon).expect("orig 2c");
        let orig_mirror = solver.node_view(&turn_mirrored).expect("orig 2d");
        let orig_rc = solver.node_view(&river_canon).expect("orig 2c->3c");
        let orig_rm = solver.node_view(&river_mirrored).expect("orig 2d->3d");
        let orig_iter = solver.iteration;
        assert_mirrored_pair(&orig_canon, &orig_mirror, &format!("{src_label}/orig_turn"));
        assert_mirrored_pair(&orig_rc, &orig_rm, &format!("{src_label}/orig_river"));

        // Reference uninterrupted continuation (+3 more iterations) for Full save check.
        let mut uninterrupted = solver.fork().expect("uninterrupted fork");
        for _ in 0..3 {
            uninterrupted.iterate();
        }
        let unint_expl = uninterrupted.exploitability();

        for (name, mode, has_full_regrets) in [
            ("full", SaveMode::Full, true),
            ("small", SaveMode::Small, false),
            ("compact", SaveMode::Compact, false),
            ("small_compact", SaveMode::SmallCompact, false),
        ] {
            let path = tmp_dir
                .join(format!("gtopen_ci_compat_{pid}_{src_label}_{name}.gto"))
                .to_string_lossy()
                .into_owned();
            solver.save_v4(&path, mode, |_| {}).expect("save_v4");
            let mut loaded =
                Solver::load_with_storage(&path, dst_storage).expect("load_with_storage");
            assert_eq!(
                loaded.iteration, orig_iter,
                "{src_label}/{name}: iteration mismatch"
            );

            let lr = loaded.node_view(&root_path).expect("loaded root");
            let lc = loaded.node_view(&turn_canon).expect("loaded 2c");
            let lm = loaded.node_view(&turn_mirrored).expect("loaded 2d");
            assert_mirrored_pair(&lc, &lm, &format!("{src_label}/{name}/loaded_turn"));

            // Full and Compact store river strategies directly; Small and SmallCompact
            // recover rivers on-demand via river re-solve without regrets.
            let lrc = loaded.node_view(&river_canon).expect("loaded 2c->3c");
            let lrm = loaded.node_view(&river_mirrored).expect("loaded 2d->3d");
            assert_mirrored_pair(&lrc, &lrm, &format!("{src_label}/{name}/loaded_river"));

            // Verify hand-aligned root and mirrored 2d strategies & EVs vs original.
            for (tag, ov, lv) in [
                ("root", &orig_root, &lr),
                ("turn_2c", &orig_canon, &lc),
                ("turn_2d", &orig_mirror, &lm),
            ] {
                for p in 0..2 {
                    assert_eq!(ov.players[p].hands.len(), lv.players[p].hands.len());
                    let (mut ev_o, mut w_o) = (0.0f64, 0.0f64);
                    let (mut ev_l, mut w_l) = (0.0f64, 0.0f64);
                    for (ha, hb) in ov.players[p].hands.iter().zip(lv.players[p].hands.iter()) {
                        assert_eq!(ha.combo, hb.combo, "{src_label}/{name}/{tag} p{p}: hand order");
                        if ha.reach > 1e-5 {
                            if let (Some(sa), Some(sb)) = (&ha.strategy, &hb.strategy) {
                                assert_eq!(sa.len(), sb.len());
                                for (&x, &y) in sa.iter().zip(sb.iter()) {
                                    assert!(x.is_finite() && y.is_finite());
                                    assert!(
                                        (x - y).abs() < 3e-2,
                                        "{src_label}/{name}/{tag} p{p} {}: strat {x} vs {y}",
                                        ha.combo
                                    );
                                }
                            }
                        }
                        if let Some(ev) = ha.ev {
                            let w = ha.reach as f64 * ha.valid as f64;
                            ev_o += w * ev as f64;
                            w_o += w;
                        }
                        if let Some(ev) = hb.ev {
                            let w = hb.reach as f64 * hb.valid as f64;
                            ev_l += w * ev as f64;
                            w_l += w;
                        }
                    }
                    assert!(w_o > 0.0 && w_l > 0.0);
                    let d_ev = (ev_o / w_o - ev_l / w_l).abs();
                    assert!(d_ev < 0.15, "{src_label}/{name}/{tag} p{p}: EV diff {d_ev}");
                }
            }

            // Full saves carry regrets and support exact full continuation; compare
            // +3 resumed iterations against the uninterrupted solve.
            if has_full_regrets {
                for _ in 0..3 {
                    loaded.iterate();
                }
                assert_eq!(loaded.iteration, orig_iter + 3);
                let resumed_expl = loaded.exploitability();
                assert!(resumed_expl.is_finite() && resumed_expl >= 0.0);
                assert!(
                    (resumed_expl - unint_expl).abs() < 0.25,
                    "{src_label}/{name}: resumed expl {resumed_expl} vs uninterrupted {unint_expl}"
                );
            }
            let _ = std::fs::remove_file(&path);
        }
    }
}
