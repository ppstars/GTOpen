use std::{
    sync::Arc,
    time::Instant,
};

use solver::{
    icm::postflop::PostflopIcm,
    parse_sizes,
    query::{LockMode, PathStep},
    save::{SaveMode, SaveProgress},
    Solver, Spot, SpotConfig, Storage, StreetSizing, TreeConfig,
};

fn make_flop_spot(icm: Option<PostflopIcm>) -> Arc<Spot> {
    let sizing = StreetSizing {
        bet: parse_sizes("50").unwrap(),
        raise: parse_sizes("a").unwrap(),
        donk: vec![],
    };
    let tree = TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
        starting_pot: 20.0,
        effective_stack: 40.0,
        rake_pct: if icm.is_some() { 0.0 } else { 0.05 },
        rake_cap: if icm.is_some() { 0.0 } else { 5.0 },
        oop: [sizing.clone(), sizing.clone(), sizing.clone()],
        ip: [sizing.clone(), sizing.clone(), sizing],
        allin_threshold: 0.85,
        add_allin: false,
        max_raises: 2,
        carry_aggressor_through_checks: None,
        icm,
    };
    let config = SpotConfig {
        // Two-tone board has suit isomorphism between the two off-board suits (c <-> h)!
        board: "AsKd7s".to_string(),
        range_oop: "AA,KK,QQ,AK,AQ,KQs,QJs".to_string(),
        range_ip: "AA,KK,QQ,JJ,AK,AQ,KQs,JTs".to_string(),
        tree,
    };
    Arc::new(Spot::new(config).expect("valid flop spot"))
}

fn temp_path(name: &str) -> String {
    let mut p = std::env::temp_dir();
    p.push(format!("gtopen_test_{}_{}.gto", std::process::id(), name));
    p.to_string_lossy().into_owned()
}

fn avg_range_ev(view: &solver::NodeView, p: usize) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for h in &view.players[p].hands {
        if let Some(ev) = h.ev {
            let w = h.reach as f64 * h.valid as f64;
            if w > 0.0 {
                num += w * ev as f64;
                den += w;
            }
        }
    }
    assert!(den > 1e-9, "player {p} has no positive reach*valid mass");
    num / den
}

fn max_strat_diff(a: &solver::NodeView, b: &solver::NodeView, p: usize) -> f32 {
    let mut max_d = 0.0f32;
    for (ha, hb) in a.players[p].hands.iter().zip(b.players[p].hands.iter()) {
        if ha.reach <= 1e-5 {
            continue;
        }
        if let (Some(sa), Some(sb)) = (&ha.strategy, &hb.strategy) {
            for (x, y) in sa.iter().zip(sb.iter()) {
                max_d = max_d.max((x - y).abs());
            }
        }
    }
    max_d
}

#[test]
fn full_save_v4_roundtrip_size_and_fidelity() {
    let spot = make_flop_spot(None);
    assert!(
        spot.suit_perms.len() > 1,
        "test board should have non-trivial suit isomorphism"
    );

    let mut solver = Solver::with_storage(spot.clone(), Storage::Compressed);
    solver.positions = Some(["BB".to_string(), "BTN".to_string()]);
    for _ in 0..60 {
        solver.iterate();
    }
    // Add a node lock on root so we verify lock preservation too.
    solver
        .lock_node(&[], LockMode::Freeze, "Flop root".to_string())
        .expect("lock root");

    let path_v4 = temp_path("full_v4");
    let path_v2 = temp_path("full_v2");

    // Save v4 WITHOUT calling ensure_symmetric()!
    let mut progress_log: Vec<SaveProgress> = Vec::new();
    let v4_bytes = solver
        .save_v4(&path_v4, SaveMode::Full, |p| progress_log.push(p))
        .expect("save_v4 Full");

    assert!(
        progress_log.iter().any(|p| p.phase == "header"),
        "expected header phase"
    );
    assert!(
        progress_log.iter().any(|p| p.phase == "arenas"),
        "expected arenas phase"
    );
    let last = progress_log.last().expect("progress events");
    assert_eq!(last.phase, "finish");
    assert_eq!(last.bytes_written, v4_bytes);
    assert_eq!(last.nodes_done, last.nodes_total);
    assert!(last.nodes_total > 0);

    // Compare against legacy v2 save size.
    solver.save(&path_v2).expect("legacy save");
    let v2_bytes = std::fs::metadata(&path_v2).unwrap().len();
    let v4_disk_bytes = std::fs::metadata(&path_v4).unwrap().len();
    assert_eq!(v4_bytes, v4_disk_bytes);
    eprintln!(
        "[full_v4] legacy v2: {} bytes ({:.2} MB) -> v4 Full: {} bytes ({:.2} MB) ({:.1}x smaller)",
        v2_bytes,
        v2_bytes as f64 / 1e6,
        v4_bytes,
        v4_bytes as f64 / 1e6,
        v2_bytes as f64 / v4_bytes as f64
    );
    assert!(
        v4_bytes * 4 < v2_bytes,
        "expected v4 Full ({v4_bytes}) to be >4x smaller than v2 ({v2_bytes})"
    );

    // Load back into both Compressed and F32 storage and check fidelity.
    for storage in [Storage::Compressed, Storage::F32] {
        let loaded = Solver::load_with_storage(&path_v4, storage).expect("load v4 Full");
        assert!(!loaded.is_small_save);
        assert_eq!(loaded.iteration, solver.iteration);
        assert_eq!(loaded.positions, solver.positions);
        assert_eq!(loaded.use_isomorphism, solver.use_isomorphism);
        assert_eq!(loaded.locks.len(), 1);
        assert_eq!(loaded.lock_labels.get(&0).map(String::as_str), Some("Flop root"));

        // Check Flop root, a non-canonical Turn card (2h vs 2c), and a River card.
        let paths: Vec<Vec<PathStep>> = vec![
            vec![],
            vec![
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "2h".to_string(),
                },
            ],
            vec![
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "2h".to_string(),
                },
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "3c".to_string(),
                },
            ],
        ];
        for path in &paths {
            let orig_v = solver.node_view(path).expect("orig view");
            let load_v = loaded.node_view(path).expect("loaded view");
            let ev_diff_0 = (avg_range_ev(&orig_v, 0) - avg_range_ev(&load_v, 0)).abs();
            let ev_diff_1 = (avg_range_ev(&orig_v, 1) - avg_range_ev(&load_v, 1)).abs();
            assert!(
                ev_diff_0 < 1e-2 && ev_diff_1 < 1e-2,
                "EV mismatch on {path:?}: OOP {ev_diff_0}, IP {ev_diff_1}"
            );
            if let Some(p) = orig_v.player {
                let sd = max_strat_diff(&orig_v, &load_v, p as usize);
                assert!(sd < 1e-3, "strategy mismatch {sd} on {path:?}");
            }
        }
    }

    let _ = std::fs::remove_file(&path_v4);
    let _ = std::fs::remove_file(&path_v2);
}

#[test]
fn full_save_v4_preserves_icm() {
    let icm = PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: Some(vec![40.0, 60.0]),
        others: vec![35.0],
        field_groups: vec![],
        bounties: None,
    };
    let spot = make_flop_spot(Some(icm.clone()));
    let mut solver = Solver::with_storage(spot, Storage::F32);
    for _ in 0..30 {
        solver.iterate();
    }
    solver.ensure_symmetric();

    let path = temp_path("icm_v4");
    solver
        .save_v4(&path, SaveMode::Full, |_| {})
        .expect("save_v4 ICM");
    let loaded = Solver::load_with_storage(&path, Storage::Compressed).expect("load ICM v4");
    assert_eq!(loaded.spot.config.tree.icm, Some(icm));
    let orig_v = solver.node_view(&[]).unwrap();
    let load_v = loaded.node_view(&[]).unwrap();
    assert!((avg_range_ev(&orig_v, 0) - avg_range_ev(&load_v, 0)).abs() < 2e-2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn small_save_v4_roundtrip_and_on_demand_river() {
    let spot = make_flop_spot(None);
    let mut solver = Solver::with_storage(spot, Storage::Compressed);
    for _ in 0..80 {
        solver.iterate();
    }
    solver.ensure_symmetric();

    let path_full = temp_path("cmp_full_v4");
    let path_small = temp_path("cmp_small_v4");

    let full_bytes = solver
        .save_v4(&path_full, SaveMode::Full, |_| {})
        .expect("save Full v4");
    let mut small_progress = Vec::new();
    let small_bytes = solver
        .save_v4(&path_small, SaveMode::Small, |p| small_progress.push(p))
        .expect("save Small v4");

    assert!(
        small_progress.iter().any(|p| p.phase == "turn_evs"),
        "expected turn_evs phase in Small Save"
    );
    eprintln!(
        "[small_v4] Full v4: {} bytes ({:.2} MB) -> Small v4: {} bytes ({:.2} MB) ({:.1}x smaller)",
        full_bytes,
        full_bytes as f64 / 1e6,
        small_bytes,
        small_bytes as f64 / 1e6,
        full_bytes as f64 / small_bytes as f64
    );
    assert!(
        small_bytes < full_bytes,
        "expected Small Save ({small_bytes}) < Full Save ({full_bytes})"
    );

    let mut loaded = Solver::load_with_storage(&path_small, Storage::Compressed)
        .expect("load Small v4");
    assert!(loaded.is_small_save);
    assert!(loaded.turn_leaf_evs.is_some());

    // 1. Flop root & non-canonical Turn card strategies and EVs match full solve closely.
    let flop_orig = solver.node_view(&[]).unwrap();
    let flop_small = loaded.node_view(&[]).unwrap();
    assert!(
        (avg_range_ev(&flop_orig, 0) - avg_range_ev(&flop_small, 0)).abs() < 1e-2,
        "Flop OOP EV mismatch: {} vs {}",
        avg_range_ev(&flop_orig, 0),
        avg_range_ev(&flop_small, 0)
    );
    assert!(
        (avg_range_ev(&flop_orig, 1) - avg_range_ev(&flop_small, 1)).abs() < 1e-2,
        "Flop IP EV mismatch"
    );
    assert!(max_strat_diff(&flop_orig, &flop_small, 0) < 1e-3);

    let turn_path = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card {
            card: "2h".to_string(),
        },
    ];
    let turn_orig = solver.node_view(&turn_path).unwrap();
    let turn_small = loaded.node_view(&turn_path).unwrap();
    assert!(
        (avg_range_ev(&turn_orig, 0) - avg_range_ev(&turn_small, 0)).abs() < 1e-2,
        "Turn OOP EV mismatch: {} vs {}",
        avg_range_ev(&turn_orig, 0),
        avg_range_ev(&turn_small, 0)
    );
    assert!(max_strat_diff(&turn_orig, &turn_small, 0) < 1e-3);

    // 2. Query a specific River card -> triggers on-demand CPU re-solve (< 500ms).
    let river_path = vec![
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card {
            card: "2h".to_string(),
        },
        PathStep::Action { index: 0 },
        PathStep::Action { index: 0 },
        PathStep::Card {
            card: "3c".to_string(),
        },
    ];
    let t0 = Instant::now();
    let river_small = loaded.node_view(&river_path).expect("on-demand river view");
    let first_ms = t0.elapsed().as_millis();

    let t1 = Instant::now();
    let river_cached = loaded.node_view(&river_path).expect("cached river view");
    let cached_ms = t1.elapsed().as_millis();

    eprintln!(
        "[river_solve] first query: {} ms, cached query: {} ms",
        first_ms, cached_ms
    );
    assert!(
        first_ms < 500,
        "first river re-solve took {first_ms}ms (limit 500ms)"
    );
    assert!(
        cached_ms < 10,
        "cached river query took {cached_ms}ms (expected instant)"
    );

    let river_orig = solver.node_view(&river_path).unwrap();
    let orig_ev0 = avg_range_ev(&river_orig, 0);
    let small_ev0 = avg_range_ev(&river_small, 0);
    let cached_ev0 = avg_range_ev(&river_cached, 0);
    assert!((small_ev0 - cached_ev0).abs() < 1e-6);
    assert!(
        (orig_ev0 - small_ev0).abs() < 0.25,
        "River EV mismatch vs full solve: orig {orig_ev0:.4} vs re-solved {small_ev0:.4}"
    );
    assert_eq!(river_small.history.len(), river_orig.history.len());
    assert_eq!(river_small.actions.len(), river_orig.actions.len());

    // Stepping into an action on the cached river is also instant.
    let mut river_after_check = river_path.clone();
    river_after_check.push(PathStep::Action { index: 0 });
    let t2 = Instant::now();
    let river_ip = loaded
        .node_view(&river_after_check)
        .expect("river IP action view");
    let step_ms = t2.elapsed().as_millis();
    assert!(step_ms < 10, "river action step took {step_ms}ms");
    assert_eq!(river_ip.player, Some(1));

    // Exploit view on the river works cleanly.
    let expl = loaded
        .exploit_view(&river_path, 0)
        .expect("river exploit_view");
    assert!(expl.avg_br_ev.is_some());
    assert!(expl.avg_cur_ev.is_some());
    assert!(expl.avg_gain.is_some());
    assert!(
        expl.avg_gain.unwrap() < 0.15,
        "re-solved river should have low exploitability, got gain {}",
        expl.avg_gain.unwrap()
    );

    // 3. Graceful EV fallback when turn_leaf_evs is None (e.g., Pio .cfr Small Save).
    loaded.turn_leaf_evs = None;
    let flop_no_ev = loaded.node_view(&[]).expect("flop without turn_leaf_evs");
    assert!(flop_no_ev.players[0].hands.iter().any(|h| h.strategy.is_some()));
    assert!(flop_no_ev.players[0].hands.iter().any(|h| h.eq.is_some()));
    assert!(flop_no_ev.players[0].hands.iter().all(|h| h.ev.is_none()));
    // River still re-solves cleanly even without turn_leaf_evs!
    let river_still_works = loaded.node_view(&river_path).expect("river still works");
    assert!(river_still_works.players[0].hands.iter().any(|h| h.ev.is_some()));

    let _ = std::fs::remove_file(&path_full);
    let _ = std::fs::remove_file(&path_small);
}

#[test]
fn legacy_v2_and_v3_still_load() {
    // Legacy GTOSOLVE2 (chip-EV)
    let spot = make_flop_spot(None);
    let mut solver = Solver::with_storage(spot, Storage::F32);
    for _ in 0..10 {
        solver.iterate();
    }
    let path_v2 = temp_path("legacy_v2");
    solver.save(&path_v2).expect("save v2");
    let bytes = std::fs::read(&path_v2).unwrap();
    assert!(bytes.starts_with(b"GTOSOLVE2\n"));
    let loaded_v2 = Solver::load_with_storage(&path_v2, Storage::Compressed).expect("load v2");
    assert!(!loaded_v2.is_small_save);
    assert_eq!(loaded_v2.iteration, 10);
    let _ = std::fs::remove_file(&path_v2);

    // Legacy GTOSOLVE3 (ICM)
    let icm = PostflopIcm {
        payouts: vec![60.0, 40.0],
        behind: None,
        others: vec![50.0],
        field_groups: vec![],
        bounties: None,
    };
    let spot_icm = make_flop_spot(Some(icm));
    let mut solver_icm = Solver::with_storage(spot_icm, Storage::F32);
    for _ in 0..10 {
        solver_icm.iterate();
    }
    let path_v3 = temp_path("legacy_v3");
    solver_icm.save(&path_v3).expect("save v3");
    let bytes3 = std::fs::read(&path_v3).unwrap();
    assert!(bytes3.starts_with(b"GTOSOLVE3\n"));
    let loaded_v3 = Solver::load_with_storage(&path_v3, Storage::F32).expect("load v3");
    assert!(!loaded_v3.is_small_save);
    assert!(loaded_v3.spot.config.tree.icm.is_some());
    let _ = std::fs::remove_file(&path_v3);
}

#[test]
fn compact_full_save_v4_roundtrip_size_and_fidelity() {
    let spot = make_flop_spot(None);
    assert!(
        spot.suit_perms.len() > 1,
        "test board should have non-trivial suit isomorphism"
    );

    let mut solver = Solver::with_storage(spot.clone(), Storage::Compressed);
    solver.positions = Some(["BB".to_string(), "BTN".to_string()]);
    for _ in 0..80 {
        solver.iterate();
    }
    solver
        .lock_node(&[], LockMode::Freeze, "Flop root".to_string())
        .expect("lock root");

    let path_v2 = temp_path("cmp_compact_v2");
    let path_full = temp_path("cmp_compact_full");
    let path_compact = temp_path("cmp_compact");
    let path_small = temp_path("cmp_compact_small");

    // Save Compact BEFORE calling ensure_symmetric() to verify iso-folded streaming.
    let mut progress_log: Vec<SaveProgress> = Vec::new();
    let compact_bytes = solver
        .save_v4(&path_compact, SaveMode::Compact, |p| progress_log.push(p))
        .expect("save_v4 Compact");

    assert!(progress_log.iter().any(|p| p.phase == "header"));
    assert!(progress_log.iter().any(|p| p.phase == "arenas"));
    let last = progress_log.last().expect("progress events");
    assert_eq!(last.phase, "finish");
    assert_eq!(last.bytes_written, compact_bytes);
    assert_eq!(last.nodes_done, last.nodes_total);
    assert!(last.nodes_total > 0);
    assert_eq!(
        compact_bytes,
        std::fs::metadata(&path_compact).unwrap().len()
    );

    let full_bytes = solver
        .save_v4(&path_full, SaveMode::Full, |_| {})
        .expect("save_v4 Full");
    let small_bytes = solver
        .save_v4(&path_small, SaveMode::Small, |_| {})
        .expect("save_v4 Small");
    solver.save(&path_v2).expect("legacy save");
    let v2_bytes = std::fs::metadata(&path_v2).unwrap().len();

    eprintln!(
        "[compact_v4] v2: {:.2} MB -> Full v4: {:.2} MB -> Compact v4: {:.2} MB ({:.1}x vs Full, {:.1}x vs v2) -> Small v4: {:.2} MB",
        v2_bytes as f64 / 1e6,
        full_bytes as f64 / 1e6,
        compact_bytes as f64 / 1e6,
        full_bytes as f64 / compact_bytes as f64,
        v2_bytes as f64 / compact_bytes as f64,
        small_bytes as f64 / 1e6,
    );
    assert!(
        compact_bytes * 2 < full_bytes,
        "expected Compact v4 ({compact_bytes}) to be >2x smaller than Full v4 ({full_bytes})"
    );
    assert!(
        small_bytes < compact_bytes,
        "expected Small v4 ({small_bytes}) < Compact Full v4 ({compact_bytes})"
    );

    // Reload into both Compressed and F32 storage and verify accuracy on all streets.
    for storage in [Storage::Compressed, Storage::F32] {
        let loaded =
            Solver::load_with_storage(&path_compact, storage).expect("load Compact v4");
        assert!(!loaded.is_small_save);
        assert_eq!(loaded.iteration, solver.iteration);
        assert_eq!(loaded.positions, solver.positions);
        assert_eq!(loaded.use_isomorphism, solver.use_isomorphism);
        assert_eq!(loaded.locks.len(), 1);
        assert_eq!(
            loaded.lock_labels.get(&0).map(String::as_str),
            Some("Flop root")
        );

        let flop_turn_paths: Vec<Vec<PathStep>> = vec![
            vec![],
            vec![
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "2h".to_string(),
                },
            ],
        ];
        for path in &flop_turn_paths {
            let orig_v = solver.node_view(path).expect("orig flop/turn");
            let load_v = loaded.node_view(path).expect("loaded flop/turn");
            let ev_diff_0 = (avg_range_ev(&orig_v, 0) - avg_range_ev(&load_v, 0)).abs();
            let ev_diff_1 = (avg_range_ev(&orig_v, 1) - avg_range_ev(&load_v, 1)).abs();
            assert!(
                ev_diff_0 < 1e-2 && ev_diff_1 < 1e-2,
                "Flop/Turn EV mismatch on {path:?}: OOP {ev_diff_0}, IP {ev_diff_1}"
            );
            if let Some(p) = orig_v.player {
                let sd = max_strat_diff(&orig_v, &load_v, p as usize);
                assert!(sd < 1e-3, "Flop/Turn strategy mismatch {sd} on {path:?}");
            }
        }

        let river_paths: Vec<Vec<PathStep>> = vec![
            vec![
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "2h".to_string(),
                },
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "3c".to_string(),
                },
            ],
            vec![
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "2h".to_string(),
                },
                PathStep::Action { index: 0 },
                PathStep::Action { index: 0 },
                PathStep::Card {
                    card: "3c".to_string(),
                },
                PathStep::Action { index: 0 },
            ],
        ];
        for path in &river_paths {
            let orig_v = solver.node_view(path).expect("orig river");
            let load_v = loaded.node_view(path).expect("loaded river");
            let ev_diff_0 = (avg_range_ev(&orig_v, 0) - avg_range_ev(&load_v, 0)).abs();
            let ev_diff_1 = (avg_range_ev(&orig_v, 1) - avg_range_ev(&load_v, 1)).abs();
            assert!(
                ev_diff_0 < 5e-2 && ev_diff_1 < 5e-2,
                "River EV mismatch on {path:?}: OOP {ev_diff_0}, IP {ev_diff_1}"
            );
            if let Some(p) = orig_v.player {
                let sd = max_strat_diff(&orig_v, &load_v, p as usize);
                assert!(sd < 5e-3, "River strategy mismatch {sd} on {path:?}");
            }
        }

        let expl = loaded
            .exploit_view(&river_paths[0], 0)
            .expect("exploit_view on Compact river");
        assert!(expl.avg_br_ev.is_some());
        assert!(expl.avg_cur_ev.is_some());
        assert!(expl.avg_gain.is_some());
    }

    // Dead-branch pruning safety: force Flop root 100% Check (action 0), so Bet subtree has zero reach.
    let mut dead_solver = Solver::with_storage(spot.clone(), Storage::Compressed);
    let root_na = spot.tree.nodes[0].num_children as usize;
    let mut always_check = vec![0.0f32; root_na];
    always_check[0] = 1.0;
    dead_solver
        .lock_node(
            &[],
            LockMode::Range {
                freqs: always_check,
            },
            "Always check".to_string(),
        )
        .expect("lock always check");
    for _ in 0..10 {
        dead_solver.iterate();
    }
    let path_dead = temp_path("cmp_compact_dead");
    dead_solver
        .save_v4(&path_dead, SaveMode::Compact, |_| {})
        .expect("save Compact with dead branch");
    let loaded_dead =
        Solver::load_with_storage(&path_dead, Storage::Compressed).expect("load dead Compact");
    // Querying into the dead Bet -> Call -> 2c -> x -> x -> 3d river branch should not panic or NaN.
    let dead_river_view = loaded_dead
        .node_view(&[
            PathStep::Action { index: 1 },
            PathStep::Action { index: 1 },
            PathStep::Card {
                card: "2c".to_string(),
            },
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card {
                card: "3d".to_string(),
            },
        ])
        .expect("dead river query stays valid");
    assert!(dead_river_view.actions.len() >= 2);
    let _ = std::fs::remove_file(&path_dead);

    // ICM preservation under Compact mode.
    let icm = PostflopIcm {
        payouts: vec![50.0, 30.0, 20.0],
        behind: Some(vec![40.0, 60.0]),
        others: vec![35.0],
        field_groups: vec![],
        bounties: None,
    };
    let spot_icm = make_flop_spot(Some(icm.clone()));
    let mut solver_icm = Solver::with_storage(spot_icm, Storage::F32);
    for _ in 0..30 {
        solver_icm.iterate();
    }
    let path_icm = temp_path("cmp_compact_icm");
    solver_icm
        .save_v4(&path_icm, SaveMode::Compact, |_| {})
        .expect("save Compact ICM");
    let loaded_icm =
        Solver::load_with_storage(&path_icm, Storage::Compressed).expect("load Compact ICM");
    assert_eq!(loaded_icm.spot.config.tree.icm, Some(icm));
    let orig_icm_v = solver_icm.node_view(&[]).unwrap();
    let load_icm_v = loaded_icm.node_view(&[]).unwrap();
    assert!((avg_range_ev(&orig_icm_v, 0) - avg_range_ev(&load_icm_v, 0)).abs() < 2e-2);
    let _ = std::fs::remove_file(&path_icm);

    let _ = std::fs::remove_file(&path_v2);
    let _ = std::fs::remove_file(&path_full);
    let _ = std::fs::remove_file(&path_compact);
    let _ = std::fs::remove_file(&path_small);
}

#[test]
fn small_compact_preserves_custom_lines_and_turn_values() {
    use solver::tree::LineOp;
    let mut config = make_flop_spot(None).config.clone();
    config.board = "AsKd7s2h".into();
    let lines = [
        LineOp::Add(vec![7, 7, 12, 12]),
        LineOp::Add(vec![7, 17, 17]),
        LineOp::Remove(vec![7, 17]),
    ];
    let spot = Spot::new_with_lines(config, &lines, None).unwrap();
    let mut solver = Solver::with_storage(Arc::new(spot), Storage::Compressed);
    for _ in 0..5 {
        solver.iterate();
    }
    let full = temp_path("custom_full");
    let small = temp_path("custom_small");
    solver.save_v4(&full, SaveMode::Compact, |_| {}).unwrap();
    let source = Solver::load_compact(&full).unwrap();
    assert_eq!(source.spot.lines, lines);
    source.save_v4(&small, SaveMode::SmallCompact, |_| {}).unwrap();
    assert!(Solver::load_compact(&small).is_err());
    let loaded = Solver::load(&small).unwrap();
    assert!(loaded.is_small_save);
    assert!(!loaded.turn_leaf_evs.as_ref().unwrap().is_empty());
    assert_eq!(loaded.spot.lines, lines);
    assert_eq!(loaded.spot.tree.actions, solver.spot.tree.actions);
    std::fs::remove_file(full).unwrap();
    std::fs::remove_file(small).unwrap();
}
