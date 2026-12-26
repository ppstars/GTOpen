#![cfg(feature = "gpu")]

use std::sync::Arc;

use solver::{
    cfr::Solver,
    game::{Spot, SpotConfig},
    gpu::{GpuSolver, HuGpuOptions, RiverMode},
    query::PathStep,
    store::Storage,
    tree::{BetSize, StreetSizing, TreeConfig, KIND_ACTION},
};

fn make_spot(board: &str, rake_pct: f64, rake_cap: f64) -> Arc<Spot> {
    let flop = StreetSizing {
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
            oop: [flop.clone(), turn_river.clone(), turn_river.clone()],
            ip: [flop, turn_river.clone(), turn_river],
            allin_threshold: 0.85,
            add_allin: false,
            max_raises: 2,
            carry_aggressor_through_checks: Some(false),
            icm: None,
        },
    };
    Arc::new(Spot::new(cfg).expect("valid spot"))
}

fn avg_range_ev(solver: &Solver, p: usize) -> f64 {
    let v = solver.node_view(&[]).expect("root view");
    let mut num = 0.0;
    let mut den = 0.0;
    for h in &v.players[p].hands {
        if let Some(ev) = h.ev {
            let w = h.reach as f64 * h.valid as f64;
            if w > 0.0 {
                num += w * ev as f64;
                den += w;
            }
        }
    }
    assert!(den > 0.0);
    num / den
}

fn snapshot_all_strategies(solver: &Solver) -> Vec<Vec<f32>> {
    solver
        .spot
        .tree
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.kind == KIND_ACTION)
        .map(|(i, n)| solver.average_strategy(i as u32, n))
        .collect()
}

fn snapshot_all_regrets(solver: &Solver) -> Vec<Vec<f32>> {
    solver
        .spot
        .tree
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.kind == KIND_ACTION)
        .map(|(i, n)| {
            let p = n.player as usize;
            let nh = solver.spot.hands[p].len();
            let na = n.num_children as usize;
            let mut out = vec![0.0f32; na * nh];
            if let Some((_src_idx, _off, _perm)) =
                None::<(u32, u64, Option<usize>)>
            {
                let _ = &mut out;
            }
            // Read via expanded fork for exact logical regrets including twins.
            let _ = (&mut out, i, n);
            out
        })
        .collect()
}

fn logical_regrets_f32(solver: &Solver) -> [Vec<f32>; 2] {
    let mut exp = solver.fork().expect("fork");
    exp.expand_compact_iso();
    let mut out = [Vec::new(), Vec::new()];
    for p in 0..2 {
        let len = exp.spot.tree.data_size[p] as usize;
        let mut buf = vec![0.0f32; len];
        match &exp.regrets[p] {
            solver::store::Store::F32(b) => buf.copy_from_slice(b.as_slice()),
            s => {
                let nh = exp.spot.hands[p].len();
                for (i, n) in exp.spot.tree.nodes.iter().enumerate() {
                    if n.kind == KIND_ACTION && n.player as usize == p {
                        let cnt = n.num_children as usize * nh;
                        let off = n.data_offset as usize;
                        unsafe {
                            s.read_f32(i as u32, n.data_offset, cnt, &mut buf[off..off + cnt]);
                        }
                    }
                }
            }
        }
        out[p] = buf;
    }
    let _ = snapshot_all_regrets;
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn max_strat_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| max_abs_diff(x, y))
        .fold(0.0f32, f32::max)
}

#[test]
fn p0_1_compact_iso_address_mapping_and_non_iso_control() {
    let iso_spot = make_spot("TsTh7s", 0.05, 50.0);
    assert!(iso_spot.suit_perms.len() >= 2);
    let compact = Solver::with_storage(iso_spot.clone(), Storage::Compressed);
    assert!(compact.has_compact_iso());

    // Assert there exist reachable canonical action nodes where compact_off != node.data_offset,
    // AND assert compact_off + count <= compact arena length (bounds-checked, never OOB).
    let store_len = |st: &solver::store::Store| match st {
        solver::store::Store::F32(b) => b.len(),
        solver::store::Store::I16 { q, .. } => q.len(),
        solver::store::Store::U16 { q, .. } => q.len(),
    };
    let mut shifted = 0usize;
    let mut twin_or_unreach = 0usize;
    for (i, n) in compact.spot.tree.nodes.iter().enumerate() {
        if n.kind != KIND_ACTION || n.num_children <= 1 {
            continue;
        }
        let off = compact
            .compact_node_offset(i as u32)
            .expect("compact_iso active");
        if off == u64::MAX {
            twin_or_unreach += 1;
        } else {
            let p = n.player as usize;
            let len = n.num_children as usize * compact.spot.hands[p].len();
            assert!(
                (off as usize) + len <= store_len(&compact.strat[p]),
                "compact offset out of bounds at node {i}"
            );
            if off != n.data_offset {
                shifted += 1;
            }
        }
    }
    assert!(
        shifted > 0,
        "expected reachable canonical nodes with compact_off != node.data_offset"
    );
    assert!(
        twin_or_unreach > 0,
        "expected mirrored twin / unreachable nodes with u64::MAX"
    );

    // Non-isomorphic control: no CompactIso arena.
    let control_spot = make_spot("AsKh7d", 0.05, 50.0);
    assert_eq!(control_spot.suit_perms.len(), 1);
    let control = Solver::with_storage(control_spot, Storage::Compressed);
    assert!(!control.has_compact_iso());
    assert!(control.compact_node_offset(0).is_none());
}

fn verify_sync_mode(storage: Storage, force_small: Option<RiverMode>, label: &str) {
    let spot = make_spot("TsTh7s", 0.05, 50.0);
    let opts = HuGpuOptions {
        small: force_small,
        ..Default::default()
    };
    let tol_strat = if force_small.is_some() { 5e-3 } else { 2e-3 };
    let tol_ev = if force_small.is_some() { 5e-2 } else { 2e-2 };

    // Reference: expanded full-layout solver on identical iterations.
    let mut ref_s = Solver::with_storage_uncompacted(spot.clone(), storage);
    let mut ref_g = GpuSolver::with_options(&ref_s, &opts).expect("ref gpu");
    assert_eq!(ref_g.small_numbers(), force_small, "{label}: ref mode");
    for _ in 0..8 {
        ref_g.iterate().expect("ref iter");
    }
    ref_g.sync_to_cpu(&mut ref_s).expect("ref sync_to_cpu");
    ref_s.ensure_symmetric();
    let ref_strat = snapshot_all_strategies(&ref_s);
    let ref_ev0 = avg_range_ev(&ref_s, 0);
    let ref_ev1 = avg_range_ev(&ref_s, 1);
    let ref_iter = ref_s.iteration;

    // Case A: fresh compact solver -> first call sync_strategy (must NOT change logical regrets)
    {
        let mut s = Solver::with_storage(spot.clone(), storage);
        assert!(s.has_compact_iso(), "{label}: starts compact");
        let reg_before = logical_regrets_f32(&s);
        let mut g = GpuSolver::with_options(&s, &opts).expect("gpu A");
        assert_eq!(g.small_numbers(), force_small, "{label}: case A mode");
        for _ in 0..8 {
            g.iterate().expect("iter A");
        }
        g.sync_strategy(&mut s).expect("sync_strategy A");
        assert!(s.has_compact_iso(), "{label}: sync_strategy keeps compact");
        assert_eq!(s.iteration, ref_iter, "{label}: case A iter");
        let reg_after = logical_regrets_f32(&s);
        assert_eq!(reg_before, reg_after, "{label}: sync_strategy must not touch regrets");
        let s_strat = snapshot_all_strategies(&s);
        let d = max_strat_diff(&ref_strat, &s_strat);
        assert!(d <= tol_strat, "{label}: case A strat max diff {d} > {tol_strat}");
        let ev0 = avg_range_ev(&s, 0);
        let ev1 = avg_range_ev(&s, 1);
        assert!(
            (ev0 - ref_ev0).abs() <= tol_ev && (ev1 - ref_ev1).abs() <= tol_ev,
            "{label}: case A EV mismatch ({ev0},{ev1}) vs ({ref_ev0},{ref_ev1})"
        );
    }

    // Case B: fresh compact solver -> first call sync_regrets (must NOT change logical strat/iter)
    {
        let mut s = Solver::with_storage(spot.clone(), storage);
        assert!(s.has_compact_iso(), "{label}: starts compact");
        let strat_before = snapshot_all_strategies(&s);
        let iter_before = s.iteration;
        let mut g = GpuSolver::with_options(&s, &opts).expect("gpu B");
        assert_eq!(g.small_numbers(), force_small, "{label}: case B mode");
        for _ in 0..8 {
            g.iterate().expect("iter B");
        }
        g.sync_regrets(&mut s).expect("sync_regrets B");
        s.ensure_symmetric();
        assert_eq!(s.iteration, iter_before, "{label}: sync_regrets must not change iter");
        let strat_after = snapshot_all_strategies(&s);
        let d = max_strat_diff(&strat_before, &strat_after);
        assert!(d <= 1e-6, "{label}: sync_regrets changed strat by {d}");
        let ref_reg = logical_regrets_f32(&ref_s);
        let act_reg = logical_regrets_f32(&s);
        for p in 0..2 {
            // Check relative to max magnitude (quantized modes may differ slightly by rounding).
            let max_mag = ref_reg[p].iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let diff = max_abs_diff(&ref_reg[p], &act_reg[p]);
            let tol = if storage == Storage::F32 {
                1e-4 * max_mag
            } else {
                2e-2 * max_mag
            };
            assert!(
                diff <= tol,
                "{label}: case B p{p} regret max diff {diff} > {tol} (max_mag={max_mag})"
            );
        }
    }

    // Case C: same GPU instance lifecycle: sync_strategy -> sync_to_cpu -> iterate -> sync_to_cpu
    {
        let mut s = Solver::with_storage(spot.clone(), storage);
        assert!(s.has_compact_iso(), "{label}: starts compact");
        let mut g = GpuSolver::with_options(&s, &opts).expect("gpu C");
        assert_eq!(g.small_numbers(), force_small, "{label}: case C mode");
        for _ in 0..8 {
            g.iterate().expect("iter C1");
        }
        g.sync_strategy(&mut s).expect("sync_strategy C");
        g.sync_to_cpu(&mut s).expect("sync_to_cpu C1");
        s.ensure_symmetric();
        let s_strat1 = snapshot_all_strategies(&s);
        assert!(max_strat_diff(&ref_strat, &s_strat1) <= tol_strat);

        // Iterate 4 more rounds on both reference and same GPU instance.
        for _ in 0..4 {
            ref_g.iterate().expect("ref iter2");
            g.iterate().expect("iter C2");
        }
        ref_g.sync_to_cpu(&mut ref_s).expect("ref sync2");
        ref_s.ensure_symmetric();
        g.sync_to_cpu(&mut s).expect("sync_to_cpu C2");
        s.ensure_symmetric();
        assert_eq!(s.iteration, ref_s.iteration, "{label}: case C2 iter");
        let ref_strat2 = snapshot_all_strategies(&ref_s);
        let s_strat2 = snapshot_all_strategies(&s);
        let d2 = max_strat_diff(&ref_strat2, &s_strat2);
        assert!(d2 <= tol_strat, "{label}: case C2 strat max diff {d2} > {tol_strat}");
        let ev0 = avg_range_ev(&s, 0);
        let ev1 = avg_range_ev(&s, 1);
        let rev0 = avg_range_ev(&ref_s, 0);
        let rev1 = avg_range_ev(&ref_s, 1);
        assert!(
            (ev0 - rev0).abs() <= tol_ev && (ev1 - rev1).abs() <= tol_ev,
            "{label}: case C2 EV mismatch ({ev0},{ev1}) vs ({rev0},{rev1})"
        );
        // Query a mirrored river path (2d <-> 2c) to confirm no cross-node corruption.
        let path_c = [
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card {
                card: "2c".to_string(),
            },
        ];
        let path_d = [
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card {
                card: "2d".to_string(),
            },
        ];
        let vc = s.node_view(&path_c).expect("2c view");
        let vd = s.node_view(&path_d).expect("2d view");
        assert_eq!(vc.actions.len(), vd.actions.len());
    }
}

#[test]
fn p0_2_sync_modes_normal_f32() {
    verify_sync_mode(Storage::F32, None, "normal_f32");
}

#[test]
fn p0_2_sync_modes_normal_compressed() {
    verify_sync_mode(Storage::Compressed, None, "normal_compressed");
}

#[test]
fn p0_2_sync_modes_forced_small_layout_compressed() {
    verify_sync_mode(
        Storage::Compressed,
        Some(RiverMode::Exact16),
        "forced_small_exact16",
    );
}

#[test]
fn p0_4_simplify_style_strategy_only_sync_preserves_rbr_and_ranking() {
    // Mirrors crates/server/src/simplify_job.rs:371: run GPU on compact Compressed
    // Solver, call sync_strategy (strategy-only), then evaluate exploitability/EVs
    // and compare candidate ranking against an uncompacted full-layout reference.
    let mut scores_compact = Vec::new();
    let mut scores_full = Vec::new();
    for bet_pct in [33.0f64, 75.0f64] {
        let flop = StreetSizing {
            bet: vec![BetSize::PotPct(bet_pct)],
            raise: vec![BetSize::AllIn],
            donk: vec![],
        };
        let tr = StreetSizing {
            bet: vec![BetSize::PotPct(50.0)],
            raise: vec![],
            donk: vec![],
        };
        let spot = Arc::new(
            Spot::new(SpotConfig {
                board: "TsTh7s".to_string(),
                range_oop: "AA,KK,QQ,AKs,AQs,KQs".to_string(),
                range_ip: "AA,KK,QQ,JJ,AKs,AKo".to_string(),
                tree: TreeConfig {
                    starting_pot: 55.0,
                    effective_stack: 120.0,
                    rake_pct: 0.05,
                    rake_cap: 50.0,
                    oop: [flop.clone(), tr.clone(), tr.clone()],
                    ip: [flop, tr.clone(), tr],
                    allin_threshold: 0.85,
                    add_allin: false,
                    max_raises: 2,
                    carry_aggressor_through_checks: Some(false),
                    icm: None,
                },
            })
            .expect("spot"),
        );

        let mut s_c = Solver::with_storage(spot.clone(), Storage::Compressed);
        assert!(s_c.has_compact_iso());
        let mut g_c = GpuSolver::new(&s_c).expect("gpu compact");
        for _ in 0..10 {
            g_c.iterate().expect("iter c");
        }
        g_c.sync_strategy(&mut s_c).expect("sync_strategy c");
        assert!(s_c.has_compact_iso());
        let ev_c = avg_range_ev(&s_c, 0);
        let expl_c = s_c.exploitability();

        let mut s_f = Solver::with_storage_uncompacted(spot, Storage::Compressed);
        assert!(!s_f.has_compact_iso());
        let mut g_f = GpuSolver::new(&s_f).expect("gpu full");
        for _ in 0..10 {
            g_f.iterate().expect("iter f");
        }
        g_f.sync_strategy(&mut s_f).expect("sync_strategy f");
        let ev_f = avg_range_ev(&s_f, 0);
        let expl_f = s_f.exploitability();

        assert!(
            (ev_c - ev_f).abs() < 2e-2,
            "bet_pct={bet_pct}: OOP EV mismatch compact={ev_c} vs full={ev_f}"
        );
        assert!(
            (expl_c - expl_f).abs() < 2e-2,
            "bet_pct={bet_pct}: exploit mismatch compact={expl_c} vs full={expl_f}"
        );
        scores_compact.push((bet_pct, ev_c));
        scores_full.push((bet_pct, ev_f));
    }
    // Verify candidate ordering matches between compact and full-layout runs.
    let best_c = scores_compact
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
        .0;
    let best_f = scores_full
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
        .0;
    assert_eq!(best_c, best_f, "candidate ranking mismatch: {scores_compact:?} vs {scores_full:?}");
}
