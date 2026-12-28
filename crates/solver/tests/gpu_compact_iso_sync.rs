#![cfg(feature = "gpu")]

use std::collections::HashMap;
use std::sync::Arc;

use solver::{
    cards::permute_card,
    cfr::Solver,
    game::{Spot, SpotConfig},
    gpu::{GpuSolver, HuGpuOptions, RiverMode},
    query::{NodeView, PathStep},
    simplify::{
        build_menu_masks, enumerate_menus, pick_top_k_indices, CandidateMenu, SimplifyConfig,
        SimplifyTarget,
    },
    store::Storage,
    tree::{BetSize, StreetSizing, TreeConfig, KIND_ACTION},
};

fn make_spot(board: &str, rake_pct: f64, rake_cap: f64, add_allin: bool) -> Arc<Spot> {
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
            seven_deuce: Default::default(),
            side_gains: Default::default(),
            starting_pot: 55.0,
            effective_stack: 120.0,
            rake_pct,
            rake_cap,
            oop: [flop.clone(), turn_river.clone(), turn_river.clone()],
            ip: [flop, turn_river.clone(), turn_river],
            allin_threshold: 0.85,
            add_allin,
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
            assert!(ev.is_finite(), "non-finite EV at root p{p}");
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
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite float: {x} vs {y}");
        let d = (x - y).abs();
        if d > m {
            m = d;
        }
    }
    m
}

fn max_strat_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = max_abs_diff(x, y);
        if d > m {
            m = d;
        }
    }
    m
}

fn canonical_combo_key(c1: u8, c2: u8) -> (u8, u8) {
    if c1 > c2 { (c1, c2) } else { (c2, c1) }
}

fn assert_mirrored_views_match(
    canon: &NodeView,
    mirror: &NodeView,
    perm: &[u8; 4],
    label: &str,
    strat_tol: f32,
    ev_tol: f32,
) {
    assert_eq!(canon.actions.len(), mirror.actions.len(), "{label}: action count");
    assert!(canon.actions.len() >= 2, "{label}: expected >= 2 actions");
    for (a, b) in canon.actions.iter().zip(mirror.actions.iter()) {
        assert_eq!(a.label, b.label, "{label}: action label");
        assert_eq!(a.amount, b.amount, "{label}: action amount");
    }
    for p in 0..2 {
        let ch = &canon.players[p].hands;
        let mh = &mirror.players[p].hands;
        assert_eq!(ch.len(), mh.len(), "{label} p{p}: hand count");
        assert!(!ch.is_empty(), "{label} p{p}: empty hands");
        let by_combo: HashMap<(u8, u8), _> = mh
            .iter()
            .map(|h| (canonical_combo_key(h.c1, h.c2), h))
            .collect();
        let mut checked_strat = 0usize;
        let mut checked_ev = 0usize;
        for hc in ch {
            let key = canonical_combo_key(permute_card(hc.c1, perm), permute_card(hc.c2, perm));
            let hm = by_combo
                .get(&key)
                .unwrap_or_else(|| panic!("{label} p{p}: missing permuted hand {key:?}"));
            if hc.reach > 1e-5 {
                if let (Some(sc), Some(sm)) = (&hc.strategy, &hm.strategy) {
                    assert_eq!(sc.len(), canon.actions.len(), "{label} p{p}: strat len");
                    assert_eq!(sc.len(), sm.len(), "{label} p{p}: strat len mismatch");
                    let d = max_abs_diff(sc, sm);
                    assert!(d <= strat_tol, "{label} p{p} {key:?}: strat diff {d} > {strat_tol}");
                    checked_strat += 1;
                }
            }
            if let (Some(ec), Some(em)) = (hc.ev, hm.ev) {
                assert!(ec.is_finite() && em.is_finite());
                if hc.reach > 1e-5 && hc.valid > 1e-5 {
                    assert!(
                        (ec - em).abs() <= ev_tol,
                        "{label} p{p} {key:?}: EV diff {ec} vs {em}"
                    );
                    checked_ev += 1;
                }
            }
        }
        assert!(checked_ev > 0, "{label} p{p}: checked_ev == 0");
        if canon.player == Some(p as u8) {
            assert!(checked_strat > 0, "{label} p{p}: checked_strat == 0");
        }
    }
}

#[test]
fn p0_1_compact_iso_address_mapping_and_non_iso_control() {
    let iso_spot = make_spot("TsTh7s", 0.05, 50.0, false);
    assert!(iso_spot.suit_perms.len() >= 2);
    let compact = Solver::with_storage(iso_spot.clone(), Storage::Compressed);
    assert!(compact.has_compact_iso());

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

    let control_spot = make_spot("AsKh7d", 0.05, 50.0, false);
    assert_eq!(control_spot.suit_perms.len(), 1);
    let control = Solver::with_storage(control_spot, Storage::Compressed);
    assert!(!control.has_compact_iso());
    assert!(control.compact_node_offset(0).is_none());
}

fn verify_sync_mode(storage: Storage, force_small: Option<RiverMode>, label: &str) {
    let spot = make_spot("TsTh7s", 0.05, 50.0, false);
    let swap_cd = *spot
        .suit_perms
        .iter()
        .find(|pm| pm[0] == 1 && pm[1] == 0)
        .expect("c<->d perm");
    let opts = HuGpuOptions {
        small: force_small,
        ..Default::default()
    };
    let tol_strat = if force_small.is_some() { 5e-3 } else { 2e-3 };
    let tol_ev = if force_small.is_some() { 5e-2 } else { 2e-2 };

    // Pre-seed non-zero CPU state (3 CPU iterations) so partial sync tests
    // cannot pass by erroneously zeroing regrets or strategies.
    let mut ref_seed = Solver::with_storage_uncompacted(spot.clone(), storage);
    let mut cmp_seed = Solver::with_storage(spot.clone(), storage);
    assert!(cmp_seed.has_compact_iso(), "{label}: seed starts compact");
    for _ in 0..3 {
        ref_seed.iterate();
        cmp_seed.iterate();
    }
    let seed_regs = logical_regrets_f32(&cmp_seed);
    assert!(
        seed_regs[0].iter().any(|&v| v.abs() > 1e-4) && seed_regs[1].iter().any(|&v| v.abs() > 1e-4),
        "{label}: expected non-zero pre-existing regrets"
    );

    // Reference: expanded full-layout solver on identical +8 GPU iterations.
    let mut ref_s = ref_seed.fork().expect("ref fork");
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

    // Case A: non-zero compact solver -> first call sync_strategy (must NOT change logical regrets)
    {
        let mut s = cmp_seed.fork().expect("cmp fork A");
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

    // Case B: non-zero compact solver -> first call sync_regrets (must NOT change logical strat/iter)
    {
        let mut s = cmp_seed.fork().expect("cmp fork B");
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
        assert!(d <= 1e-5, "{label}: sync_regrets changed strat by {d}");
        let ref_reg = logical_regrets_f32(&ref_s);
        let act_reg = logical_regrets_f32(&s);
        for p in 0..2 {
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
        let mut s = cmp_seed.fork().expect("cmp fork C");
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

        // Real 2-deal mirrored river path (2c->3c vs 2d->3d) with hand-aligned strategy & EV check.
        let river_c = [
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card { card: "2c".to_string() },
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card { card: "3c".to_string() },
        ];
        let river_d = [
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card { card: "2d".to_string() },
            PathStep::Action { index: 0 },
            PathStep::Action { index: 0 },
            PathStep::Card { card: "3d".to_string() },
        ];
        let vc = s.node_view(&river_c).expect("2c->3c river view");
        let vd = s.node_view(&river_d).expect("2d->3d river view");
        assert_mirrored_views_match(&vc, &vd, &swap_cd, &format!("{label} 2c3c/2d3d"), 2e-2, 0.15);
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
fn p0_3_nonzero_monotone_parallel_upload_aliasing_safety() {
    // Monotone AsKs7s has 6 suit perms (c, d, h interchangeable), so 2 distinct
    // mirrored turn/river nodes share the exact same canonical source block.
    // Tests non-zero CPU-iterated upload (bypassing zero-upload fast path) across
    // normal full layout and packed layout in both F32 and Compressed.
    let spot = make_spot("AsKs7s", 0.0, 0.0, false);
    assert_eq!(spot.suit_perms.len(), 6, "monotone AsKs7s must have 6 suit perms");

    let configs: [(&str, Storage, Option<bool>); 3] = [
        ("f32_full_arenas", Storage::F32, Some(true)),
        ("f32_packed", Storage::F32, Some(false)),
        ("compressed_packed", Storage::Compressed, Some(false)),
    ];

    for (label, storage, full_arenas) in configs {
        let mut s_cmp = Solver::with_storage(spot.clone(), storage);
        let mut s_ref = Solver::with_storage_uncompacted(spot.clone(), storage);
        assert!(s_cmp.has_compact_iso(), "{label}: compact active");
        assert!(!s_ref.has_compact_iso(), "{label}: ref uncompacted");

        // Verify >= 2 distinct mirrored twin nodes share the exact same canonical source block.
        let mut canon_counts: HashMap<u32, usize> = HashMap::new();
        for (i, n) in s_cmp.spot.tree.nodes.iter().enumerate() {
            if n.kind == KIND_ACTION && n.num_children > 1 {
                if let Some((canon, _)) = s_cmp.compact_canonical_of(i as u32) {
                    if canon != u32::MAX {
                        *canon_counts.entry(canon).or_insert(0) += 1;
                    }
                }
            }
        }
        let shared = canon_counts.values().filter(|&&cnt| cnt >= 2).count();
        assert!(
            shared > 0,
            "{label}: expected >= 2 distinct twin nodes sharing a canonical source block"
        );

        // Run CPU iterations so regrets and strategies are strictly non-zero.
        for _ in 0..6 {
            s_cmp.iterate();
            s_ref.iterate();
        }
        assert!(s_cmp.has_compact_iso());
        let pre_regs = logical_regrets_f32(&s_cmp);
        assert!(pre_regs[0].iter().any(|&v| v.abs() > 1e-4));
        assert!(pre_regs[1].iter().any(|&v| v.abs() > 1e-4));

        // Upload non-zero state -> iterate on GPU -> download -> compare node-by-node.
        let opts = HuGpuOptions {
            full_arenas,
            ..Default::default()
        };
        let mut g_cmp = GpuSolver::with_options(&s_cmp, &opts).expect("gpu cmp");
        let mut g_ref = GpuSolver::with_options(&s_ref, &opts).expect("gpu ref");
        for _ in 0..6 {
            g_cmp.iterate().expect("iter cmp");
            g_ref.iterate().expect("iter ref");
        }
        g_cmp.sync_to_cpu(&mut s_cmp).expect("sync cmp");
        g_ref.sync_to_cpu(&mut s_ref).expect("sync ref");
        s_cmp.ensure_symmetric();
        s_ref.ensure_symmetric();

        let st_cmp = snapshot_all_strategies(&s_cmp);
        let st_ref = snapshot_all_strategies(&s_ref);
        let d_st = max_strat_diff(&st_ref, &st_cmp);
        let st_tol = if storage == Storage::F32 { 2e-3 } else { 5e-3 };
        assert!(d_st <= st_tol, "{label}: strat max diff {d_st} > {st_tol}");

        let reg_cmp = logical_regrets_f32(&s_cmp);
        let reg_ref = logical_regrets_f32(&s_ref);
        for p in 0..2 {
            let max_mag = reg_ref[p].iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let d_r = max_abs_diff(&reg_ref[p], &reg_cmp[p]);
            let r_tol = if storage == Storage::F32 {
                1e-4 * max_mag
            } else {
                2e-2 * max_mag
            };
            assert!(d_r <= r_tol, "{label} p{p}: regret diff {d_r} > {r_tol}");
        }

        let (ev0_c, ev1_c) = (avg_range_ev(&s_cmp, 0), avg_range_ev(&s_cmp, 1));
        let (ev0_r, ev1_r) = (avg_range_ev(&s_ref, 0), avg_range_ev(&s_ref, 1));
        assert!(
            (ev0_c - ev0_r).abs() <= 2e-2 && (ev1_c - ev1_r).abs() <= 2e-2,
            "{label}: EV mismatch ({ev0_c},{ev1_c}) vs ({ev0_r},{ev1_r})"
        );
    }
}

#[test]
fn p1_separate_tree_strategy_only_sync_matches_full_layout() {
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
            seven_deuce: Default::default(),
            side_gains: Default::default(),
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

        assert!((ev_c - ev_f).abs() < 2e-2);
        assert!((expl_c - expl_f).abs() < 2e-2);
        scores_compact.push((bet_pct, ev_c));
        scores_full.push((bet_pct, ev_f));
    }
    let best_c = scores_compact.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    let best_f = scores_full.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
    assert_eq!(best_c, best_f);
}

#[test]
fn p1_real_simplify_rbr_prescreen_oop_and_ip() {
    // Matches crates/server/src/simplify_job.rs:796,879,893 & simplify.rs:541:
    // zero rake, legal all-in, single-sided target (both OOP and IP), >= 3 valid
    // candidates, solve full-menu baseline ONCE per layout, GPU sync_strategy,
    // real build_menu_masks + rbr_ev + pick_top_k_indices.
    let full_flop = StreetSizing {
        bet: vec![BetSize::PotPct(33.0), BetSize::PotPct(75.0)],
        raise: vec![BetSize::AllIn],
        donk: vec![],
    };
    let full_tr = StreetSizing {
        bet: vec![BetSize::PotPct(50.0)],
        raise: vec![],
        donk: vec![],
    };
    let full_spot = Arc::new(
        Spot::new(SpotConfig {
            board: "TsTh7s".to_string(),
            range_oop: "AA,KK,QQ,AKs,AQs,KQs".to_string(),
            range_ip: "AA,KK,QQ,JJ,AKs,AKo".to_string(),
            tree: TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
                starting_pot: 55.0,
                effective_stack: 120.0,
                rake_pct: 0.0,
                rake_cap: 0.0,
                oop: [full_flop.clone(), full_tr.clone(), full_tr.clone()],
                ip: [full_flop, full_tr.clone(), full_tr],
                allin_threshold: 0.85,
                add_allin: true,
                max_raises: 2,
                carry_aggressor_through_checks: Some(false),
                icm: None,
            },
        })
        .expect("full spot"),
    );

    let menus = vec![
        CandidateMenu::from_bets([vec![33.0], vec![50.0], vec![50.0]], 0, [true; 3]),
        CandidateMenu::from_bets([vec![75.0], vec![50.0], vec![50.0]], 0, [true; 3]),
        CandidateMenu::from_bets([vec![33.0, 75.0], vec![50.0], vec![50.0]], 0, [true; 3]),
    ];
    assert_eq!(menus.len(), 3);

    // Solve full-menu baseline ONCE per layout, GPU sync_strategy only.
    let mut s_cmp = Solver::with_storage(full_spot.clone(), Storage::Compressed);
    assert!(s_cmp.has_compact_iso());
    let mut g_cmp = GpuSolver::new(&s_cmp).expect("gpu cmp");
    for _ in 0..12 {
        g_cmp.iterate().expect("iter cmp");
    }
    g_cmp.sync_strategy(&mut s_cmp).expect("sync_strategy cmp");
    assert!(s_cmp.has_compact_iso());

    let mut s_full = Solver::with_storage_uncompacted(full_spot.clone(), Storage::Compressed);
    assert!(!s_full.has_compact_iso());
    let mut g_full = GpuSolver::new(&s_full).expect("gpu full");
    for _ in 0..12 {
        g_full.iterate().expect("iter full");
    }
    g_full.sync_strategy(&mut s_full).expect("sync_strategy full");
    s_full.ensure_symmetric();

    for target in [SimplifyTarget::Oop, SimplifyTarget::Ip] {
        let target_idx = target.index();
        let villain_idx = 1 - target_idx;
        let masks_by_menu: Vec<Vec<u64>> = menus
            .iter()
            .map(|m| build_menu_masks(&full_spot, target, m).expect("menu mask"))
            .collect();

        // Assert at least one mask excludes a target regular bet while keeping
        // ALL villain action nodes completely unrestricted.
        let mut excluded_target_bet = false;
        for masks in &masks_by_menu {
            for (i, n) in full_spot.tree.nodes.iter().enumerate() {
                if n.kind != KIND_ACTION {
                    continue;
                }
                let full_mask = (1u64 << n.num_children) - 1;
                if n.player as usize == villain_idx {
                    assert_eq!(
                        masks[i], full_mask,
                        "{target:?}: villain node {i} must stay unrestricted"
                    );
                } else if masks[i] != full_mask {
                    excluded_target_bet = true;
                }
            }
        }
        assert!(excluded_target_bet, "{target:?}: expected >= 1 excluded target regular bet");

        let mut scores_c = Vec::with_capacity(menus.len());
        let mut scores_f = Vec::with_capacity(menus.len());
        for (m, masks) in menus.iter().zip(masks_by_menu.iter()) {
            let ev_c = s_cmp.rbr_ev(target_idx, masks);
            let ev_f = s_full.rbr_ev(target_idx, masks);
            assert!(ev_c.is_finite() && ev_f.is_finite());
            assert!(
                (ev_c - ev_f).abs() < 2e-2,
                "{target:?} menu {}: RBR EV compact={ev_c} vs full={ev_f}",
                m.id
            );
            scores_c.push(ev_c);
            scores_f.push(ev_f);
        }

        let top_c = pick_top_k_indices(&scores_c, &menus, 2);
        let top_f = pick_top_k_indices(&scores_f, &menus, 2);
        assert_eq!(
            top_c, top_f,
            "{target:?}: Top-2 mismatch compact={top_c:?} ({scores_c:?}) vs full={top_f:?} ({scores_f:?})"
        );
    }

    // Verify deterministic tie-breaking by ascending sort_key / menu ID:
    // sort_key([33]) < sort_key([33, 75]) < sort_key([75]) -> indices [0, 2].
    let tied = vec![10.0, 10.0, 10.0];
    let top_tied = pick_top_k_indices(&tied, &menus, 2);
    assert_eq!(top_tied, vec![0, 2], "exact tie must pick ascending sort_key/ID");
}

#[test]
fn p1_production_enumerate_menus_keep1_rbr_oop_and_ip() {
    // Production candidate enumeration: 3 normal flop bet sizes with keep = [1, 1, 1],
    // generating 3 equal-cardinality menus via `enumerate_menus`, comparing OOP & IP
    // scores by menu ID + Top-2 and confirming villain actions remain unchanged.
    let full_flop = StreetSizing {
        bet: vec![
            BetSize::PotPct(25.0),
            BetSize::PotPct(50.0),
            BetSize::PotPct(75.0),
        ],
        raise: vec![BetSize::AllIn],
        donk: vec![],
    };
    let full_tr = StreetSizing {
        bet: vec![BetSize::PotPct(50.0)],
        raise: vec![],
        donk: vec![],
    };
    let spot_cfg = SpotConfig {
        board: "TsTh7s".to_string(),
        range_oop: "AA,KK,QQ,AKs,AQs,KQs".to_string(),
        range_ip: "AA,KK,QQ,JJ,AKs,AKo".to_string(),
        tree: TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
            starting_pot: 55.0,
            effective_stack: 120.0,
            rake_pct: 0.0,
            rake_cap: 0.0,
            oop: [full_flop.clone(), full_tr.clone(), full_tr.clone()],
            ip: [full_flop, full_tr.clone(), full_tr],
            allin_threshold: 0.85,
            add_allin: true,
            max_raises: 2,
            carry_aggressor_through_checks: Some(false),
            icm: None,
        },
    };
    let full_spot = Arc::new(Spot::new(spot_cfg.clone()).expect("full spot"));

    // Solve full-menu baseline ONCE per layout, GPU sync_strategy only.
    let mut s_cmp = Solver::with_storage(full_spot.clone(), Storage::Compressed);
    assert!(s_cmp.has_compact_iso());
    let mut g_cmp = GpuSolver::new(&s_cmp).expect("gpu cmp");
    for _ in 0..12 {
        g_cmp.iterate().expect("iter cmp");
    }
    g_cmp.sync_strategy(&mut s_cmp).expect("sync_strategy cmp");
    assert!(s_cmp.has_compact_iso());

    let mut s_full = Solver::with_storage_uncompacted(full_spot.clone(), Storage::Compressed);
    assert!(!s_full.has_compact_iso());
    let mut g_full = GpuSolver::new(&s_full).expect("gpu full");
    for _ in 0..12 {
        g_full.iterate().expect("iter full");
    }
    g_full.sync_strategy(&mut s_full).expect("sync_strategy full");
    s_full.ensure_symmetric();

    for target in [SimplifyTarget::Oop, SimplifyTarget::Ip] {
        let scfg = SimplifyConfig {
            target,
            keep: [1, 1, 1],
            allow_temp_add_allin: false,
            allow_temp_no_donk: false,
        };
        let (menus, eff_keep) = enumerate_menus(&spot_cfg, &scfg, 0, [true; 3]);
        assert_eq!(eff_keep, [1, 1, 1], "{target:?}: effective keep");
        assert_eq!(menus.len(), 3, "{target:?}: expected 3 keep=1 flop menus");
        for m in &menus {
            assert_eq!(m.bets[0].len(), 1, "{target:?}: flop menu {} must have 1 size", m.id);
        }

        let target_idx = target.index();
        let villain_idx = 1 - target_idx;
        let masks_by_menu: Vec<Vec<u64>> = menus
            .iter()
            .map(|m| build_menu_masks(&full_spot, target, m).expect("menu mask"))
            .collect();

        let mut excluded_target_bet = false;
        for masks in &masks_by_menu {
            for (i, n) in full_spot.tree.nodes.iter().enumerate() {
                if n.kind != KIND_ACTION {
                    continue;
                }
                let full_mask = (1u64 << n.num_children) - 1;
                if n.player as usize == villain_idx {
                    assert_eq!(
                        masks[i], full_mask,
                        "{target:?}: villain node {i} must stay unchanged"
                    );
                } else if masks[i] != full_mask {
                    excluded_target_bet = true;
                }
            }
        }
        assert!(excluded_target_bet, "{target:?}: expected excluded target bets");

        let mut scores_c = Vec::with_capacity(menus.len());
        let mut scores_f = Vec::with_capacity(menus.len());
        for (m, masks) in menus.iter().zip(masks_by_menu.iter()) {
            let ev_c = s_cmp.rbr_ev(target_idx, masks);
            let ev_f = s_full.rbr_ev(target_idx, masks);
            assert!(ev_c.is_finite() && ev_f.is_finite());
            assert!(
                (ev_c - ev_f).abs() < 2e-2,
                "{target:?} menu {}: RBR EV compact={ev_c} vs full={ev_f}",
                m.id
            );
            scores_c.push(ev_c);
            scores_f.push(ev_f);
        }
        let top_c = pick_top_k_indices(&scores_c, &menus, 2);
        let top_f = pick_top_k_indices(&scores_f, &menus, 2);
        assert_eq!(
            top_c, top_f,
            "{target:?}: Top-2 mismatch compact={top_c:?} vs full={top_f:?}"
        );
    }
}
