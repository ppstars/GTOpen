use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

use solver::cards::{card_from_str, combo_index};
use solver::cfr::Solver;
use solver::game::{Spot, SpotConfig};
use solver::pio_cfr::{load_pio_cfr, save_pio_cfr, CfrSaveMode, CfrSaveProgress};
use solver::store::Storage;
use solver::tree::{BetSize, StreetSizing, TreeConfig, KIND_ACTION, KIND_CHANCE, SENTINEL};

fn make_small_spot(board: &str, rake_pct: f64, rake_cap: f64) -> Spot {
    let bet_50 = StreetSizing {
        bet: vec![BetSize::PotPct(50.0)],
        raise: vec![BetSize::AllIn],
        donk: vec![],
    };
    let bet_check_only = StreetSizing {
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
            starting_pot: 100.0,
            effective_stack: 200.0,
            rake_pct,
            rake_cap,
            oop: [bet_50.clone(), bet_check_only.clone(), bet_check_only.clone()],
            ip: [bet_50, bet_check_only.clone(), bet_check_only],
            allin_threshold: 0.85,
            add_allin: false,
            max_raises: 2,
            carry_aggressor_through_checks: Some(false),
            icm: None,
        },
    };
    Spot::new(cfg).expect("spot build")
}

fn solve_iters(spot: Spot, iters: u32, storage: Storage) -> Solver {
    let mut s = Solver::with_storage(Arc::new(spot), storage);
    for _ in 0..iters {
        s.iterate();
    }
    // Deliberately do NOT call s.ensure_symmetric() so we verify save_pio_cfr
    // reads canonical branches directly when sym_dirty == true.
    s
}

/// Compare average strategies of `expected` (with `ensure_symmetric` called on a fork)
/// against `actual` on all action nodes up to `max_street` (0=flop, 1=turn, 2=river).
fn assert_strategies_match(expected: &Solver, actual: &Solver, max_street: u8, tol: f32) {
    let mut exp = expected.fork().expect("fork");
    exp.ensure_symmetric();
    let tree = &exp.spot.tree;
    assert_eq!(tree.nodes.len(), actual.spot.tree.nodes.len());

    let mut checked_nodes = 0usize;
    let mut checked_probs = 0usize;
    for (idx, node) in tree.nodes.iter().enumerate() {
        if node.kind != KIND_ACTION || node.street > max_street {
            continue;
        }
        let s_exp = exp.average_strategy(idx as u32, node);
        let s_act = actual.average_strategy(idx as u32, node);
        assert_eq!(s_exp.len(), s_act.len());
        let p = node.player as usize;
        let nh = exp.spot.hands[p].len();
        let na = node.num_children as usize;
        for i in 0..nh {
            for a in 0..na {
                let diff = (s_exp[a * nh + i] - s_act[a * nh + i]).abs();
                assert!(
                    diff <= tol,
                    "mismatch at node {idx} street {} action {a} hand {i}: expected {}, got {} (diff {diff})",
                    node.street,
                    s_exp[a * nh + i],
                    s_act[a * nh + i]
                );
                checked_probs += 1;
            }
        }
        checked_nodes += 1;
    }
    assert!(checked_nodes > 0, "expected to check at least one action node");
    assert!(checked_probs > 0, "expected to check at least one prob");
}

fn temp_cfr_path(name: &str) -> String {
    let mut p = std::env::temp_dir();
    p.push(format!("gtopen_pio_cfr_test_{}_{name}.cfr", std::process::id()));
    p.to_string_lossy().into_owned()
}

#[test]
fn roundtrip_small_and_full_rainbow() {
    let spot = make_small_spot("AsKh7d", 0.0, 0.0);
    let solver = solve_iters(spot, 15, Storage::F32);

    // Small save roundtrip
    let p_small = temp_cfr_path("rainbow_small");
    let mut phases: Vec<&'static str> = Vec::new();
    let mut last_done = 0u64;
    let bytes_small = save_pio_cfr(&solver, &p_small, CfrSaveMode::Small, |pr: CfrSaveProgress| {
        assert!(pr.nodes_done >= last_done);
        last_done = pr.nodes_done;
        if phases.last() != Some(&pr.phase) {
            phases.push(pr.phase);
        }
    })
    .expect("save small");
    assert!(bytes_small > 0x1000);
    assert_eq!(phases.last(), Some(&"done"));

    let (loaded_small, is_small) = load_pio_cfr(&p_small, Storage::F32).expect("load small");
    assert!(is_small, "Small save should return is_small_save = true");
    assert!(loaded_small.is_small_save);
    assert_strategies_match(&solver, &loaded_small, 1, 2e-3);

    // Full save roundtrip
    let p_full = temp_cfr_path("rainbow_full");
    let bytes_full = save_pio_cfr(&solver, &p_full, CfrSaveMode::Full, |_| {}).expect("save full");
    assert!(bytes_full > bytes_small, "Full save should be larger than Small save");

    let (loaded_full, is_small_full) = load_pio_cfr(&p_full, Storage::Compressed).expect("load full");
    assert!(!is_small_full, "Full save should return is_small_save = false");
    assert!(!loaded_full.is_small_save);
    assert_strategies_match(&solver, &loaded_full, 2, 2e-3);

    std::fs::remove_file(&p_small).ok();
    std::fs::remove_file(&p_full).ok();
}

#[test]
fn roundtrip_two_tone_and_monotone_isomorphism_and_rake() {
    // Two-tone flop: d and c are isomorphic
    let spot_tt = make_small_spot("AsKs7h", 0.05, 10.0);
    assert!(spot_tt.suit_perms.len() >= 2, "two-tone spot should have suit symmetry");
    let solver_tt = solve_iters(spot_tt, 12, Storage::Compressed);

    let p_tt = temp_cfr_path("twotone_full");
    save_pio_cfr(&solver_tt, &p_tt, CfrSaveMode::Full, |_| {}).expect("save two-tone");
    let (loaded_tt, is_small) = load_pio_cfr(&p_tt, Storage::F32).expect("load two-tone");
    assert!(!is_small);
    assert_strategies_match(&solver_tt, &loaded_tt, 2, 1e-2);
    std::fs::remove_file(&p_tt).ok();

    // Monotone flop: h, d, c are all isomorphic on flop, then 2 remain isomorphic on turn!
    // Test both non-iso (exact every-branch roundtrip < 2e-3) and iso (nested monotone
    // suit folding, much smaller file, exact canonical roundtrip < 2e-3).
    let spot_mono = make_small_spot("6s4s3s", 0.0, 0.0);
    assert!(spot_mono.suit_perms.len() == 6, "monotone spot should have 6 suit perms");
    let mut solver_mono = Solver::with_storage(Arc::new(spot_mono), Storage::F32);
    solver_mono.use_isomorphism = false;
    for _ in 0..10 {
        solver_mono.iterate();
    }

    let p_mono_noiso = temp_cfr_path("monotone_noiso_full");
    let bytes_noiso = save_pio_cfr(&solver_mono, &p_mono_noiso, CfrSaveMode::Full, |_| {})
        .expect("save mono noiso full");
    let (loaded_noiso, is_small_ni) =
        load_pio_cfr(&p_mono_noiso, Storage::F32).expect("load mono noiso full");
    assert!(!is_small_ni);
    assert_strategies_match(&solver_mono, &loaded_noiso, 2, 2e-3);

    solver_mono.use_isomorphism = true;
    let p_mono_small = temp_cfr_path("monotone_small");
    let bytes_iso_small = save_pio_cfr(&solver_mono, &p_mono_small, CfrSaveMode::Small, |_| {})
        .expect("save mono small");
    let (loaded_mono_small, is_small_m) =
        load_pio_cfr(&p_mono_small, Storage::F32).expect("load mono small");
    assert!(is_small_m);

    let p_mono_full = temp_cfr_path("monotone_full");
    let bytes_iso_full = save_pio_cfr(&solver_mono, &p_mono_full, CfrSaveMode::Full, |_| {})
        .expect("save mono full");
    assert!(
        bytes_iso_full < bytes_noiso,
        "monotone iso full ({bytes_iso_full}) should be smaller than non-iso ({bytes_noiso})"
    );
    assert!(
        bytes_iso_small < bytes_iso_full,
        "monotone small ({bytes_iso_small}) should be smaller than full ({bytes_iso_full})"
    );
    let (loaded_mono_full, is_small_mf) =
        load_pio_cfr(&p_mono_full, Storage::F32).expect("load mono full");
    assert!(!is_small_mf);

    // Check exact roundtrip on canonical flop + turn (Ac) + river (Ac -> 2d) nodes
    let tree = &solver_mono.spot.tree;
    let n0 = &tree.nodes[0];
    let n1 = &tree.nodes[tree.children[n0.children_start as usize] as usize];
    let nch = &tree.nodes[tree.children[n1.children_start as usize] as usize];
    let c_ac = card_from_str("Ac").unwrap();
    let t_ac = tree.children[nch.children_start as usize + c_ac as usize];
    let b_ac = tree.children[tree.nodes[t_ac as usize].children_start as usize + 1];
    for &(label, loaded) in &[("small", &loaded_mono_small), ("full", &loaded_mono_full)] {
        let s_exp = solver_mono.average_strategy(b_ac, &tree.nodes[b_ac as usize]);
        let s_act = loaded.average_strategy(b_ac, &tree.nodes[b_ac as usize]);
        for (i, (&e, &a)) in s_exp.iter().zip(s_act.iter()).enumerate() {
            assert!(
                (e - a).abs() < 2e-3,
                "monotone {label} canonical Ac mismatch idx {i}: exp={e} act={a}"
            );
        }
    }

    std::fs::remove_file(&p_mono_noiso).ok();
    std::fs::remove_file(&p_mono_small).ok();
    std::fs::remove_file(&p_mono_full).ok();
}

/// Run commands against PioSOLVER3-pro.exe and return stdout.
fn run_pio(cmds: &str) -> String {
    let pio_dir = Path::new(r"C:\poker\PioSOLVER 3");
    let pio_exe = pio_dir.join("PioSOLVER3-pro.exe");
    let mut child = Command::new(&pio_exe)
        .current_dir(pio_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn PioSOLVER3-pro.exe");

    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().expect("stdin");
        stdin.write_all(cmds.as_bytes()).expect("write stdin");
    }
    let output = child.wait_with_output().expect("wait pio");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "PioSOLVER3 exited with {:?}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        output.status
    );
    stdout
}

/// Parse `show_strategy` output lines (each line is 1326 space-separated floats, one per Pio action).
fn parse_pio_strategy_lines(stdout: &str, marker: &str, n_actions: usize) -> Vec<Vec<f32>> {
    let lines: Vec<&str> = stdout.lines().collect();
    let pos = lines
        .iter()
        .position(|l| l.trim() == marker)
        .unwrap_or_else(|| panic!("marker {marker:?} not found in Pio output:\n{stdout}"));
    let mut out = Vec::with_capacity(n_actions);
    for a in 0..n_actions {
        let line = lines[pos + 1 + a];
        let vals: Vec<f32> = line
            .split_whitespace()
            .map(|t| t.parse::<f32>().expect("float"))
            .collect();
        assert_eq!(vals.len(), 1326, "expected 1326 floats on strategy line {a}");
        out.push(vals);
    }
    out
}

#[test]
fn live_pio_oracle_small_and_full_with_isomorphism() {
    let pio_exe = Path::new(r"C:\poker\PioSOLVER 3\PioSOLVER3-pro.exe");
    if !pio_exe.exists() {
        eprintln!("Skipping live PioSOLVER3 oracle test: exe not found");
        return;
    }

    // Two-tone flop As Ks 7h -> d and c are isomorphic!
    let spot = make_small_spot("AsKs7h", 0.0, 0.0);
    let solver = solve_iters(spot, 15, Storage::F32);
    let mut sym = solver.fork().expect("fork");
    sym.ensure_symmetric();

    let p_small = temp_cfr_path("oracle_small");
    let p_full = temp_cfr_path("oracle_full");
    save_pio_cfr(&solver, &p_small, CfrSaveMode::Small, |_| {}).expect("save small");
    save_pio_cfr(&solver, &p_full, CfrSaveMode::Full, |_| {}).expect("save full");

    // Test 1: Load Small save in PioSOLVER3 and check r:0 + isomorphic turn node r:0:c:c:2c
    // (2c is an OMITTED suit on AsKs7h, mapped via the suit isomorphism table to 2d!)
    let cmds_small = format!(
        "load_tree \"{p_small}\"\n\
         show_node r:0\n\
         echo STRAT_ROOT\n\
         show_strategy r:0\n\
         show_node r:0:c:c:2c\n\
         echo STRAT_TURN_2C\n\
         show_strategy r:0:c:c:2c\n\
         exit\n"
    );
    let out_small = run_pio(&cmds_small);
    assert!(
        !out_small.contains("ERROR:"),
        "PioSOLVER3 reported error on Small save:\n{out_small}"
    );
    assert!(out_small.contains("load_tree ok!"));

    // Verify r:0 strategy matches GTOpen (remember Pio orders [Bet 50, Check], GTOpen orders [Check, Bet 50])
    let pio_root = parse_pio_strategy_lines(&out_small, "STRAT_ROOT", 2);
    let gto_root_node = &sym.spot.tree.nodes[0];
    let gto_root = sym.average_strategy(0, gto_root_node);
    let nh0 = sym.spot.hands[0].len();
    for (i, h) in sym.spot.hands[0].iter().enumerate() {
        let ci = combo_index(h.c1, h.c2);
        // GTOpen action 0 = Check -> Pio action 1; GTOpen action 1 = Bet 50 -> Pio action 0
        let diff_bet = (gto_root[nh0 + i] - pio_root[0][ci]).abs();
        let diff_chk = (gto_root[i] - pio_root[1][ci]).abs();
        assert!(
            diff_bet < 2e-3 && diff_chk < 2e-3,
            "r:0 mismatch hand {i} ci {ci}: gto=({}, {}) pio=({}, {})",
            gto_root[nh0 + i],
            gto_root[i],
            pio_root[0][ci],
            pio_root[1][ci]
        );
    }

    // Verify isomorphic turn node r:0:c:c:2c matches GTOpen!
    let pio_turn = parse_pio_strategy_lines(&out_small, "STRAT_TURN_2C", 2);
    // Navigate GTOpen tree: 0 -> Check (0) -> Check (0) -> Chance -> 2c
    let ch_chk1 = sym.spot.tree.children[gto_root_node.children_start as usize];
    let n_chk1 = &sym.spot.tree.nodes[ch_chk1 as usize];
    let ch_chance = sym.spot.tree.children[n_chk1.children_start as usize];
    let n_chance = &sym.spot.tree.nodes[ch_chance as usize];
    assert_eq!(n_chance.kind, KIND_CHANCE);
    let c_2c = card_from_str("2c").unwrap();
    let turn_node_idx = sym.spot.tree.children[n_chance.children_start as usize + c_2c as usize];
    assert_ne!(turn_node_idx, SENTINEL);
    let turn_node = &sym.spot.tree.nodes[turn_node_idx as usize];
    let gto_turn = sym.average_strategy(turn_node_idx, turn_node);
    for (i, h) in sym.spot.hands[0].iter().enumerate() {
        if h.c1 == c_2c || h.c2 == c_2c {
            continue;
        }
        let ci = combo_index(h.c1, h.c2);
        let diff_bet = (gto_turn[nh0 + i] - pio_turn[0][ci]).abs();
        let diff_chk = (gto_turn[i] - pio_turn[1][ci]).abs();
        assert!(
            diff_bet < 2e-3 && diff_chk < 2e-3,
            "turn 2c mismatch hand {i}: gto=({}, {}) pio=({}, {})",
            gto_turn[nh0 + i],
            gto_turn[i],
            pio_turn[0][ci],
            pio_turn[1][ci]
        );
    }

    // Test 2: Load Full save in PioSOLVER3 and check river node r:0:c:c:2c:c:c:3d
    let cmds_full = format!(
        "load_tree \"{p_full}\"\n\
         show_node r:0\n\
         show_node r:0:c:c:2c:c:c:3d\n\
         echo STRAT_RIVER\n\
         show_strategy r:0:c:c:2c:c:c:3d\n\
         exit\n"
    );
    let out_full = run_pio(&cmds_full);
    assert!(
        !out_full.contains("ERROR:"),
        "PioSOLVER3 reported error on Full save:\n{out_full}"
    );
    assert!(out_full.contains("load_tree ok!"));

    let pio_river = parse_pio_strategy_lines(&out_full, "STRAT_RIVER", 2);
    // Navigate GTOpen tree from turn_node -> Check (0) -> Check (0) -> River Chance -> 3d
    let t_chk1 = sym.spot.tree.children[turn_node.children_start as usize];
    let nt_chk1 = &sym.spot.tree.nodes[t_chk1 as usize];
    let r_chance = sym.spot.tree.children[nt_chk1.children_start as usize];
    let nr_chance = &sym.spot.tree.nodes[r_chance as usize];
    assert_eq!(nr_chance.kind, KIND_CHANCE);
    let c_3d = card_from_str("3d").unwrap();
    let river_node_idx = sym.spot.tree.children[nr_chance.children_start as usize + c_3d as usize];
    assert_ne!(river_node_idx, SENTINEL);
    let river_node = &sym.spot.tree.nodes[river_node_idx as usize];
    let gto_river = sym.average_strategy(river_node_idx, river_node);
    for (i, h) in sym.spot.hands[0].iter().enumerate() {
        if h.c1 == c_2c || h.c2 == c_2c || h.c1 == c_3d || h.c2 == c_3d {
            continue;
        }
        let ci = combo_index(h.c1, h.c2);
        let diff_bet = (gto_river[nh0 + i] - pio_river[0][ci]).abs();
        let diff_chk = (gto_river[i] - pio_river[1][ci]).abs();
        assert!(
            diff_bet < 2e-3 && diff_chk < 2e-3,
            "river 2c->3d mismatch hand {i}: gto=({}, {}) pio=({}, {})",
            gto_river[nh0 + i],
            gto_river[i],
            pio_river[0][ci],
            pio_river[1][ci]
        );
    }

    std::fs::remove_file(&p_small).ok();
    std::fs::remove_file(&p_full).ok();
}

#[test]
fn load_native_pio_generated_cfr_small_and_full() {
    let pio_exe = Path::new(r"C:\poker\PioSOLVER 3\PioSOLVER3-pro.exe");
    if !pio_exe.exists() {
        eprintln!("Skipping native Pio .cfr load test: exe not found");
        return;
    }

    let p_small = temp_cfr_path("native_pio_small");
    let p_full = temp_cfr_path("native_pio_full");
    let ones = vec!["1"; 1326].join(" ");
    let cmds = format!(
        "set_threads 4\n\
         set_board AsKh7d\n\
         set_pot 0 0 100\n\
         set_eff_stack 200\n\
         set_range OOP {ones}\n\
         set_range IP {ones}\n\
         add_info_line #Pot#100\n\
         add_info_line #EffectiveStacks#200\n\
         add_info_line #FlopConfig.BetSize#50\n\
         add_info_line #FlopConfigIP.BetSize#50\n\
         add_line 0 0 0 0 0 0\n\
         add_line 0 50 50 50 50 50\n\
         add_line 0 50 0\n\
         add_line 50 50 50 50 50 50\n\
         add_line 50 0\n\
         build_tree\n\
         go 5 steps\n\
         wait_for_solver\n\
         dump_tree \"{p_small}\" no_rivers\n\
         dump_tree \"{p_full}\"\n\
         echo STRAT_NATIVE_ROOT\n\
         show_strategy r:0\n\
         exit\n"
    );
    let out = run_pio(&cmds);
    assert!(
        !out.contains("ERROR:"),
        "PioSOLVER3 failed to build/dump native .cfr:\n{out}"
    );
    let pio_root = parse_pio_strategy_lines(&out, "STRAT_NATIVE_ROOT", 2);

    // Load native Pio Small (no_rivers) .cfr with 0x8000 full blocks
    let (loaded_small, is_small) = load_pio_cfr(&p_small, Storage::F32).expect("load native small");
    assert!(is_small);
    assert!(loaded_small.is_small_save);

    // Load native Pio Full .cfr with 0x8000 blocks and 1081-hand compact rivers
    let (loaded_full, is_small_full) =
        load_pio_cfr(&p_full, Storage::F32).expect("load native full");
    assert!(!is_small_full);
    assert!(!loaded_full.is_small_save);

    // Verify root strategies match PioSOLVER3's own show_strategy output!
    let root_node = &loaded_full.spot.tree.nodes[0];
    let gto_root = loaded_full.average_strategy(0, root_node);
    let nh0 = loaded_full.spot.hands[0].len();
    for (i, h) in loaded_full.spot.hands[0].iter().enumerate() {
        let ci = combo_index(h.c1, h.c2);
        // GTOpen: action 0 = Check, action 1 = Bet 50; Pio: action 0 = Bet 50, action 1 = Check
        let diff_bet = (gto_root[nh0 + i] - pio_root[0][ci]).abs();
        let diff_chk = (gto_root[i] - pio_root[1][ci]).abs();
        assert!(
            diff_bet < 1e-4 && diff_chk < 1e-4,
            "native Pio root mismatch hand {i}: gto=({}, {}) pio=({}, {})",
            gto_root[nh0 + i],
            gto_root[i],
            pio_root[0][ci],
            pio_root[1][ci]
        );
    }

    std::fs::remove_file(&p_small).ok();
    std::fs::remove_file(&p_full).ok();
}
