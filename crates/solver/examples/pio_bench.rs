#![recursion_limit = "256"]
//! Standalone PioSOLVER script importer & CPU benchmark harness.
//!
//! Drives GTOpen's EXACT production CPU solver (`Spot::new_with_lines`,
//! `TreeBuilder`, `Solver::run`) from a Pio script containing `set_board`,
//! `set_eff_stack`, `set_pot`, `set_rake`, `set_isomorphism`, `set_range`,
//! and exact `add_line` commands.
//!
//! GPU is explicitly disabled (compile-time CPU-only build; no `gpu` feature).
//!
//! Usage:
//!   cargo run --release --example pio_bench -- <script.txt> [options]
//!
//! Options:
//!   --threads N          Rayon thread count (default: all logical CPUs)
//!   --storage f32|i16    Arena storage (default: f32)
//!   --algo dcfr|cfr+|pcfr+  Algorithm (default: dcfr)
//!   --iso 0|1            Override script set_isomorphism
//!   --target-chips X     Target exploitability in chips (default: 0.22)
//!   --max-iters N        Maximum iterations (default: 1000)
//!   --check-every N      Check exploitability every N iterations (default: 10)
//!   --dump-tree PATH     Dump expanded abstract action lines & tree stats
//!   --out PATH           Write JSON summary of run metrics, EV, MES, root strategy
//!   --profile            Print per-iteration vs check timing breakdown

use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    sync::{atomic::AtomicBool, Arc},
    time::Instant,
};

use solver::{
    card_to_string, combo_from_index,
    game::Dealt,
    tree::{Action, LineOp, StreetSizing, KIND_ACTION, KIND_CHANCE, KIND_TERM_FOLD, KIND_TERM_SHOWDOWN},
    Algorithm, RunOptions, Solver, Spot, SpotConfig, Storage, TreeConfig,
};

#[derive(Default)]
struct PioScript {
    board: Option<String>,
    eff_stack: Option<f64>,
    pot: Option<f64>,
    rake_pct: f64,
    rake_cap: f64,
    iso_turn: bool,
    iso_river: bool,
    range_oop: Vec<f32>,
    range_ip: Vec<f32>,
    add_lines: Vec<Vec<i32>>,
}

fn parse_pio_script(text: &str) -> Result<PioScript, String> {
    let mut s = PioScript::default();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };
        match cmd {
            "set_board" => {
                let b = parts.collect::<Vec<_>>().join("");
                s.board = Some(b);
            }
            "set_eff_stack" => {
                let v: f64 = parts
                    .next()
                    .ok_or("set_eff_stack missing value")?
                    .parse()
                    .map_err(|e| format!("bad set_eff_stack: {e}"))?;
                s.eff_stack = Some(v);
            }
            "set_pot" => {
                // set_pot <oop> <ip> <main>
                let vals: Result<Vec<f64>, _> = parts.map(|p| p.parse::<f64>()).collect();
                let vals = vals.map_err(|e| format!("bad set_pot: {e}"))?;
                if vals.len() != 3 {
                    return Err(format!("set_pot expected 3 values, got {}", vals.len()));
                }
                if vals[0] != 0.0 || vals[1] != 0.0 {
                    return Err(format!(
                        "non-zero street contributions in set_pot not yet supported: {vals:?}"
                    ));
                }
                s.pot = Some(vals[2]);
            }
            "set_rake" => {
                let vals: Result<Vec<f64>, _> = parts.map(|p| p.parse::<f64>()).collect();
                let vals = vals.map_err(|e| format!("bad set_rake: {e}"))?;
                if vals.len() != 2 {
                    return Err(format!("set_rake expected 2 values, got {}", vals.len()));
                }
                s.rake_pct = vals[0];
                s.rake_cap = vals[1];
            }
            "set_isomorphism" => {
                let vals: Result<Vec<u8>, _> = parts.map(|p| p.parse::<u8>()).collect();
                let vals = vals.map_err(|e| format!("bad set_isomorphism: {e}"))?;
                if vals.len() != 2 {
                    return Err(format!(
                        "set_isomorphism expected 2 values, got {}",
                        vals.len()
                    ));
                }
                s.iso_turn = vals[0] != 0;
                s.iso_river = vals[1] != 0;
            }
            "set_range" => {
                let pos = parts.next().ok_or("set_range missing OOP/IP")?;
                let weights: Result<Vec<f32>, _> = parts.map(|p| p.parse::<f32>()).collect();
                let weights = weights.map_err(|e| format!("bad set_range weight: {e}"))?;
                if weights.len() != 1326 {
                    return Err(format!(
                        "set_range {pos}: expected 1326 weights, got {}",
                        weights.len()
                    ));
                }
                match pos {
                    "OOP" => s.range_oop = weights,
                    "IP" => s.range_ip = weights,
                    other => return Err(format!("unknown set_range player: {other}")),
                }
            }
            "clear_lines" => {
                s.add_lines.clear();
            }
            "add_line" => {
                let amts: Result<Vec<i32>, _> = parts.map(|p| p.parse::<i32>()).collect();
                let amts = amts.map_err(|e| format!("bad add_line amount: {e}"))?;
                s.add_lines.push(amts);
            }
            "build_tree" => {}
            other => {
                eprintln!("warning: ignoring unrecognized command {other:?}");
            }
        }
    }
    Ok(s)
}

/// Format exact 1326 f32 weights using GTOpen's per-combo syntax (`c1c2:weight`).
/// Preserves exact IEEE-754 f32 values without rounding.
fn weights_to_range_string(weights: &[f32]) -> String {
    let mut parts = Vec::new();
    for (idx, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        let (c1, c2) = combo_from_index(idx);
        let c1s = card_to_string(c1);
        let c2s = card_to_string(c2);
        if w == 1.0 {
            parts.push(format!("{c1s}{c2s}"));
        } else {
            parts.push(format!("{c1s}{c2s}:{w}"));
        }
    }
    parts.join(",")
}

/// Collect unique abstract action lines matching Pio's `show_all_lines` format:
/// e.g. `r`, `r:0`, `r:0:c`, `r:0:c:c:?:c`, `r:0:b16`, `r:0:b16:f`, `r:0:b16:c`.
fn collect_abstract_lines(spot: &Spot, node_idx: u32, prefix: &str, out: &mut BTreeSet<String>) {
    out.insert(prefix.to_string());
    let node = &spot.tree.nodes[node_idx as usize];
    match node.kind {
        KIND_ACTION => {
            let half = spot.tree.config.starting_pot / 2.0;
            for i in 0..node.num_children as usize {
                let act = spot.tree.actions[node.actions_start as usize + i];
                let child = spot.tree.children[node.children_start as usize + i];
                let token = match act {
                    Action::Fold => "f".to_string(),
                    Action::Check => "c".to_string(),
                    Action::Call(_) => "c".to_string(),
                    Action::Bet(amt) | Action::Raise(amt) => {
                        let opp = 1 - node.player as usize;
                        // Street base for acting player: own put minus prior street bet
                        // For flop (street==root_street): street_base = 0; in general,
                        // cumulative chip contribution beyond root pot/2.
                        // Calculate exact cumulative chip amount using the child node's put[me]!
                        let child_node = &spot.tree.nodes[child as usize];
                        let cum = child_node.put[node.player as usize] - half;
                        let _ = (amt, opp);
                        if (cum - cum.round()).abs() < 1e-6 {
                            format!("b{}", cum.round() as i64)
                        } else {
                            format!("b{cum:.2}")
                        }
                    }
                };
                let next_prefix = format!("{prefix}:{token}");
                collect_abstract_lines(spot, child, &next_prefix, out);
            }
        }
        KIND_CHANCE => {
            // Pick first valid non-sentinel child to represent the abstract runout `?`.
            for slot in 0..52 {
                let child = spot.tree.children[node.children_start as usize + slot];
                if child != solver::tree::SENTINEL {
                    let next_prefix = format!("{prefix}:?");
                    collect_abstract_lines(spot, child, &next_prefix, out);
                    break;
                }
            }
        }
        KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {}
        _ => {}
    }
}

fn dump_tree_info(spot: &Spot, path: &str) -> Result<(), String> {
    let mut lines = BTreeSet::new();
    lines.insert("r".to_string());
    collect_abstract_lines(spot, 0, "r:0", &mut lines);

    let mut f = fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    for l in &lines {
        writeln!(f, "{l}").map_err(|e| format!("write {path}: {e}"))?;
    }

    let mut n_act = 0usize;
    let mut n_oop = 0usize;
    let mut n_ip = 0usize;
    let mut n_chance = 0usize;
    let mut n_fold = 0usize;
    let mut n_sd = 0usize;
    let mut sample_terminals = Vec::new();
    let mut first_chance_children = None;
    for (idx, n) in spot.tree.nodes.iter().enumerate() {
        match n.kind {
            KIND_ACTION => {
                n_act += 1;
                if n.player == 0 {
                    n_oop += 1;
                } else {
                    n_ip += 1;
                }
            }
            KIND_CHANCE => {
                n_chance += 1;
                if first_chance_children.is_none() {
                    let valid = (0..52)
                        .filter(|&c| {
                            spot.tree.children[n.children_start as usize + c]
                                != solver::tree::SENTINEL
                        })
                        .count();
                    first_chance_children = Some((idx, n.street, valid));
                }
            }
            KIND_TERM_FOLD => {
                n_fold += 1;
                if sample_terminals.len() < 4 {
                    sample_terminals.push(format!(
                        "FOLD idx={idx} player={} put={:?} t_win={:.4} t_lose={:.4}",
                        n.player, n.put, n.t_win, n.t_lose
                    ));
                }
            }
            KIND_TERM_SHOWDOWN => {
                n_sd += 1;
                if sample_terminals.len() < 8 {
                    sample_terminals.push(format!(
                        "SD idx={idx} put={:?} t_win={:.4} t_lose={:.4} t_tie={:.4}",
                        n.put, n.t_win, n.t_lose, n.t_tie
                    ));
                }
            }
            _ => {}
        }
    }
    println!(
        "tree dump -> {path}: {} abstract lines | total_nodes={} (action={} [oop={n_oop}, ip={n_ip}], chance={n_chance}, fold={n_fold}, showdown={n_sd})",
        lines.len(),
        spot.tree.nodes.len(),
        n_act
    );
    if let Some((idx, st, cnt)) = first_chance_children {
        println!("  first chance node idx={idx} to_street={st} valid_cards={cnt}");
    }
    for t in &sample_terminals {
        println!("  terminal: {t}");
    }
    Ok(())
}

struct CliArgs {
    script: String,
    threads: usize,
    storage: Storage,
    algo: Algorithm,
    iso_override: Option<bool>,
    target_chips: f64,
    max_iters: u32,
    check_every: u32,
    dump_tree: Option<String>,
    out_json: Option<String>,
    export_cfr: Option<String>,
    dump_nodes: Option<String>,
    node_ids: Vec<String>,
    detail_node_ids: Option<std::collections::HashSet<String>>,
    verify_unfused_br: bool,
    profile: bool,
    check_plan: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return Err("usage: pio_bench <script.txt> [--threads N] [--storage f32|i16] [--algo dcfr|cfr+|pcfr+] [--iso 0|1] [--target-chips X] [--max-iters N] [--check-every N] [--dump-tree PATH] [--out PATH] [--export-cfr PATH] [--dump-nodes PATH] [--nodes id1,id2,...] [--profile]".into());
    }
    let script = args[1].clone();
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut threads = default_threads;
    let mut storage = Storage::F32;
    let mut algo = Algorithm::Dcfr;
    let mut iso_override = None;
    let mut target_chips = 0.22;
    let mut max_iters = 1000u32;
    let mut check_every = 10u32;
    let mut dump_tree = None;
    let mut out_json = None;
    let mut export_cfr = None;
    let mut dump_nodes = None;
    let mut node_ids: Vec<String> = vec![
        "r:0",
        "r:0:c",
        "r:0:b16",
        "r:0:b16:c",
        "r:0:c:c:2c",
        "r:0:b16:c:2c",
        "r:0:c:c:2c:c:c:3d",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let mut detail_node_ids: Option<std::collections::HashSet<String>> = None;
    let mut verify_unfused_br = false;
    let mut profile = false;
    let mut check_plan = false;

    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {a}"))
        };
        match a {
            "--threads" => threads = next(&mut i)?.parse().map_err(|e| format!("bad --threads: {e}"))?,
            "--storage" => {
                storage = match next(&mut i)?.as_str() {
                    "f32" => Storage::F32,
                    "i16" | "compressed" => Storage::Compressed,
                    other => return Err(format!("bad --storage: {other}")),
                };
            }
            "--algo" => algo = Algorithm::parse(&next(&mut i)?)?,
            "--iso" => {
                iso_override = Some(match next(&mut i)?.as_str() {
                    "0" | "false" | "off" => false,
                    "1" | "true" | "on" => true,
                    other => return Err(format!("bad --iso: {other}")),
                });
            }
            "--target-chips" => {
                target_chips = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --target-chips: {e}"))?
            }
            "--max-iters" => {
                max_iters = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --max-iters: {e}"))?
            }
            "--check-every" => {
                check_every = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --check-every: {e}"))?
            }
            "--dump-tree" => dump_tree = Some(next(&mut i)?),
            "--out" => out_json = Some(next(&mut i)?),
            "--export-cfr" => export_cfr = Some(next(&mut i)?),
            "--dump-nodes" => dump_nodes = Some(next(&mut i)?),
            "--nodes" => {
                node_ids = next(&mut i)?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--nodes-file" => {
                let p = next(&mut i)?;
                let content = fs::read_to_string(&p)
                    .map_err(|e| format!("read --nodes-file {p}: {e}"))?;
                node_ids = content
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .collect();
            }
            "--detail-nodes-file" => {
                let p = next(&mut i)?;
                let content = fs::read_to_string(&p)
                    .map_err(|e| format!("read --detail-nodes-file {p}: {e}"))?;
                let set: std::collections::HashSet<String> = content
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .collect();
                detail_node_ids = Some(set);
            }
            "--verify-unfused-br" => verify_unfused_br = true,
            "--profile" => profile = true,
            "--check-plan" => check_plan = true,
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    Ok(CliArgs {
        script,
        threads,
        storage,
        algo,
        iso_override,
        target_chips,
        max_iters,
        check_every,
        dump_tree,
        out_json,
        export_cfr,
        dump_nodes,
        node_ids,
        detail_node_ids,
        verify_unfused_br,
        profile,
        check_plan,
    })
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()
        .map_err(|e| format!("rayon init: {e}"))?;

    let gpu_compiled = cfg!(feature = "gpu");
    if gpu_compiled {
        return Err("pio_bench must be built without --features gpu for CPU benchmarking".into());
    }
    println!(
        "pio_bench: gpu=OFF threads={} storage={:?} algo={} target_chips={} max_iters={} check_every={}",
        rayon::current_num_threads(),
        args.storage,
        args.algo.name(),
        args.target_chips,
        args.max_iters,
        args.check_every
    );

    let text = fs::read_to_string(&args.script).map_err(|e| format!("read {}: {e}", args.script))?;
    let pio = parse_pio_script(&text)?;
    let board = pio.board.ok_or("missing set_board")?;
    let pot = pio.pot.ok_or("missing set_pot")?;
    let stack = pio.eff_stack.ok_or("missing set_eff_stack")?;
    if pio.range_oop.len() != 1326 || pio.range_ip.len() != 1326 {
        return Err("missing set_range OOP or IP".into());
    }
    let use_iso = args.iso_override.unwrap_or(pio.iso_turn);

    let config = SpotConfig {
        board: board.clone(),
        range_oop: weights_to_range_string(&pio.range_oop),
        range_ip: weights_to_range_string(&pio.range_ip),
        tree: TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
            starting_pot: pot,
            effective_stack: stack,
            rake_pct: pio.rake_pct,
            rake_cap: pio.rake_cap,
            oop: [StreetSizing::default(), StreetSizing::default(), StreetSizing::default()],
            ip: [StreetSizing::default(), StreetSizing::default(), StreetSizing::default()],
            allin_threshold: 1.0,
            add_allin: false,
            max_raises: 100,
            carry_aggressor_through_checks: Some(false),
            icm: None,
        },
    };
    let line_ops: Vec<LineOp> = pio.add_lines.iter().cloned().map(LineOp::Add).collect();

    let t_build = Instant::now();
    let spot = Arc::new(Spot::new_with_lines(config, &line_ops, None)?);
    let build_secs = t_build.elapsed().as_secs_f64();

    let t_alloc = Instant::now();
    let mut solver = Solver::with_storage(spot.clone(), args.storage);
    solver.algo = args.algo;
    solver.use_isomorphism = use_iso;
    let alloc_secs = t_alloc.elapsed().as_secs_f64();

    let pair_mass = solver.pair_weight_sum();
    let oop_mass: f64 = spot.weights[0].iter().map(|&w| w as f64).sum();
    let ip_mass: f64 = spot.weights[1].iter().map(|&w| w as f64).sum();

    println!(
        "built in {build_secs:.4}s (alloc {alloc_secs:.4}s): board={board} pot={pot} stack={stack} rake={} cap={} iso={} (script turn={} river={}, suit_perms={})",
        pio.rake_pct,
        pio.rake_cap,
        use_iso,
        pio.iso_turn,
        pio.iso_river,
        spot.suit_perms.len()
    );
    println!(
        "  hands: OOP={} (mass {oop_mass:.6}), IP={} (mass {ip_mass:.6}), compatible_pair_mass={pair_mass:.6}",
        spot.hands[0].len(),
        spot.hands[1].len()
    );
    println!(
        "  tree: nodes={} action_nodes={} tree_bytes={:.2} MB arena_bytes={:.2} MB compact_iso={} lines={}",
        spot.tree.nodes.len(),
        spot.num_action_nodes(),
        spot.tree.bytes() as f64 / 1e6,
        solver.arena_bytes() as f64 / 1e6,
        solver.has_compact_iso(),
        line_ops.len()
    );

    if let Some(ref dump_path) = args.dump_tree {
        dump_tree_info(&spot, dump_path)?;
    }

    let target_pct = args.target_chips / pot * 100.0;
    let mut iter_secs_total = 0.0f64;
    let mut check_secs_total = 0.0f64;
    let mut checks = 0u32;
    let mut last_exploit_chips = f64::NAN;
    let mut last_exploit_pct = f64::NAN;

    let t_solve = Instant::now();
    if args.profile || args.check_plan {
        let mut plan = solver::check_plan::CheckPlan::postflop(0, target_pct);
        while solver.iteration < args.max_iters {
            let ti = Instant::now();
            solver.iterate();
            iter_secs_total += ti.elapsed().as_secs_f64();

            let check = if args.check_plan {
                plan.due(solver.iteration) || solver.iteration >= args.max_iters
            } else {
                solver.iteration.is_multiple_of(args.check_every.max(1))
                    || solver.iteration >= args.max_iters
            };
            if check {
                let tc = Instant::now();
                let e = solver.exploitability();
                let dt_c = tc.elapsed().as_secs_f64();
                check_secs_total += dt_c;
                checks += 1;
                last_exploit_chips = e;
                last_exploit_pct = e / pot * 100.0;
                if args.check_plan {
                    plan.measured(solver.iteration, last_exploit_pct);
                }
                println!(
                    "iter {:5}  exploit {:8.5} chips ({:.4}% pot)  [total {:.3}s | check {:.3}s]",
                    solver.iteration,
                    e,
                    last_exploit_pct,
                    t_solve.elapsed().as_secs_f64(),
                    dt_c
                );
                if e <= args.target_chips {
                    break;
                }
            }
        }
    } else {
        let stop = AtomicBool::new(false);
        let run_opts = RunOptions {
            max_iterations: args.max_iters,
            target_exploit_pct: target_pct,
            check_every: args.check_every,
        };
        let p = solver.run(&run_opts, &stop, |p| {
            println!(
                "iter {:5}  exploit {:8.5} chips ({:.4}% pot)  [{:.3}s]",
                p.iteration, p.exploit_chips, p.exploit_pct_pot, p.elapsed_secs
            );
        });
        last_exploit_chips = p.exploit_chips;
        last_exploit_pct = p.exploit_pct_pot;
    }
    let solve_secs = t_solve.elapsed().as_secs_f64();

    // Final exact evaluation using the same average strategy
    if !solver.has_compact_iso() {
        solver.ensure_symmetric();
    }
    let half_pot = pot / 2.0;
    let denom = solver.pair_weight_sum();
    let mut ev_net = [0f64; 2];
    let mut br_net = [0f64; 2];
    for p in 0..2 {
        let cfv_avg = solver.traverse_avg(0, p, &spot.weights[1 - p], Dealt::default());
        ev_net[p] = spot.weights[p]
            .iter()
            .zip(cfv_avg.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>()
            / denom;
        let cfv_br = solver.traverse_br(0, p, &spot.weights[1 - p], Dealt::default());
        br_net[p] = spot.weights[p]
            .iter()
            .zip(cfv_br.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>()
            / denom;
    }
    let ev_pot = [half_pot + ev_net[0], half_pot + ev_net[1]];
    let mes_pot = [half_pot + br_net[0], half_pot + br_net[1]];
    let br_gain = [br_net[0] - ev_net[0], br_net[1] - ev_net[1]];
    let final_exploit = (br_gain[0] + br_gain[1]) / 2.0;

    // Root action frequencies (weighted by OOP reach * valid)
    let root_node = &spot.tree.nodes[0];
    let view = solver.node_view(&[]).map_err(|e| format!("node_view: {e}"))?;
    let root_actions: Vec<String> = (0..root_node.num_children as usize)
        .map(|i| {
            let act = spot.tree.actions[root_node.actions_start as usize + i];
            let child = spot.tree.children[root_node.children_start as usize + i];
            match act {
                Action::Fold => "f".to_string(),
                Action::Check => "c".to_string(),
                Action::Call(_) => "c".to_string(),
                Action::Bet(_) | Action::Raise(_) => {
                    let cum = spot.tree.nodes[child as usize].put[0] - half_pot;
                    if (cum - cum.round()).abs() < 1e-6 {
                        format!("b{}", cum.round() as i64)
                    } else {
                        format!("b{cum:.2}")
                    }
                }
            }
        })
        .collect();
    let mut root_freq = vec![0f64; root_node.num_children as usize];
    let mut total_w = 0f64;
    for h in &view.players[0].hands {
        let w = h.reach as f64 * h.valid as f64;
        total_w += w;
        if let Some(ref strat) = h.strategy {
            for (k, &p) in strat.iter().enumerate() {
                if k < root_freq.len() {
                    root_freq[k] += w * p as f64;
                }
            }
        }
    }
    if total_w > 0.0 {
        for x in &mut root_freq {
            *x /= total_w;
        }
    }

    println!(
        "done: iter={} solve={solve_secs:.4}s exploit={final_exploit:.5} chips ({:.4}% pot) | EV OOP={:.4} (MES {:.4}) IP={:.4} (MES {:.4}) | sum={:.4}",
        solver.iteration,
        final_exploit / pot * 100.0,
        ev_pot[0],
        mes_pot[0],
        ev_pot[1],
        mes_pot[1],
        ev_pot[0] + ev_pot[1]
    );
    if args.profile {
        println!(
            "profile: iter_total={iter_secs_total:.4}s ({:.2} ms/iter) check_total={check_secs_total:.4}s ({checks} checks, {:.2} ms/check)",
            if solver.iteration > 0 { iter_secs_total * 1000.0 / solver.iteration as f64 } else { 0.0 },
            if checks > 0 { check_secs_total * 1000.0 / checks as f64 } else { 0.0 },
        );
    }
    println!(
        "root_actions={:?} root_freq={:?}",
        root_actions,
        root_freq
            .iter()
            .map(|x| format!("{:.4}", x))
            .collect::<Vec<_>>()
    );

    // Optional post-solve independent unfused BR cross-check (timed separately, outside solve_secs).
    let unfused_br_json = if args.verify_unfused_br {
        let t_uf = Instant::now();
        let denom = solver.pair_weight_sum();
        let mut uf_br = [0.0f64; 2];
        let mut uf_avg = [0.0f64; 2];
        for p in 0..2 {
            let cfv_br = solver.traverse_br(0, p, &spot.weights[1 - p], solver::game::Dealt::default());
            let cfv_avg = solver.traverse_avg(0, p, &spot.weights[1 - p], solver::game::Dealt::default());
            uf_br[p] = spot.weights[p]
                .iter()
                .zip(cfv_br.iter())
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom;
            uf_avg[p] = spot.weights[p]
                .iter()
                .zip(cfv_avg.iter())
                .map(|(&w, &v)| w as f64 * v as f64)
                .sum::<f64>()
                / denom;
        }
        let uf_br_gain = [uf_br[0] - uf_avg[0], uf_br[1] - uf_avg[1]];
        let uf_exploit = (uf_br_gain[0] + uf_br_gain[1]) / 2.0;
        let uf_ev_pot = [uf_avg[0] + half_pot, uf_avg[1] + half_pot];
        let uf_mes_pot = [uf_br[0] + half_pot, uf_br[1] + half_pot];
        let uf_secs = t_uf.elapsed().as_secs_f64();
        println!(
            "unfused_br: secs={uf_secs:.4}s exploit={uf_exploit:.5} chips ({:.4}% pot) | EV OOP={:.4} (MES {:.4}) IP={:.4} (MES {:.4}) | diff_vs_fused={:.2e}",
            uf_exploit / pot * 100.0,
            uf_ev_pot[0],
            uf_mes_pot[0],
            uf_ev_pot[1],
            uf_mes_pot[1],
            (uf_exploit - final_exploit).abs()
        );
        Some(serde_json::json!({
            "unfused_br_secs": uf_secs,
            "ev_oop": uf_ev_pot[0],
            "ev_ip": uf_ev_pot[1],
            "ev_sum": uf_ev_pot[0] + uf_ev_pot[1],
            "mes_oop": uf_mes_pot[0],
            "mes_ip": uf_mes_pot[1],
            "br_gain_oop": uf_br_gain[0],
            "br_gain_ip": uf_br_gain[1],
            "exploit_chips": uf_exploit,
            "exploit_pct_pot": uf_exploit / pot * 100.0,
            "diff_vs_fused_chips": (uf_exploit - final_exploit).abs(),
        }))
    } else {
        None
    };

    if let Some(ref dump_nodes_path) = args.dump_nodes {
        let mut nodes_map = serde_json::Map::new();
        for nid in &args.node_ids {
            let steps = pio_node_id_to_path(&spot, nid)?;
            let nv = solver
                .node_view(&steps)
                .map_err(|e| format!("node_view({nid}): {e}"))?;
            // Walk node_idx to emit Pio-style action tokens (c/f/b<cum>)
            let mut cur = 0u32;
            for st in &steps {
                let n = &spot.tree.nodes[cur as usize];
                match st {
                    solver::PathStep::Action { index } => {
                        cur = spot.tree.children[n.children_start as usize + *index];
                    }
                    solver::PathStep::Card { card } => {
                        let c = solver::card_from_str(card)?;
                        cur = spot.tree.children[n.children_start as usize + c as usize];
                    }
                }
            }
            let n = &spot.tree.nodes[cur as usize];
            let acting = if n.kind == KIND_ACTION {
                n.player as usize
            } else {
                2
            };
            let actions: Vec<String> = if n.kind == KIND_ACTION {
                (0..n.num_children as usize)
                    .map(|i| {
                        let act = spot.tree.actions[n.actions_start as usize + i];
                        let child = spot.tree.children[n.children_start as usize + i];
                        match act {
                            Action::Fold => "f".to_string(),
                            Action::Check | Action::Call(_) => "c".to_string(),
                            Action::Bet(_) | Action::Raise(_) => {
                                let cum = spot.tree.nodes[child as usize].put[acting] - half_pot;
                                if (cum - cum.round()).abs() < 1e-6 {
                                    format!("b{}", cum.round() as i64)
                                } else {
                                    format!("b{cum:.2}")
                                }
                            }
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let na = actions.len();
            let mut strat_1326 = vec![vec![0.0f32; 1326]; na];
            let mut reach_1326 = [vec![0.0f32; 1326], vec![0.0f32; 1326]];
            let mut valid_1326 = [vec![0.0f32; 1326], vec![0.0f32; 1326]];
            let mut ev_1326: [Vec<Option<f32>>; 2] = [vec![None; 1326], vec![None; 1326]];
            let mut agg_freq = vec![0.0f64; na];
            let mut agg_w = 0.0f64;
            for p in 0..2 {
                for h in &nv.players[p].hands {
                    let ci = solver::combo_index(h.c1, h.c2);
                    reach_1326[p][ci] = h.reach;
                    valid_1326[p][ci] = h.valid;
                    ev_1326[p][ci] = h.ev;
                    if p == acting {
                        if let Some(ref s) = h.strategy {
                            let w = h.reach as f64 * h.valid as f64;
                            agg_w += w;
                            for (a, &prob) in s.iter().enumerate() {
                                if a < na {
                                    strat_1326[a][ci] = prob;
                                    agg_freq[a] += w * prob as f64;
                                }
                            }
                        }
                    }
                }
            }
            if agg_w > 0.0 {
                for x in &mut agg_freq {
                    *x /= agg_w;
                }
            }
            // Also compute reach*valid weighted aggregate EV and total reach per player at this node
            let mut node_ev_avg = [0.0f64; 2];
            let mut node_reach_sum = [0.0f64; 2];
            for p in 0..2 {
                let (mut num, mut den, mut rsum) = (0.0f64, 0.0f64, 0.0f64);
                for h in &nv.players[p].hands {
                    rsum += h.reach as f64;
                    if let Some(ev) = h.ev {
                        let w = h.reach as f64 * h.valid as f64;
                        num += ev as f64 * w;
                        den += w;
                    }
                }
                node_reach_sum[p] = rsum;
                node_ev_avg[p] = if den > 0.0 { num / den } else { f64::NAN };
            }
            let include_detail = match &args.detail_node_ids {
                Some(set) => set.contains(nid),
                None => true,
            };
            let mut entry = serde_json::json!({
                "node_id": nid,
                "node_idx": cur,
                "street": n.street,
                "player": match acting { 0 => "OOP", 1 => "IP", _ => "CHANCE" },
                "pot": n.put[0] + n.put[1],
                "actions": actions,
                "agg_freq": agg_freq,
                "reach_oop": node_reach_sum[0],
                "reach_ip": node_reach_sum[1],
                "agg_ev_oop": node_ev_avg[0],
                "agg_ev_ip": node_ev_avg[1],
            });
            if include_detail {
                let obj = entry.as_object_mut().unwrap();
                obj.insert("strategy_1326".to_string(), serde_json::json!(strat_1326));
                obj.insert("reach_oop_1326".to_string(), serde_json::json!(reach_1326[0]));
                obj.insert("reach_ip_1326".to_string(), serde_json::json!(reach_1326[1]));
                obj.insert("valid_oop_1326".to_string(), serde_json::json!(valid_1326[0]));
                obj.insert("valid_ip_1326".to_string(), serde_json::json!(valid_1326[1]));
                obj.insert("ev_oop_1326".to_string(), serde_json::json!(ev_1326[0]));
                obj.insert("ev_ip_1326".to_string(), serde_json::json!(ev_1326[1]));
            }
            nodes_map.insert(nid.clone(), entry);
        }
        let payload = serde_json::json!({
            "script": args.script,
            "gpu": false,
            "threads": rayon::current_num_threads(),
            "storage": format!("{:?}", args.storage),
            "algo": args.algo.name(),
            "compact_iso": solver.has_compact_iso(),
            "arena_bytes": solver.arena_bytes(),
            "iterations": solver.iteration,
            "solve_secs": solve_secs,
            "pot": pot,
            "ev_convention": "pot_share (matches Pio calc_ev)",
            "ev_oop": ev_pot[0],
            "ev_ip": ev_pot[1],
            "ev_sum": ev_pot[0] + ev_pot[1],
            "mes_oop": mes_pot[0],
            "mes_ip": mes_pot[1],
            "br_gain_oop": br_gain[0],
            "br_gain_ip": br_gain[1],
            "exploit_chips": final_exploit,
            "exploit_pct_pot": final_exploit / pot * 100.0,
            "root_actions": root_actions,
            "root_freq": root_freq,
            "nodes": nodes_map,
        });
        if let Some(parent) = std::path::Path::new(dump_nodes_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).ok();
            }
        }
        fs::write(dump_nodes_path, serde_json::to_string(&payload).unwrap())
            .map_err(|e| format!("write {dump_nodes_path}: {e}"))?;
        println!(
            "dumped {} nodes -> {dump_nodes_path}",
            args.node_ids.len()
        );
    }

    if let Some(ref cfr_path) = args.export_cfr {
        let tc = Instant::now();
        let bytes = solver::pio_cfr::save_pio_cfr(
            &solver,
            cfr_path,
            solver::pio_cfr::CfrSaveMode::Full,
            |_| {},
        )?;
        println!(
            "exported cfr -> {cfr_path}: {bytes} bytes in {:.3}s",
            tc.elapsed().as_secs_f64()
        );
    }

    if let Some(ref out_path) = args.out_json {
        let summary = serde_json::json!({
            "script": args.script,
            "gpu": false,
            "threads": rayon::current_num_threads(),
            "storage": format!("{:?}", args.storage),
            "algo": args.algo.name(),
            "use_isomorphism": use_iso,
            "suit_perms": spot.suit_perms.len(),
            "board": board,
            "pot": pot,
            "effective_stack": stack,
            "rake_pct": pio.rake_pct,
            "rake_cap": pio.rake_cap,
            "hands_oop": spot.hands[0].len(),
            "hands_ip": spot.hands[1].len(),
            "mass_oop": oop_mass,
            "mass_ip": ip_mass,
            "compatible_pair_mass": pair_mass,
            "nodes": spot.tree.nodes.len(),
            "action_nodes": spot.num_action_nodes(),
            "tree_bytes": spot.tree.bytes(),
            "arena_bytes": solver.arena_bytes(),
            "build_secs": build_secs,
            "alloc_secs": alloc_secs,
            "solve_secs": solve_secs,
            "iterations": solver.iteration,
            "iter_secs_total": if args.profile { Some(iter_secs_total) } else { None },
            "check_secs_total": if args.profile { Some(check_secs_total) } else { None },
            "checks": if args.profile { Some(checks) } else { None },
            "last_exploit_chips_during_run": last_exploit_chips,
            "last_exploit_pct_during_run": last_exploit_pct,
            "final_exploit_chips": final_exploit,
            "final_exploit_pct_pot": final_exploit / pot * 100.0,
            "ev_oop": ev_pot[0],
            "ev_ip": ev_pot[1],
            "ev_sum": ev_pot[0] + ev_pot[1],
            "mes_oop": mes_pot[0],
            "mes_ip": mes_pot[1],
            "br_gain_oop": br_gain[0],
            "br_gain_ip": br_gain[1],
            "root_actions": root_actions,
            "root_freq": root_freq,
            "unfused_br": unfused_br_json,
        });
        fs::write(out_path, serde_json::to_string_pretty(&summary).unwrap())
            .map_err(|e| format!("write {out_path}: {e}"))?;
        println!("wrote summary -> {out_path}");
    }

    Ok(())
}

/// Parse a Pio node ID like `r:0:b16:c:2c:c:c:3d` into GTOpen `Vec<PathStep>`.
fn pio_node_id_to_path(spot: &Spot, node_id: &str) -> Result<Vec<solver::PathStep>, String> {
    let parts: Vec<&str> = node_id.split(':').collect();
    if parts.len() < 2 || parts[0] != "r" || parts[1] != "0" {
        return Err(format!("invalid Pio node id {node_id:?} (expected prefix r:0)"));
    }
    let half = spot.tree.config.starting_pot / 2.0;
    let mut cur = 0u32;
    let mut steps = Vec::new();
    for &tok in &parts[2..] {
        let n = &spot.tree.nodes[cur as usize];
        match n.kind {
            KIND_CHANCE => {
                let c = solver::card_from_str(tok)
                    .map_err(|e| format!("node {node_id:?} bad card {tok:?}: {e}"))?;
                let next = spot.tree.children[n.children_start as usize + c as usize];
                if next == solver::tree::SENTINEL {
                    return Err(format!("node {node_id:?} card {tok:?} is blocked/invalid"));
                }
                steps.push(solver::PathStep::Card {
                    card: card_to_string(c),
                });
                cur = next;
            }
            KIND_ACTION => {
                let acting = n.player as usize;
                let mut matched = None;
                for i in 0..n.num_children as usize {
                    let act = spot.tree.actions[n.actions_start as usize + i];
                    let child = spot.tree.children[n.children_start as usize + i];
                    let label = match act {
                        Action::Fold => "f".to_string(),
                        Action::Check | Action::Call(_) => "c".to_string(),
                        Action::Bet(_) | Action::Raise(_) => {
                            let cum = spot.tree.nodes[child as usize].put[acting] - half;
                            if (cum - cum.round()).abs() < 1e-6 {
                                format!("b{}", cum.round() as i64)
                            } else {
                                format!("b{cum:.2}")
                            }
                        }
                    };
                    if label == tok {
                        matched = Some((i, child));
                        break;
                    }
                }
                let Some((idx, next)) = matched else {
                    return Err(format!(
                        "node {node_id:?} action {tok:?} not found at node_idx={cur}"
                    ));
                };
                steps.push(solver::PathStep::Action { index: idx });
                cur = next;
            }
            _ => return Err(format!("node {node_id:?} continues past terminal at {tok:?}")),
        }
    }
    Ok(steps)
}
