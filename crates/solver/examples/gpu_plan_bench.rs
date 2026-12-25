//! Benchmark: measure Build Tree + GPU Memory Analysis wall time and real Peak RSS.
//!
//! Usage: gpu_plan_bench <medium|large> <none|analyze_gpu|analyze_cpu>

use std::{sync::Arc, time::Instant};

use solver::{
    gpu_plan::{analyze_hu_gpu_memory, GpuAnalysisInput, GpuDeviceSnapshot},
    parse_sizes, Algorithm, Solver, Spot, SpotConfig, Storage, StreetSizing, TreeConfig,
};

#[cfg(target_os = "macos")]
fn peak_rss_bytes() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return 0;
    }
    let usage = unsafe { usage.assume_init() };
    usage.ru_maxrss.max(0) as u64
}

#[cfg(not(target_os = "macos"))]
fn peak_rss_bytes() -> u64 {
    0
}

fn medium_spot_config() -> SpotConfig {
    let flop = StreetSizing {
        bet: parse_sizes("33,75").unwrap(),
        raise: parse_sizes("2.5x").unwrap(),
        donk: vec![],
    };
    let later = StreetSizing {
        bet: parse_sizes("75").unwrap(),
        raise: parse_sizes("2.5x").unwrap(),
        donk: vec![],
    };
    SpotConfig {
        board: "Td9d6h".into(),
        range_oop: "QQ+,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,AKo,AQo,AJo"
            .into(),
        range_ip: "QQ+,JJ,TT,99,88,77,66,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s,AKo,AQo"
            .into(),
        tree: TreeConfig {
            starting_pot: 20.0,
            effective_stack: 120.0,
            oop: [flop.clone(), later.clone(), later.clone()],
            ip: [flop, later.clone(), later],
            ..Default::default()
        },
    }
}

fn large_spot_config() -> SpotConfig {
    let text = include_str!("../../../bench_spot.json");
    serde_json::from_str(text).expect("valid bench_spot.json")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let size = args.get(1).map(String::as_str).unwrap_or("medium");
    let mode = args.get(2).map(String::as_str).unwrap_or("analyze_gpu");

    let cfg = match size {
        "medium" => medium_spot_config(),
        "large" => large_spot_config(),
        other => panic!("unknown size {other} (use medium|large)"),
    };

    let t0 = Instant::now();
    let spot = Arc::new(Spot::new(cfg).expect("spot build"));
    let _solver = Solver::with_storage(spot.clone(), Storage::Compressed);
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let rss_after_build = peak_rss_bytes();

    let t1 = Instant::now();
    let analyzed_mode = match mode {
        "none" => "disabled".to_string(),
        "analyze_gpu" => {
            // 16 GB budget (triggers grouping or terminal scratch on large trees, full resident on medium)
            let snap = GpuDeviceSnapshot::new(
                Some("Bench GPU".into()),
                16 * 1024 * 1024 * 1024,
                15 * 1024 * 1024 * 1024,
                4 * 1024 * 1024 * 1024,
            );
            let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
            let a = analyze_hu_gpu_memory(&spot, &input, Some(snap));
            format!("{:?}", a.mode)
        }
        "analyze_cpu" => {
            let input = GpuAnalysisInput::for_spot(Storage::Compressed, Algorithm::Dcfr, true);
            let a = analyze_hu_gpu_memory(&spot, &input, None);
            format!("{:?}", a.mode)
        }
        other => panic!("unknown mode {other} (use none|analyze_gpu|analyze_cpu)"),
    };
    let analyze_ms = t1.elapsed().as_secs_f64() * 1e3;
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    let peak_rss = peak_rss_bytes();

    println!(
        "size={size} mode={mode} result={analyzed_mode} nodes={} action_nodes={} build_ms={build_ms:.1} analyze_ms={analyze_ms:.1} total_ms={total_ms:.1} rss_after_build_mb={:.1} peak_rss_mb={:.1} extra_rss_mb={:.1}",
        spot.tree.nodes.len(),
        spot.num_action_nodes(),
        rss_after_build as f64 / (1024.0 * 1024.0),
        peak_rss as f64 / (1024.0 * 1024.0),
        peak_rss.saturating_sub(rss_after_build) as f64 / (1024.0 * 1024.0),
    );
}
