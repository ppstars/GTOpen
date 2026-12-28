//! PioSOLVER 3.0 `.cfr` binary writer and reader for GTOpen's heads-up postflop `Solver`.
//!
//! Format summary (version 3.0, little-endian):
//! - Header `0x0000..0x1000`: magic `0x48134ADE`, major=3, minor=0, `u64` footer
//!   info offset at `+0x08`, build tag `"f8b6f95"` at `+0x18`.
//! - Root node starts at `0x1000`, stored in pre-order depth-first layout.
//! - Each node: `0x40`-byte header + optional data block + optional extra struct
//!   + children (recursively).
//! - Action node strategies written with flag `0x2000` (IEEE 754 binary16 encoded
//!   probabilities for the first `n - 1` actions, `round16((n - 1) * 1326)` u16s).
//! - Chance nodes carry a `0x5338`-byte extra struct with a 4x16-byte suit
//!   isomorphism table at `+0x52E4` and lazy-load subtree `(start, end)` offsets
//!   at `+0x5328` / `+0x5330`.
//! - Small saves (`CfrSaveMode::Small`) match Pio `no_rivers`: Turn chance nodes
//!   emit 1 placeholder river child with flag `0x4` (and `0x2`) set and no river
//!   strategy data blocks.
//! - Footer at `info_offset`: `u64` byte length + UTF-8 `#Key#Value\n` lines
//!   (or empty if `info_offset == file_size`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::cards::{
    card_to_string, cards_to_string, combo_from_index, combo_index, permute_card, suit, Card,
    NUM_COMBOS,
};
use crate::cfr::Solver;
use crate::game::{Dealt, Spot, SpotConfig};
use crate::range::Range;
use crate::store::Storage;
use crate::tree::{
    parse_sizes, Action, BetSize, StreetSizing, TreeConfig, KIND_ACTION, KIND_CHANCE,
    KIND_TERM_FOLD, KIND_TERM_SHOWDOWN, OOP, SENTINEL,
};

const CFR_MAGIC: u32 = 0x4813_4ADE;
const CFR_MAJOR: u8 = 3;
const CFR_MINOR: u8 = 0;
const CFR_HEADER_SIZE: u64 = 0x1000;
const CFR_NODE_HEADER_SIZE: usize = 0x40;
const CFR_BUILD_TAG: &[u8] = b"f8b6f95";

const TYPE_OOP: u8 = 0;
const TYPE_IP: u8 = 1;
const TYPE_CHANCE: u8 = 2;
const TYPE_END: u8 = 3;
const TYPE_ROOT: u8 = 4;
const TYPE_SPLIT: u8 = 0x0C;

const EXTRA_SIZE_DECISION: usize = 0x55C;
const EXTRA_SIZE_CHANCE: usize = 0x5338;
const EXTRA_SIZE_END: usize = 0x18;
const EXTRA_SIZE_ROOT: usize = 0x28;

const FLAG_NO_RIVERS_CHANCE: u64 = 0x0004;
const FLAG_CHANCE_PLACEHOLDER_PAIR: u64 = 0x0006; // 0x4 | 0x2
const FLAG_ROOT_NO_RIVERS: u64 = 0x0010;
const FLAG_ROOT_BASE: u64 = 0x0020;
const FLAG_RAKE: u64 = 0x0200;
const FLAG_COMPRESSED: u64 = 0x2000;
const FLAG_FULL: u64 = 0x8000;

const TWO_POW_NEG_23: f32 = 1.0 / 8_388_608.0; // 2^-23

/// Save mode for PioSOLVER 3.0 `.cfr` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfrSaveMode {
    /// Flop + Turn strategies; Turn chance nodes emit a single placeholder river
    /// child with flag `0x4` set (no river strategy data blocks), matching Pio `no_rivers` saves.
    Small,
    /// Flop + Turn + River strategies (with suit isomorphism and lazy-load offsets).
    Full,
}

/// Progress reported during `.cfr` saving.
#[derive(Debug, Clone)]
pub struct CfrSaveProgress {
    pub phase: &'static str,
    pub bytes_written: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
}

/// Progress reported during `.cfr` loading.
#[derive(Debug, Clone)]
pub struct CfrLoadProgress {
    pub phase: &'static str,
    pub bytes_read: u64,
    pub bytes_total: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
}

/// Optional GTOpen metadata embedded in the `.cfr` info footer (ignored by PioSOLVER)
/// so GTOpen roundtrips exact `TreeConfig`, chip scaling, iteration, and positions.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GtopenMeta {
    tree: TreeConfig,
    chip_scale: f64,
    iteration: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    positions: Option<[String; 2]>,
}

// ============================================================================
// Card / suit conversions between GTOpen and PioSOLVER
// ============================================================================

/// Convert GTOpen card (`0=2c .. 51=As`) to Pio internal card (`0=As .. 51=2c`).
#[inline]
fn gto_to_pio_card(c: Card) -> u8 {
    51 - c
}

/// Convert Pio internal card (`0=As .. 51=2c`) to GTOpen card (`0=2c .. 51=As`).
#[inline]
fn pio_to_gto_card(c: u8) -> Card {
    51 - c
}

/// Convert GTOpen suit (`0=c, 1=d, 2=h, 3=s`) to Pio suit (`0=s, 1=h, 2=d, 3=c`).
#[inline]
fn gto_to_pio_suit(s: u8) -> u8 {
    3 - s
}

/// Convert Pio suit (`0=s, 1=h, 2=d, 3=c`) to GTOpen suit (`0=c, 1=d, 2=h, 3=s`).
#[inline]
fn pio_to_gto_suit(s: u8) -> u8 {
    3 - s
}

#[inline]
fn round16(x: usize) -> usize {
    if x == 0 {
        0
    } else {
        x + 15 - (x - 1) % 16
    }
}

// ============================================================================
// IEEE 754 binary16 encoding & decoding for Pio 0x2000 compressed strategies
// ============================================================================

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // clamp to max finite f16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + half - 1 + lsb) >> shift;
        return sign | (rounded as u16);
    }

    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0FFF + lsb;
    if rounded >= 0x0080_0000 {
        let ne = new_exp + 1;
        if ne >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((ne as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
fn encode_pio_prob_f16(p: f32) -> u16 {
    let p = if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let q = if p <= 0.5 {
        p * 65536.0
    } else {
        (p - (1.0 + TWO_POW_NEG_23)) * 65536.0
    };
    f32_to_f16(q)
}

#[inline]
fn decode_pio_prob_f16(bits: u16) -> f32 {
    let x = f16_to_f32(bits);
    let mut p = x / 65536.0;
    if x < 0.0 {
        p += 1.0 + TWO_POW_NEG_23;
    }
    if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

// ============================================================================
// Pio data_size helper (mirrors FUN_140085960)
// ============================================================================

fn pio_data_size(ntype: u8, flags: u64, nchildren: usize, nhands: usize, b27: u8) -> usize {
    if ntype == TYPE_ROOT {
        return 0x2970;
    }
    if ntype == TYPE_SPLIT {
        return (b27 as usize) * 0x2A4;
    }
    if ntype > 1 {
        return 0;
    }
    if nchildren <= 1 {
        return 0;
    }
    if (flags & FLAG_FULL) == 0 {
        let x = nhands * (nchildren - 1);
        if (flags & FLAG_COMPRESSED) != 0 {
            round16(x) * 2
        } else {
            x * 4
        }
    } else {
        let x = nchildren * nhands;
        let y = x - nhands;
        if (flags & FLAG_COMPRESSED) != 0 {
            (round16(2 * x) + round16(y)) * 2
        } else {
            (x + y) * 4
        }
    }
}

fn pio_extra_size(ntype: u8) -> usize {
    match ntype {
        TYPE_OOP | TYPE_IP => EXTRA_SIZE_DECISION,
        TYPE_CHANCE => EXTRA_SIZE_CHANCE,
        TYPE_END => EXTRA_SIZE_END,
        TYPE_ROOT => EXTRA_SIZE_ROOT,
        _ => 0,
    }
}

// ============================================================================
// Writer
// ============================================================================

/// Compute an integer-friendly chip scale so `starting_pot`, `effective_stack`,
/// and all `node.put` contributions fit in `u16` (`0..=65535`).
fn compute_chip_scale(spot: &Spot) -> f64 {
    let cfg = &spot.tree.config;
    let half = cfg.starting_pot / 2.0;
    let mut max_val = cfg.starting_pot.max(cfg.effective_stack).max(1.0);
    let mut has_frac = (cfg.starting_pot - cfg.starting_pot.round()).abs() > 1e-4
        || (cfg.effective_stack - cfg.effective_stack.round()).abs() > 1e-4;

    for n in &spot.tree.nodes {
        for p in 0..2 {
            let v = (n.put[p] - half).max(0.0);
            if v > max_val {
                max_val = v;
            }
            if !has_frac && (v - v.round()).abs() > 1e-4 {
                has_frac = true;
            }
        }
    }

    if max_val > 65535.0 {
        return 65000.0 / max_val;
    }
    if !has_frac {
        return 1.0;
    }
    // Try 10x or 100x if it stays inside u16
    for &s in &[100.0, 10.0, 2.0] {
        if max_val * s <= 65535.0 {
            return s;
        }
    }
    1.0
}

#[inline]
fn scale_u16(val: f64, scale: f64) -> u16 {
    (val * scale).round().clamp(0.0, u16::MAX as f64) as u16
}

/// Sort GTOpen actions into Pio's canonical order:
/// largest bet/raise -> smallest bet/raise -> call/check -> fold.
fn pio_action_order(actions: &[Action]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..actions.len()).collect();
    indices.sort_by(|&ia, &ib| {
        let key = |a: Action| -> (u8, i64) {
            match a {
                Action::Raise(x) | Action::Bet(x) => (0, -(x * 1e6).round() as i64),
                Action::Call(_) | Action::Check => (1, 0),
                Action::Fold => (2, 0),
            }
        };
        key(actions[ia]).cmp(&key(actions[ib]))
    });
    indices
}

/// Build the 4x16-byte Pio suit isomorphism table and representative-suit mask
/// for a chance node with `pio_board` (GTOpen card indices).
///
/// Returns `(suit_table_bytes, is_rep_gto_suit)`:
/// - `is_rep_gto_suit[gs]` is true iff GTOpen suit `gs` is the canonical Pio
///   representative of its orbit (smallest Pio suit = largest GTOpen suit).
fn build_pio_suit_table(
    spot: &Spot,
    use_iso: bool,
    pio_board: &[Card],
) -> ([u8; 64], [bool; 4]) {
    let mut table = [0u8; 64];
    let mut is_rep_gto = [true; 4];

    if !use_iso || spot.suit_perms.len() <= 1 {
        return (table, is_rep_gto);
    }

    // Find all permutations in `spot.suit_perms` that fix `pio_board` pointwise.
    let valid_perms: Vec<&[u8; 4]> = spot
        .suit_perms
        .iter()
        .filter(|pm| pio_board.iter().all(|&c| permute_card(c, pm) == c))
        .collect();

    if valid_perms.len() <= 1 {
        return (table, is_rep_gto);
    }

    // For each GTOpen suit `gs`, find the orbit's Pio representative = smallest
    // Pio suit (`3 - gs_other`), i.e., largest GTOpen suit in the orbit.
    let mut rep_pio_of_pio = [0u8; 4];
    for ps in 0..4u8 {
        let gs = pio_to_gto_suit(ps);
        let mut best_ps = ps;
        for pm in &valid_perms {
            let mapped_gs = pm[gs as usize];
            let mapped_ps = gto_to_pio_suit(mapped_gs);
            if mapped_ps < best_ps {
                best_ps = mapped_ps;
            }
        }
        rep_pio_of_pio[ps as usize] = best_ps;
        is_rep_gto[gs as usize] = best_ps == ps;
    }

    // Populate the 4x16-byte table:
    // - Representative suit `ps`: list of omitted Pio suits mapping to `ps`, ascending, padded with 0.
    // - Omitted suit `ps`: [-1, rep_ps, 0, 0].
    for ps in 0..4u8 {
        let base = ps as usize * 16;
        let rep = rep_pio_of_pio[ps as usize];
        let mut entry = [0i32; 4];
        if rep != ps {
            entry[0] = -1;
            entry[1] = rep as i32;
        } else {
            let mut k = 0usize;
            for other in 0..4u8 {
                if other != ps && rep_pio_of_pio[other as usize] == ps {
                    entry[k] = other as i32;
                    k += 1;
                }
            }
        }
        for (i, &v) in entry.iter().enumerate() {
            table[base + i * 4..base + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    (table, is_rep_gto)
}

/// Find the index `k` in `spot.suit_perms` matching permutation `pm`.
fn find_perm_idx(spot: &Spot, pm: &[u8; 4]) -> Option<usize> {
    spot.suit_perms.iter().position(|p| p == pm)
}

/// Format GTOpen `StreetSizing` lists into Pio `#...#` lines.
fn format_pio_sizes(list: &[BetSize]) -> String {
    let mut parts = Vec::new();
    for s in list {
        match s {
            BetSize::PotPct(p) => {
                if (*p - p.round()).abs() < 1e-6 {
                    parts.push(format!("{}", p.round() as i64));
                } else {
                    parts.push(format!("{p}"));
                }
            }
            BetSize::PrevMult(m) => {
                parts.push(format!("{m}x"));
            }
            BetSize::AllIn => {
                parts.push("a".to_string());
            }
        }
    }
    parts.join(" ")
}

fn build_info_text(solver: &Solver, chip_scale: f64) -> String {
    let spot = &solver.spot;
    let cfg = &spot.tree.config;
    let mut lines = Vec::new();
    lines.push("#Type#NoLimit".to_string());

    // Build compact range strings from actual weights
    let mut r_oop = Range::default();
    for h in &spot.hands[0] {
        r_oop.weights[combo_index(h.c1, h.c2)] = h.weight;
    }
    let mut r_ip = Range::default();
    for h in &spot.hands[1] {
        r_ip.weights[combo_index(h.c1, h.c2)] = h.weight;
    }
    lines.push(format!("#Range0#{}", r_oop.to_string_compact()));
    lines.push(format!("#Range1#{}", r_ip.to_string_compact()));

    if cfg.rake_pct > 0.0 {
        lines.push("#Rake.Enabled#True".to_string());
        lines.push(format!("#Rake.Fraction#{}", cfg.rake_pct));
        lines.push(format!(
            "#Rake.Cap#{}",
            (cfg.rake_cap * chip_scale).round() as i64
        ));
    } else {
        lines.push("#Rake.Enabled#False".to_string());
    }

    let board_str = spot
        .board
        .iter()
        .map(|&c| card_to_string(c))
        .collect::<Vec<_>>()
        .join(" ");
    lines.push(format!("#Board#{board_str}"));
    lines.push(format!(
        "#Pot#{}",
        scale_u16(cfg.starting_pot, chip_scale)
    ));
    lines.push(format!(
        "#EffectiveStacks#{}",
        scale_u16(cfg.effective_stack, chip_scale)
    ));
    lines.push(format!(
        "#AllinThreshold#{}",
        (cfg.allin_threshold * 100.0).round() as i64
    ));
    lines.push("#CapEnabled#True".to_string());
    lines.push(format!(
        "#CapPerStreet#{}\\n{}\\n{}",
        cfg.max_raises, cfg.max_raises, cfg.max_raises
    ));

    let street_names = ["FlopConfig", "TurnConfig", "RiverConfig"];
    for (st, name) in street_names.iter().enumerate() {
        let oop = &cfg.oop[st];
        let ip = &cfg.ip[st];
        if !oop.bet.is_empty() {
            lines.push(format!("#{name}.BetSize#{}", format_pio_sizes(&oop.bet)));
        }
        if !oop.raise.is_empty() {
            lines.push(format!(
                "#{name}.RaiseSize#{}",
                format_pio_sizes(&oop.raise)
            ));
        }
        if !oop.donk.is_empty() {
            lines.push(format!(
                "#{name}.DonkBetSize#{}",
                format_pio_sizes(&oop.donk)
            ));
        }
        if cfg.add_allin {
            lines.push(format!("#{name}.AddAllin#True"));
        }
        if !ip.bet.is_empty() {
            lines.push(format!("#{name}IP.BetSize#{}", format_pio_sizes(&ip.bet)));
        }
        if !ip.raise.is_empty() {
            lines.push(format!(
                "#{name}IP.RaiseSize#{}",
                format_pio_sizes(&ip.raise)
            ));
        }
        if cfg.add_allin {
            lines.push(format!("#{name}IP.AddAllin#True"));
        }
    }

    // Embed exact GTOpen metadata for lossless GTOpen roundtrip (Pio ignores unknown keys).
    let meta = GtopenMeta {
        tree: cfg.clone(),
        chip_scale,
        iteration: solver.iteration,
        positions: solver.positions.clone(),
    };
    if let Ok(json) = serde_json::to_string(&meta) {
        lines.push(format!("#GTOpen.Config#{json}"));
    }

    lines.join("\n") + "\n"
}

struct CfrWriter<'a, F: FnMut(CfrSaveProgress)> {
    solver: &'a Solver,
    mode: CfrSaveMode,
    chip_scale: f64,
    start_pot_u16: u16,
    rake_pct: f64,
    rake_cap_scaled: f64,
    w: BufWriter<File>,
    pos: u64,
    /// `(extra_offsets_file_pos, children_start, subtree_end)` to patch at the end.
    chance_patches: Vec<(u64, u64, u64)>,
    nodes_done: u64,
    nodes_total: u64,
    on_progress: F,
    /// Precomputed combo_index -> hand index in `spot.hands[p]` (or `u16::MAX`).
    hand_combo_idx: [Vec<u16>; 2],
    /// Union of OOP and IP starting ranges (indexed by combo_index 0..1326),
    /// used for Pio's compacted strength-sorted river hand layout.
    in_union: [bool; NUM_COMBOS],
    /// Cached river hand order for the current 5-card Pio board:
    /// `(pio_board5, river_combo_indices)`.
    river_order_cache: Option<([u8; 5], Vec<usize>)>,
    /// Reusable scratch buffers to avoid per-node heap allocations.
    sigma_buf: Vec<f32>,
    full_strat_buf: Vec<f32>,
    f16_bytes_buf: Vec<u8>,
}

impl<'a, F: FnMut(CfrSaveProgress)> CfrWriter<'a, F> {
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        self.w.write_all(data).map_err(|e| e.to_string())?;
        self.pos += data.len() as u64;
        Ok(())
    }

    fn write_zeros(&mut self, mut n: usize) -> Result<(), String> {
        const ZEROS: [u8; 4096] = [0u8; 4096];
        while n > 0 {
            let chunk = n.min(ZEROS.len());
            self.write_bytes(&ZEROS[..chunk])?;
            n -= chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_node_header(
        &mut self,
        has_data: bool,
        has_extra: bool,
        flags: u64,
        pio_board: &[Card],
        ntype: u8,
        nchildren: u16,
        nhands: u16,
        oop_chips: u16,
        ip_chips: u16,
    ) -> Result<(), String> {
        let mut hdr = [0u8; CFR_NODE_HEADER_SIZE];
        let p_data: u64 = if has_data { 1 } else { 0 };
        let p_extra: u64 = if has_extra { 1 } else { 0 };
        let p_ch: u64 = if nchildren > 0 { 1 } else { 0 };

        hdr[0x00..0x08].copy_from_slice(&p_data.to_le_bytes());
        hdr[0x08..0x10].copy_from_slice(&p_extra.to_le_bytes());
        hdr[0x10..0x18].copy_from_slice(&p_ch.to_le_bytes());
        hdr[0x18..0x20].copy_from_slice(&flags.to_le_bytes());

        for (i, &c) in pio_board.iter().take(5).enumerate() {
            hdr[0x20 + i] = gto_to_pio_card(c);
        }
        hdr[0x25] = pio_board.len() as u8;
        hdr[0x26] = ntype;
        hdr[0x27] = 2; // matches Pio 3.x standard b27
        hdr[0x28..0x2A].copy_from_slice(&nchildren.to_le_bytes());
        hdr[0x2A..0x2C].copy_from_slice(&nhands.to_le_bytes());
        hdr[0x2E..0x30].copy_from_slice(&oop_chips.to_le_bytes());
        hdr[0x30..0x32].copy_from_slice(&ip_chips.to_le_bytes());
        hdr[0x32..0x34].copy_from_slice(&self.start_pot_u16.to_le_bytes());

        self.write_bytes(&hdr)
    }

    fn river_order_for(&mut self, pio_board: &[Card]) -> &[usize] {
        let b5 = [
            gto_to_pio_card(pio_board[0]),
            gto_to_pio_card(pio_board[1]),
            gto_to_pio_card(pio_board[2]),
            gto_to_pio_card(pio_board[3]),
            gto_to_pio_card(pio_board[4]),
        ];
        let hit = self
            .river_order_cache
            .as_ref()
            .map_or(false, |(cached_b5, _)| *cached_b5 == b5);
        if !hit {
            let order = pio_river_order(&b5, &self.in_union);
            self.river_order_cache = Some((b5, order));
        }
        &self.river_order_cache.as_ref().unwrap().1
    }

    fn write_end_node(
        &mut self,
        pio_board: &[Card],
        oop_chips: u16,
        ip_chips: u16,
    ) -> Result<(), String> {
        let has_rake = self.rake_pct > 0.0;
        let flags = if has_rake { FLAG_RAKE } else { 0 };
        let nhands = if pio_board.len() == 5 {
            self.river_order_for(pio_board).len() as u16
        } else {
            NUM_COMBOS as u16
        };
        self.write_node_header(
            false,
            has_rake,
            flags,
            pio_board,
            TYPE_END,
            0,
            nhands,
            oop_chips,
            ip_chips,
        )?;
        if has_rake {
            let oop_c = oop_chips as f64;
            let ip_c = ip_chips as f64;
            let sp = self.start_pot_u16 as f64;
            let matched = sp + 2.0 * oop_c.min(ip_c);
            let mut r = matched * self.rake_pct;
            if self.rake_cap_scaled > 0.0 {
                r = r.min(self.rake_cap_scaled);
            }
            let val0 = (sp + ip_c - r) as f32;
            let val1 = (sp + oop_c - r) as f32;
            let mut extra = [0u8; EXTRA_SIZE_END];
            extra[0..4].copy_from_slice(&val0.to_le_bytes());
            extra[4..8].copy_from_slice(&val1.to_le_bytes());
            extra[8..12].copy_from_slice(&val1.to_le_bytes());
            self.write_bytes(&extra)?;
        }
        self.bump_node();
        Ok(())
    }

    fn bump_node(&mut self) {
        self.nodes_done += 1;
        if self.nodes_done & 0xFF == 0 {
            (self.on_progress)(CfrSaveProgress {
                phase: "writing",
                bytes_written: self.pos,
                nodes_done: self.nodes_done,
                nodes_total: self.nodes_total,
            });
        }
    }

    /// Recursive pre-order writer.
    ///
    /// - `gto_idx`: canonical node index in `solver.spot.tree`
    /// - `pio_board`: current board in Pio-stored space (GTOpen card indices)
    /// - `gto_dealt`: cards dealt along the GTOpen canonical branch
    /// - `cur_perm`: GTOpen suit permutation mapping Pio-stored suits -> GTOpen-canonical suits
    /// - `omit_data`: true inside `Small` save river placeholder subtrees
    fn write_subtree(
        &mut self,
        gto_idx: u32,
        pio_board: &[Card],
        gto_dealt: Dealt,
        cur_perm: [u8; 4],
        omit_data: bool,
    ) -> Result<(), String> {
        let spot = &self.solver.spot;
        let node = &spot.tree.nodes[gto_idx as usize];
        let half = spot.tree.config.starting_pot / 2.0;
        let oop_chips = scale_u16((node.put[0] - half).max(0.0), self.chip_scale);
        let ip_chips = scale_u16((node.put[1] - half).max(0.0), self.chip_scale);

        match node.kind {
            KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => {
                self.write_end_node(pio_board, oop_chips, ip_chips)
            }
            KIND_ACTION => {
                let na = node.num_children as usize;
                let act_start = node.actions_start as usize;
                let actions = &spot.tree.actions[act_start..act_start + na];
                let order = pio_action_order(actions);
                let ntype = if node.player == OOP { TYPE_OOP } else { TYPE_IP };
                let has_data = !omit_data && na > 1;
                let flags = FLAG_COMPRESSED;
                let is_river = pio_board.len() == 5;
                let nhands_pio = if is_river {
                    self.river_order_for(pio_board).len()
                } else {
                    NUM_COMBOS
                };

                self.write_node_header(
                    has_data,
                    false,
                    flags,
                    pio_board,
                    ntype,
                    na as u16,
                    nhands_pio as u16,
                    oop_chips,
                    ip_chips,
                )?;

                if has_data {
                    let p = node.player as usize;
                    let nh = spot.hands[p].len();
                    self.sigma_buf.resize(na * nh, 0.0);
                    self.solver
                        .average_strategy_into(gto_idx, node, &mut self.sigma_buf[..na * nh]);

                    // Expand into (na - 1) x 1326 in Pio action order, applying `cur_perm`.
                    let n_minus_1 = na - 1;
                    let total_1326 = n_minus_1 * NUM_COMBOS;
                    let uniform = 1.0 / na as f32;
                    self.full_strat_buf.resize(total_1326, uniform);
                    self.full_strat_buf[..total_1326].fill(uniform);

                    let k_perm = find_perm_idx(spot, &cur_perm);
                    match k_perm {
                        Some(k) if k != 0 => {
                            let tbl = &spot.hand_perm[p][k];
                            for (i, &ci) in self.hand_combo_idx[p].iter().enumerate() {
                                let gto_h = tbl[i] as usize;
                                for (pio_a, &gto_a) in order[..n_minus_1].iter().enumerate() {
                                    self.full_strat_buf[pio_a * NUM_COMBOS + ci as usize] =
                                        self.sigma_buf[gto_a * nh + gto_h];
                                }
                            }
                        }
                        _ => {
                            for (i, &ci) in self.hand_combo_idx[p].iter().enumerate() {
                                for (pio_a, &gto_a) in order[..n_minus_1].iter().enumerate() {
                                    self.full_strat_buf[pio_a * NUM_COMBOS + ci as usize] =
                                        self.sigma_buf[gto_a * nh + i];
                                }
                            }
                        }
                    }

                    // Encode as IEEE 754 binary16 with round16 padding.
                    // On river (street 5), compact to `nhands_pio` in strength-sorted order.
                    let total_elems = n_minus_1 * nhands_pio;
                    let padded = round16(total_elems);
                    self.f16_bytes_buf.clear();
                    self.f16_bytes_buf.reserve(padded * 2);
                    if is_river {
                        let r_ord = &self.river_order_cache.as_ref().unwrap().1;
                        for pio_a in 0..n_minus_1 {
                            let base = pio_a * NUM_COMBOS;
                            for &ci in r_ord {
                                let bits = encode_pio_prob_f16(self.full_strat_buf[base + ci]);
                                self.f16_bytes_buf.extend_from_slice(&bits.to_le_bytes());
                            }
                        }
                    } else {
                        for &prob in &self.full_strat_buf[..total_1326] {
                            let bits = encode_pio_prob_f16(prob);
                            self.f16_bytes_buf.extend_from_slice(&bits.to_le_bytes());
                        }
                    }
                    for _ in total_elems..padded {
                        self.f16_bytes_buf.extend_from_slice(&[0u8, 0u8]);
                    }
                    let bytes = std::mem::take(&mut self.f16_bytes_buf);
                    let res = self.write_bytes(&bytes);
                    self.f16_bytes_buf = bytes;
                    res?;
                }

                self.bump_node();

                let ch_start = node.children_start as usize;
                for &gto_a in &order {
                    let child_idx = spot.tree.children[ch_start + gto_a];
                    self.write_subtree(child_idx, pio_board, gto_dealt, cur_perm, omit_data)?;
                }
                Ok(())
            }
            KIND_CHANCE => {
                // All-in runout (action-free): Pio terminates immediately in a TYPE_END node.
                if self.solver.action_free_runout(node) {
                    return self.write_end_node(pio_board, oop_chips, ip_chips);
                }

                let is_turn_to_river = pio_board.len() == 4;
                let is_small_placeholder = self.mode == CfrSaveMode::Small && is_turn_to_river;

                let (suit_table, is_rep_gto) =
                    build_pio_suit_table(spot, self.solver.use_isomorphism, pio_board);

                let ch_start_arena = node.children_start as usize;

                if is_small_placeholder {
                    // Emit 1 placeholder river child with flag 0x4 (0x6) set and no strategy data.
                    let mut placeholder_card = None;
                    for pio_c in 0..52u8 {
                        let c = pio_to_gto_card(pio_c);
                        if !pio_board.contains(&c)
                            && spot.tree.children[ch_start_arena + c as usize] != SENTINEL
                        {
                            placeholder_card = Some(c);
                            break;
                        }
                    }
                    let rc = placeholder_card
                        .ok_or_else(|| "no valid river card for small-save placeholder".to_string())?;

                    self.write_node_header(
                        false,
                        true,
                        FLAG_CHANCE_PLACEHOLDER_PAIR,
                        pio_board,
                        TYPE_CHANCE,
                        1,
                        NUM_COMBOS as u16,
                        oop_chips,
                        ip_chips,
                    )?;

                    // Write 0x5338-byte extra struct
                    self.write_zeros(0x52E4)?;
                    self.write_bytes(&suit_table)?;
                    self.write_zeros(4)?; // +0x5324..+0x5328
                    let patch_pos = self.pos;
                    self.write_zeros(16)?; // +0x5328..+0x5338 (patched later)

                    let children_start = self.pos;
                    self.bump_node();

                    let mut next_board = [0u8; 5];
                    next_board[..4].copy_from_slice(&pio_board[..4]);
                    next_board[4] = rc;

                    let c_in_gto = permute_card(rc, &cur_perm);
                    let child_gto = spot.tree.children[ch_start_arena + c_in_gto as usize];
                    self.write_subtree(
                        child_gto,
                        &next_board[..5],
                        gto_dealt.push(c_in_gto),
                        cur_perm,
                        true,
                    )?;

                    let subtree_end = self.pos;
                    self.chance_patches
                        .push((patch_pos, children_start, subtree_end));
                    return Ok(());
                }

                // Normal chance node: collect canonical representative cards in Pio order (0..52).
                let mut rep_cards = Vec::with_capacity(49);
                for pio_c in 0..52u8 {
                    let c = pio_to_gto_card(pio_c);
                    if pio_board.contains(&c) {
                        continue;
                    }
                    if !is_rep_gto[suit(c) as usize] {
                        continue;
                    }
                    let c_in_gto = permute_card(c, &cur_perm);
                    if spot.tree.children[ch_start_arena + c_in_gto as usize] == SENTINEL {
                        continue;
                    }
                    rep_cards.push(c);
                }

                self.write_node_header(
                    false,
                    true,
                    0,
                    pio_board,
                    TYPE_CHANCE,
                    rep_cards.len() as u16,
                    NUM_COMBOS as u16,
                    oop_chips,
                    ip_chips,
                )?;

                // Write 0x5338-byte extra struct
                self.write_zeros(0x52E4)?;
                self.write_bytes(&suit_table)?;
                self.write_zeros(4)?;
                let patch_pos = self.pos;
                self.write_zeros(16)?;

                let children_start = self.pos;
                self.bump_node();

                let valid_gto_perms = if self.solver.use_isomorphism && spot.suit_perms.len() > 1 {
                    spot.perms_fixing(&gto_dealt)
                } else {
                    Vec::new()
                };

                let next_len = pio_board.len() + 1;
                let mut next_board = [0u8; 5];
                next_board[..pio_board.len()].copy_from_slice(pio_board);

                for &c in &rep_cards {
                    next_board[pio_board.len()] = c;
                    let c_in_gto = permute_card(c, &cur_perm);

                    let (gto_rep, next_perm) = if !valid_gto_perms.is_empty() {
                        let mut rep = c_in_gto;
                        let mut k_rep = 0usize;
                        let mut k_is_swap = false;
                        for &k in &valid_gto_perms {
                            let pm = &spot.suit_perms[k];
                            let pc = permute_card(c_in_gto, pm);
                            // Prefer a pure transposition (order-2 swap fixing other suits)
                            // when tying on the same canonical rep, matching Pio's suit table.
                            let is_swap = pm[suit(c_in_gto) as usize] == suit(pc)
                                && pm[suit(pc) as usize] == suit(c_in_gto)
                                && (0..4u8).all(|s| {
                                    s == suit(c_in_gto) || s == suit(pc) || pm[s as usize] == s
                                });
                            if pc < rep || (pc == rep && is_swap && !k_is_swap) {
                                rep = pc;
                                k_rep = k;
                                k_is_swap = is_swap;
                            }
                        }
                        let step = spot.suit_perms[k_rep];
                        let mut composed = [0u8; 4];
                        for s in 0..4 {
                            composed[s] = step[cur_perm[s] as usize];
                        }
                        (rep, composed)
                    } else {
                        (c_in_gto, cur_perm)
                    };

                    let child_gto = spot.tree.children[ch_start_arena + gto_rep as usize];
                    self.write_subtree(
                        child_gto,
                        &next_board[..next_len],
                        gto_dealt.push(gto_rep),
                        next_perm,
                        omit_data,
                    )?;
                }

                let subtree_end = self.pos;
                self.chance_patches
                    .push((patch_pos, children_start, subtree_end));
                Ok(())
            }
            _ => Err(format!("unexpected GTOpen node kind {}", node.kind)),
        }
    }
}

/// Fast pre-count of how many Pio `.cfr` nodes will be written, for accurate progress.
fn count_pio_nodes(
    solver: &Solver,
    mode: CfrSaveMode,
    gto_idx: u32,
    pio_board: &[Card],
    gto_dealt: Dealt,
    cur_perm: [u8; 4],
) -> u64 {
    let spot = &solver.spot;
    let node = &spot.tree.nodes[gto_idx as usize];
    match node.kind {
        KIND_TERM_FOLD | KIND_TERM_SHOWDOWN => 1,
        KIND_ACTION => {
            let mut total = 1u64;
            let ch_start = node.children_start as usize;
            for a in 0..node.num_children as usize {
                let child = spot.tree.children[ch_start + a];
                total += count_pio_nodes(solver, mode, child, pio_board, gto_dealt, cur_perm);
            }
            total
        }
        KIND_CHANCE => {
            if solver.action_free_runout(node) {
                return 1;
            }
            let is_turn_to_river = pio_board.len() == 4;
            let ch_start = node.children_start as usize;
            if mode == CfrSaveMode::Small && is_turn_to_river {
                for pio_c in 0..52u8 {
                    let c = pio_to_gto_card(pio_c);
                    if !pio_board.contains(&c)
                        && spot.tree.children[ch_start + c as usize] != SENTINEL
                    {
                        let mut nb = [0u8; 5];
                        nb[..4].copy_from_slice(&pio_board[..4]);
                        nb[4] = c;
                        let c_in_gto = permute_card(c, &cur_perm);
                        let child = spot.tree.children[ch_start + c_in_gto as usize];
                        return 1
                            + count_pio_nodes(
                                solver,
                                mode,
                                child,
                                &nb[..5],
                                gto_dealt.push(c_in_gto),
                                cur_perm,
                            );
                    }
                }
                return 1;
            }

            let (_, is_rep_gto) =
                build_pio_suit_table(spot, solver.use_isomorphism, pio_board);
            let valid_gto_perms = if solver.use_isomorphism && spot.suit_perms.len() > 1 {
                spot.perms_fixing(&gto_dealt)
            } else {
                Vec::new()
            };

            let mut total = 1u64;
            let next_len = pio_board.len() + 1;
            let mut nb = [0u8; 5];
            nb[..pio_board.len()].copy_from_slice(pio_board);

            for pio_c in 0..52u8 {
                let c = pio_to_gto_card(pio_c);
                if pio_board.contains(&c) || !is_rep_gto[suit(c) as usize] {
                    continue;
                }
                let c_in_gto = permute_card(c, &cur_perm);
                if spot.tree.children[ch_start + c_in_gto as usize] == SENTINEL {
                    continue;
                }
                nb[pio_board.len()] = c;
                let (gto_rep, next_perm) = if !valid_gto_perms.is_empty() {
                    let mut rep = c_in_gto;
                    let mut k_rep = 0usize;
                    for &k in &valid_gto_perms {
                        let pc = permute_card(c_in_gto, &spot.suit_perms[k]);
                        if pc < rep {
                            rep = pc;
                            k_rep = k;
                        }
                    }
                    let step = spot.suit_perms[k_rep];
                    let mut composed = [0u8; 4];
                    for s in 0..4 {
                        composed[s] = step[cur_perm[s] as usize];
                    }
                    (rep, composed)
                } else {
                    (c_in_gto, cur_perm)
                };
                let child = spot.tree.children[ch_start + gto_rep as usize];
                total += count_pio_nodes(
                    solver,
                    mode,
                    child,
                    &nb[..next_len],
                    gto_dealt.push(gto_rep),
                    next_perm,
                );
            }
            total
        }
        _ => 0,
    }
}

/// Write a GTOpen heads-up postflop `Solver` to a PioSOLVER 3.0 `.cfr` file.
///
/// Uses atomic write (`{path}.tmp` then rename) and reads canonical branches
/// directly without requiring `ensure_symmetric()`.
pub fn save_pio_cfr<F: FnMut(CfrSaveProgress)>(
    solver: &Solver,
    path: &str,
    mode: CfrSaveMode,
    mut on_progress: F,
) -> Result<u64, String> {
    let spot = &solver.spot;
    if !(3..=5).contains(&spot.board.len()) {
        return Err(format!(
            "unsupported board length {} for .cfr save",
            spot.board.len()
        ));
    }

    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    on_progress(CfrSaveProgress {
        phase: "counting",
        bytes_written: 0,
        nodes_done: 0,
        nodes_total: 0,
    });

    let nodes_total = 1 + count_pio_nodes(
        solver,
        mode,
        0,
        &spot.board,
        Dealt::default(),
        [0, 1, 2, 3],
    );

    let tmp_path = format!("{path}.tmp");
    let res = write_pio_cfr_to_file(solver, &tmp_path, mode, nodes_total, &mut on_progress)
        .and_then(|bytes| {
            on_progress(CfrSaveProgress {
                phase: "finalizing",
                bytes_written: bytes,
                nodes_done: nodes_total,
                nodes_total,
            });
            std::fs::rename(&tmp_path, path).map_err(|e| e.to_string())?;
            on_progress(CfrSaveProgress {
                phase: "done",
                bytes_written: bytes,
                nodes_done: nodes_total,
                nodes_total,
            });
            Ok(bytes)
        });

    if res.is_err() {
        std::fs::remove_file(&tmp_path).ok();
    }
    res
}

fn write_pio_cfr_to_file<F: FnMut(CfrSaveProgress)>(
    solver: &Solver,
    tmp_path: &str,
    mode: CfrSaveMode,
    nodes_total: u64,
    on_progress: &mut F,
) -> Result<u64, String> {
    let spot = &solver.spot;
    let cfg = &spot.tree.config;
    let chip_scale = compute_chip_scale(spot);
    let start_pot_u16 = scale_u16(cfg.starting_pot, chip_scale);
    let eff_stack_u16 = scale_u16(cfg.effective_stack, chip_scale);

    let file = File::create(tmp_path).map_err(|e| e.to_string())?;
    let w = BufWriter::with_capacity(256 * 1024, file);

    let hand_combo_idx: [Vec<u16>; 2] = [0, 1].map(|p| {
        spot.hands[p]
            .iter()
            .map(|h| combo_index(h.c1, h.c2) as u16)
            .collect()
    });
    let mut in_union = [false; NUM_COMBOS];
    for p in 0..2 {
        for &ci in &hand_combo_idx[p] {
            in_union[ci as usize] = true;
        }
    }

    let mut cw = CfrWriter {
        solver,
        mode,
        chip_scale,
        start_pot_u16,
        rake_pct: cfg.rake_pct,
        rake_cap_scaled: cfg.rake_cap * chip_scale,
        w,
        pos: 0,
        chance_patches: Vec::new(),
        nodes_done: 0,
        nodes_total,
        on_progress: |p| on_progress(p),
        hand_combo_idx,
        in_union,
        river_order_cache: None,
        sigma_buf: Vec::new(),
        full_strat_buf: Vec::new(),
        f16_bytes_buf: Vec::new(),
    };

    // 1. Reserve 0x1000-byte file header (patched at the end with info_offset).
    cw.write_zeros(CFR_HEADER_SIZE as usize)?;

    // 2. Write Root node at 0x1000.
    let mut root_flags = FLAG_COMPRESSED | FLAG_ROOT_BASE;
    if mode == CfrSaveMode::Small && spot.board.len() < 5 {
        root_flags |= FLAG_ROOT_NO_RIVERS;
    }
    if cfg.rake_pct > 0.0 {
        root_flags |= FLAG_RAKE;
    }
    cw.write_node_header(
        true,
        true,
        root_flags,
        &spot.board,
        TYPE_ROOT,
        1,
        NUM_COMBOS as u16,
        0,
        0,
    )?;

    // Root data block: 0x2970 bytes = OOP float[1326] + IP float[1326].
    let mut root_ranges = vec![0f32; NUM_COMBOS * 2];
    for p in 0..2 {
        let base = p * NUM_COMBOS;
        for h in &spot.hands[p] {
            root_ranges[base + combo_index(h.c1, h.c2)] = h.weight;
        }
    }
    let mut range_bytes = Vec::with_capacity(NUM_COMBOS * 2 * 4);
    for &v in &root_ranges {
        range_bytes.extend_from_slice(&v.to_le_bytes());
    }
    cw.write_bytes(&range_bytes)?;

    // Root extra struct: 0x28 bytes.
    let mut root_extra = [0u8; EXTRA_SIZE_ROOT];
    root_extra[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    root_extra[4..8].copy_from_slice(&solver.iteration.to_le_bytes());
    root_extra[8..12].copy_from_slice(&(eff_stack_u16 as u32).to_le_bytes());
    cw.write_bytes(&root_extra)?;
    cw.bump_node();

    // 3. Write game tree starting at GTOpen root node 0.
    cw.write_subtree(0, &spot.board, Dealt::default(), [0, 1, 2, 3], false)?;

    // 4. Write footer info text.
    let info_offset = cw.pos;
    (cw.on_progress)(CfrSaveProgress {
        phase: "footer",
        bytes_written: cw.pos,
        nodes_done: cw.nodes_done,
        nodes_total: cw.nodes_total,
    });
    let info_text = build_info_text(solver, chip_scale);
    let info_bytes = info_text.as_bytes();
    cw.write_bytes(&(info_bytes.len() as u64).to_le_bytes())?;
    cw.write_bytes(info_bytes)?;

    let total_bytes = cw.pos;
    cw.w.flush().map_err(|e| e.to_string())?;
    let mut file = cw.w.into_inner().map_err(|e| e.to_string())?;

    // 5. Patch file header at offset 0.
    let mut hdr = [0u8; 0x20];
    hdr[0x00..0x04].copy_from_slice(&CFR_MAGIC.to_le_bytes());
    hdr[0x04] = CFR_MAJOR;
    hdr[0x05] = CFR_MINOR;
    hdr[0x08..0x10].copy_from_slice(&info_offset.to_le_bytes());
    hdr[0x18..0x18 + CFR_BUILD_TAG.len()].copy_from_slice(CFR_BUILD_TAG);
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    file.write_all(&hdr).map_err(|e| e.to_string())?;

    // 6. Patch all chance node lazy-load (children_start, subtree_end) offsets.
    for (patch_pos, ch_start, ch_end) in &cw.chance_patches {
        let mut pair = [0u8; 16];
        pair[0..8].copy_from_slice(&ch_start.to_le_bytes());
        pair[8..16].copy_from_slice(&ch_end.to_le_bytes());
        file.seek(SeekFrom::Start(*patch_pos))
            .map_err(|e| e.to_string())?;
        file.write_all(&pair).map_err(|e| e.to_string())?;
    }

    file.sync_all().map_err(|e| e.to_string())?;
    Ok(total_bytes)
}

// ============================================================================
// Reader: compact river hand ordering (port of pio_river.py for nhands == 1081)
// ============================================================================

fn pio_river_strength(cards7: &[u8; 7]) -> [u8; 6] {
    // cards7 are Pio internal card indices: rank_2_to_14 = 14 - c/4, suit = c%4
    let mut rank_counts = [0u8; 15];
    let mut suit_counts = [0u8; 4];
    let mut suit_ranks = [[0u8; 7]; 4];
    for &c in cards7 {
        let r = 14 - (c / 4);
        let s = (c % 4) as usize;
        rank_counts[r as usize] += 1;
        suit_ranks[s][suit_counts[s] as usize] = r;
        suit_counts[s] += 1;
    }

    let find_straight = |mask: u16| -> u8 {
        let m = if (mask & (1 << 14)) != 0 {
            mask | (1 << 1)
        } else {
            mask
        };
        for top in (5..=14u8).rev() {
            let need = 0x1Fu16 << (top - 4);
            if (m & need) == need {
                return top;
            }
        }
        0
    };

    let mut all_mask = 0u16;
    for r in 2..=14u8 {
        if rank_counts[r as usize] > 0 {
            all_mask |= 1u16 << r;
        }
    }

    // Check flush & straight flush
    let mut flush_suit: Option<usize> = None;
    for s in 0..4 {
        if suit_counts[s] >= 5 {
            flush_suit = Some(s);
            break;
        }
    }
    if let Some(fs) = flush_suit {
        let mut fmask = 0u16;
        for &r in &suit_ranks[fs][..suit_counts[fs] as usize] {
            fmask |= 1u16 << r;
        }
        let sf = find_straight(fmask);
        if sf > 0 {
            return [8, sf, 0, 0, 0, 0];
        }
    }

    // Quads
    for r in (2..=14u8).rev() {
        if rank_counts[r as usize] == 4 {
            let kicker = (2..=14u8)
                .rev()
                .find(|&k| k != r && rank_counts[k as usize] > 0)
                .unwrap_or(0);
            return [7, r, kicker, 0, 0, 0];
        }
    }

    // Trips & Full house
    let mut trips = [0u8; 2];
    let mut ntrips = 0usize;
    for r in (2..=14u8).rev() {
        if rank_counts[r as usize] >= 3 {
            trips[ntrips] = r;
            ntrips += 1;
            if ntrips == 2 {
                break;
            }
        }
    }
    if ntrips > 0 {
        let t = trips[0];
        if let Some(pair) = (2..=14u8)
            .rev()
            .find(|&k| k != t && rank_counts[k as usize] >= 2)
        {
            return [6, t, pair, 0, 0, 0];
        }
    }

    // Flush
    if let Some(fs) = flush_suit {
        let mut fr = suit_ranks[fs][..suit_counts[fs] as usize].to_vec();
        fr.sort_unstable_by(|a, b| b.cmp(a));
        return [5, fr[0], fr[1], fr[2], fr[3], fr[4]];
    }

    // Straight
    let st = find_straight(all_mask);
    if st > 0 {
        return [4, st, 0, 0, 0, 0];
    }

    // Three of a kind
    if ntrips > 0 {
        let t = trips[0];
        let mut kickers = [0u8; 2];
        let mut nk = 0;
        for r in (2..=14u8).rev() {
            if r != t && rank_counts[r as usize] > 0 {
                kickers[nk] = r;
                nk += 1;
                if nk == 2 {
                    break;
                }
            }
        }
        return [3, t, kickers[0], kickers[1], 0, 0];
    }

    // Pairs
    let mut pairs = [0u8; 3];
    let mut npairs = 0usize;
    for r in (2..=14u8).rev() {
        if rank_counts[r as usize] >= 2 {
            pairs[npairs] = r;
            npairs += 1;
            if npairs == 3 {
                break;
            }
        }
    }
    if npairs >= 2 {
        let kicker = (2..=14u8)
            .rev()
            .find(|&k| k != pairs[0] && k != pairs[1] && rank_counts[k as usize] > 0)
            .unwrap_or(0);
        return [2, pairs[0], pairs[1], kicker, 0, 0];
    }
    if npairs == 1 {
        let mut kickers = [0u8; 3];
        let mut nk = 0;
        for r in (2..=14u8).rev() {
            if r != pairs[0] && rank_counts[r as usize] > 0 {
                kickers[nk] = r;
                nk += 1;
                if nk == 3 {
                    break;
                }
            }
        }
        return [1, pairs[0], kickers[0], kickers[1], kickers[2], 0];
    }

    // High card
    let mut hi = [0u8; 5];
    let mut nh = 0;
    for r in (2..=14u8).rev() {
        if rank_counts[r as usize] > 0 {
            hi[nh] = r;
            nh += 1;
            if nh == 5 {
                break;
            }
        }
    }
    [0, hi[0], hi[1], hi[2], hi[3], hi[4]]
}

fn pio_sort(rows: &mut [([u8; 7], usize)]) {
    let mut pending = vec![(0usize, rows.len() - 1)];
    while let Some((mut left, mut right)) = pending.pop() {
        loop {
            let mut i = left;
            let mut j = right;
            let pivot = rows[(left + right) / 2].0;
            while i <= j {
                while rows[i].0 < pivot {
                    i += 1;
                }
                while rows[j].0 > pivot {
                    j -= 1;
                }
                if i < j {
                    rows.swap(i, j);
                }
                if i <= j {
                    i += 1;
                    if j == 0 {
                        break;
                    }
                    j -= 1;
                }
            }
            if j > left && j - left > 15 {
                if right > i && right - i > 15 {
                    if right - i < j - left {
                        pending.push((left, j));
                        left = i;
                    } else {
                        pending.push((i, right));
                        right = j;
                    }
                } else {
                    right = j;
                }
            } else if right > i && right - i > 15 {
                left = i;
            } else {
                break;
            }
        }
    }
    let limit = rows.len().min(16);
    let mut smallest = 0;
    for i in 1..limit {
        if rows[i].0 < rows[smallest].0 {
            smallest = i;
        }
    }
    rows.swap(0, smallest);
    for i in 2..rows.len() {
        let mut j = i - 1;
        while rows[i].0 < rows[j].0 {
            j -= 1;
        }
        for k in (j + 1)..i {
            rows.swap(k, i);
        }
    }
}

fn pio_river_order(pio_board5: &[u8; 5], in_union: &[bool; NUM_COMBOS]) -> Vec<usize> {
    let mut rows: Vec<([u8; 7], usize)> = Vec::with_capacity(NUM_COMBOS);
    for i in 0..NUM_COMBOS {
        if !in_union[i] {
            rows.push(([0u8; 7], i));
            continue;
        }
        let (c1, c2) = combo_from_index(i);
        let p1 = gto_to_pio_card(c1);
        let p2 = gto_to_pio_card(c2);
        if pio_board5.contains(&p1) || pio_board5.contains(&p2) {
            rows.push(([0u8; 7], i));
        } else {
            let cards7 = [
                pio_board5[0],
                pio_board5[1],
                pio_board5[2],
                pio_board5[3],
                pio_board5[4],
                p1,
                p2,
            ];
            let s = pio_river_strength(&cards7);
            rows.push(([1, s[0], s[1], s[2], s[3], s[4], s[5]], i));
        }
    }
    pio_sort(&mut rows);
    rows.into_iter()
        .filter(|(k, _)| k[0] != 0)
        .map(|(_, i)| i)
        .collect()
}

// ============================================================================
// Reader: `.cfr` parsing and GTOpen `Solver` reconstruction
// ============================================================================

struct CfrNode {
    offset: u64,
    ntype: u8,
    street: u8,
    flags: u64,
    board: [u8; 5], // Pio internal card indices
    nchildren: usize,
    nhands: usize,
    oop_chips: u16,
    ip_chips: u16,
    start_pot: u16,
    data_offset: u64,
    data_size: usize,
    extra_offset: u64,
    extra_size: usize,
    /// Suit table for chance nodes (4 entries of `[marker_or_omitted, rep_or_omitted]`), if present.
    suit_table: Option<[(i32, i32); 4]>,
    children: Vec<CfrNode>,
}

fn read_exact_at(f: &mut BufReader<File>, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek to {offset:#x} failed: {e}"))?;
    f.read_exact(buf)
        .map_err(|e| format!("read {} bytes at {offset:#x} failed: {e}", buf.len()))
}

fn read_cfr_node(f: &mut BufReader<File>, file_size: u64) -> Result<CfrNode, String> {
    let offset = f.stream_position().map_err(|e| e.to_string())?;
    let mut h = [0u8; CFR_NODE_HEADER_SIZE];
    f.read_exact(&mut h)
        .map_err(|e| format!("truncated node header at {offset:#x}: {e}"))?;

    let p_data = u64::from_le_bytes(h[0x00..0x08].try_into().unwrap());
    let p_extra = u64::from_le_bytes(h[0x08..0x10].try_into().unwrap());
    let flags = u64::from_le_bytes(h[0x18..0x20].try_into().unwrap());
    let mut board = [0u8; 5];
    board.copy_from_slice(&h[0x20..0x25]);
    let street = h[0x25];
    let ntype = h[0x26];
    let b27 = h[0x27];
    let nchildren = u16::from_le_bytes(h[0x28..0x2A].try_into().unwrap()) as usize;
    let nhands = u16::from_le_bytes(h[0x2A..0x2C].try_into().unwrap()) as usize;
    let oop_chips = u16::from_le_bytes(h[0x2E..0x30].try_into().unwrap());
    let ip_chips = u16::from_le_bytes(h[0x30..0x32].try_into().unwrap());
    let start_pot = u16::from_le_bytes(h[0x32..0x34].try_into().unwrap());

    let mut data_offset = 0u64;
    let mut data_size = 0usize;
    if p_data != 0 {
        data_offset = f.stream_position().map_err(|e| e.to_string())?;
        data_size = pio_data_size(ntype, flags, nchildren, nhands, b27);
        if data_offset + data_size as u64 > file_size {
            return Err(format!(
                "data block at {offset:#x} ({data_size} bytes) exceeds EOF"
            ));
        }
        f.seek(SeekFrom::Current(data_size as i64))
            .map_err(|e| e.to_string())?;
    }

    let mut extra_offset = 0u64;
    let mut extra_size = 0usize;
    let mut suit_table = None;
    if p_extra != 0 {
        let es = pio_extra_size(ntype);
        if es > 0 {
            extra_offset = f.stream_position().map_err(|e| e.to_string())?;
            extra_size = es;
            if extra_offset + extra_size as u64 > file_size {
                return Err(format!(
                    "extra struct at {offset:#x} ({extra_size} bytes) exceeds EOF"
                ));
            }
            if ntype == TYPE_CHANCE && extra_size == EXTRA_SIZE_CHANCE {
                f.seek(SeekFrom::Start(extra_offset + 0x52E4))
                    .map_err(|e| e.to_string())?;
                let mut st = [0u8; 64];
                f.read_exact(&mut st).map_err(|e| e.to_string())?;
                let mut entries = [(0i32, 0i32); 4];
                for s in 0..4 {
                    let m = i32::from_le_bytes(st[s * 16..s * 16 + 4].try_into().unwrap());
                    let r = i32::from_le_bytes(st[s * 16 + 4..s * 16 + 8].try_into().unwrap());
                    entries[s] = (m, r);
                }
                suit_table = Some(entries);
                f.seek(SeekFrom::Start(extra_offset + extra_size as u64))
                    .map_err(|e| e.to_string())?;
            } else {
                f.seek(SeekFrom::Current(extra_size as i64))
                    .map_err(|e| e.to_string())?;
            }
        }
    }

    let mut children = Vec::with_capacity(nchildren);
    for _ in 0..nchildren {
        children.push(read_cfr_node(f, file_size)?);
    }

    Ok(CfrNode {
        offset,
        ntype,
        street,
        flags,
        board,
        nchildren,
        nhands,
        oop_chips,
        ip_chips,
        start_pot,
        data_offset,
        data_size,
        extra_offset,
        extra_size,
        suit_table,
        children,
    })
}

/// Decode a decision node's strategy into `nchildren` vectors of length 1326 (GTOpen combo_index order).
/// Returns `None` if the node has no stored strategy (e.g. river node in a `no_rivers` save).
fn decode_node_strategy(
    f: &mut BufReader<File>,
    node: &CfrNode,
    in_union: &[bool; NUM_COMBOS],
    river_cache: &mut Option<([u8; 5], Vec<usize>)>,
) -> Result<Option<Vec<Vec<f32>>>, String> {
    if node.ntype != TYPE_OOP && node.ntype != TYPE_IP {
        return Ok(None);
    }
    let n = node.nchildren;
    let h = node.nhands;
    if n == 0 {
        return Ok(None);
    }
    if n == 1 {
        return Ok(Some(vec![vec![1.0f32; NUM_COMBOS]]));
    }
    if node.data_size == 0 || node.data_offset == 0 {
        return Ok(None);
    }

    let raw_acts: Vec<Vec<f32>> = if (node.flags & FLAG_FULL) != 0 {
        let count = n * h;
        let mut bytes = vec![0u8; count * 4];
        read_exact_at(f, node.data_offset, &mut bytes)?;
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut acts = vec![vec![0.0f32; h]; n];
        for i in 0..h {
            let mut sum = 0.0f64;
            for a in 0..n {
                sum += vals[a * h + i].max(0.0) as f64;
            }
            if sum > 0.0 {
                for a in 0..n {
                    acts[a][i] = (vals[a * h + i].max(0.0) as f64 / sum) as f32;
                }
            } else {
                let u = 1.0 / n as f32;
                for a in 0..n {
                    acts[a][i] = u;
                }
            }
        }
        acts
    } else if (node.flags & FLAG_COMPRESSED) != 0 {
        let count = (n - 1) * h;
        let mut bytes = vec![0u8; count * 2];
        read_exact_at(f, node.data_offset, &mut bytes)?;
        let mut acts = vec![vec![0.0f32; h]; n];
        for a in 0..(n - 1) {
            for i in 0..h {
                let idx = (a * h + i) * 2;
                let bits = u16::from_le_bytes([bytes[idx], bytes[idx + 1]]);
                acts[a][i] = decode_pio_prob_f16(bits);
            }
        }
        for i in 0..h {
            let mut sum = 0.0f64;
            for a in 0..(n - 1) {
                sum += acts[a][i] as f64;
            }
            acts[n - 1][i] = (1.0 - sum).max(0.0) as f32;
        }
        acts
    } else {
        let count = (n - 1) * h;
        let mut bytes = vec![0u8; count * 4];
        read_exact_at(f, node.data_offset, &mut bytes)?;
        let mut acts = vec![vec![0.0f32; h]; n];
        for a in 0..(n - 1) {
            for i in 0..h {
                let idx = (a * h + i) * 4;
                acts[a][i] = f32::from_le_bytes(bytes[idx..idx + 4].try_into().unwrap());
            }
        }
        for i in 0..h {
            let mut sum = 0.0f64;
            for a in 0..(n - 1) {
                sum += acts[a][i] as f64;
            }
            acts[n - 1][i] = (1.0 - sum).max(0.0) as f32;
        }
        acts
    };

    if h == NUM_COMBOS {
        return Ok(Some(raw_acts));
    }
    if node.street == 5 {
        let hit = river_cache
            .as_ref()
            .map_or(false, |(b5, kept)| *b5 == node.board && kept.len() == h);
        if !hit {
            let mut kept = pio_river_order(&node.board, in_union);
            if kept.len() != h && h == 1081 {
                kept = pio_river_order(&node.board, &[true; NUM_COMBOS]);
            }
            if kept.len() != h {
                return Err(format!(
                    "unsupported river hand count {h} at node {:#x} (union order has {})",
                    node.offset,
                    kept.len()
                ));
            }
            *river_cache = Some((node.board, kept));
        }
        let kept = &river_cache.as_ref().unwrap().1;
        let mut expanded = vec![vec![0.0f32; NUM_COMBOS]; n];
        for (out, raw) in expanded.iter_mut().zip(raw_acts.iter()) {
            for (&ci, &val) in kept.iter().zip(raw.iter()) {
                out[ci] = val;
            }
        }
        return Ok(Some(expanded));
    }

    Err(format!(
        "unsupported hand count {h} at node {:#x} (street {})",
        node.offset, node.street
    ))
}

fn parse_info_map(info: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix('#') {
            if let Some((k, v)) = rest.split_once('#') {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}

/// Infer `TreeConfig` from Pio info text when `#GTOpen.Config#` is absent.
fn infer_tree_config_from_pio(
    info: &HashMap<String, String>,
    root: &CfrNode,
    eff_stack_from_extra: u32,
) -> Result<(TreeConfig, f64), String> {
    let starting_pot = info
        .get("Pot")
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(root.start_pot as f64);
    let effective_stack = info
        .get("EffectiveStacks")
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|&v| v > 0.0)
        .unwrap_or(eff_stack_from_extra.max(1) as f64);

    let rake_enabled = info
        .get("Rake.Enabled")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let rake_pct = if rake_enabled {
        info.get("Rake.Fraction")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let rake_cap = if rake_enabled {
        info.get("Rake.Cap")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };

    let allin_threshold = info
        .get("AllinThreshold")
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|v| if v > 1.0 { v / 100.0 } else { v })
        .unwrap_or(0.85);

    let max_raises = info
        .get("CapPerStreet")
        .and_then(|s| {
            s.replace("\\n", " ")
                .split_whitespace()
                .filter_map(|t| t.parse::<u8>().ok())
                .max()
        })
        .unwrap_or(10);

    let parse_opt = |key: &str| -> Vec<BetSize> {
        info.get(key)
            .and_then(|s| parse_sizes(s).ok())
            .unwrap_or_default()
    };

    let street_names = ["FlopConfig", "TurnConfig", "RiverConfig"];
    let mut oop = [
        StreetSizing::default(),
        StreetSizing::default(),
        StreetSizing::default(),
    ];
    let mut ip = [
        StreetSizing::default(),
        StreetSizing::default(),
        StreetSizing::default(),
    ];
    let mut add_allin = false;
    for (st, name) in street_names.iter().enumerate() {
        oop[st].bet = parse_opt(&format!("{name}.BetSize"));
        oop[st].raise = parse_opt(&format!("{name}.RaiseSize"));
        oop[st].donk = parse_opt(&format!("{name}.DonkBetSize"));
        ip[st].bet = parse_opt(&format!("{name}IP.BetSize"));
        ip[st].raise = parse_opt(&format!("{name}IP.RaiseSize"));
        if info
            .get(&format!("{name}.AddAllin"))
            .map(|s| s.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
            || info
                .get(&format!("{name}IP.AddAllin"))
                .map(|s| s.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        {
            add_allin = true;
        }
    }

    let cfg = TreeConfig {
            seven_deuce: Default::default(),
            side_gains: Default::default(),
        starting_pot,
        effective_stack,
        rake_pct,
        rake_cap,
        oop,
        ip,
        allin_threshold,
        add_allin,
        max_raises,
        carry_aggressor_through_checks: Some(false),
        icm: None,
    };
    Ok((cfg, 1.0))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PioActKind {
    Fold,
    Check,
    Call,
    BetOrRaise,
}

fn classify_pio_child(parent: &CfrNode, child: &CfrNode, street_base: u16) -> (PioActKind, u16) {
    let oop = parent.ntype == TYPE_OOP;
    let (me, opp) = if oop {
        (parent.oop_chips, parent.ip_chips)
    } else {
        (parent.ip_chips, parent.oop_chips)
    };
    let new_chips = if oop {
        child.oop_chips
    } else {
        child.ip_chips
    };
    let amt = new_chips.saturating_sub(street_base);
    if new_chips == me {
        if opp > me {
            (PioActKind::Fold, 0)
        } else {
            (PioActKind::Check, 0)
        }
    } else if new_chips == opp {
        (PioActKind::Call, amt)
    } else {
        (PioActKind::BetOrRaise, amt)
    }
}

/// Apply Pio's 3.0 suit table at a chance node to compute the updated
/// `pio_perm` (GTOpen suit -> Pio-stored GTOpen suit) when dealing `gto_card`.
fn pio_deal_perm(
    suit_table: Option<[(i32, i32); 4]>,
    cur_perm: [u8; 4],
    gto_card: Card,
) -> Result<[u8; 4], String> {
    let Some(table) = suit_table else {
        return Ok(cur_perm);
    };
    let cur_gto_suit = cur_perm[suit(gto_card) as usize];
    let cur_pio_suit = gto_to_pio_suit(cur_gto_suit) as usize;
    let (marker, rep_pio) = table[cur_pio_suit];
    if marker != -1 {
        return Ok(cur_perm);
    }
    if !(0..4).contains(&rep_pio) || rep_pio as usize == cur_pio_suit {
        return Err(format!("invalid CFR deal suit entry ({marker}, {rep_pio})"));
    }
    let rep_gto_suit = pio_to_gto_suit(rep_pio as u8);
    let mut next = cur_perm;
    for v in &mut next {
        if *v == cur_gto_suit {
            *v = rep_gto_suit;
        } else if *v == rep_gto_suit {
            *v = cur_gto_suit;
        }
    }
    Ok(next)
}

/// Populate GTOpen's `solver.strat` arenas by walking the parsed `.cfr` tree
/// in lockstep with `solver.spot.tree`.
///
struct CfrLoadTracker<'a, F: FnMut(CfrLoadProgress)> {
    bytes_total: u64,
    nodes_done: u64,
    nodes_total: u64,
    on_progress: &'a mut F,
}

impl<'a, F: FnMut(CfrLoadProgress)> CfrLoadTracker<'a, F> {
    fn bump(&mut self, data_offset: u64) {
        self.nodes_done += 1;
        if self.nodes_done & 0xFF == 0 || self.nodes_done == self.nodes_total {
            (self.on_progress)(CfrLoadProgress {
                phase: "reading",
                bytes_read: data_offset.min(self.bytes_total),
                bytes_total: self.bytes_total,
                nodes_done: self.nodes_done,
                nodes_total: self.nodes_total,
            });
        }
    }
}

fn count_cfr_action_nodes(node: &CfrNode) -> u64 {
    let mut n = if node.ntype == TYPE_OOP || node.ntype == TYPE_IP {
        1
    } else {
        0
    };
    for ch in &node.children {
        n += count_cfr_action_nodes(ch);
    }
    n
}

/// Groups GTOpen chance branches by their target `pio_child` so each `.cfr`
/// subtree is decoded from disk at most once.
#[allow(clippy::too_many_arguments)]
fn populate_from_cfr<F: FnMut(CfrLoadProgress)>(
    f: &mut BufReader<File>,
    solver: &Solver,
    pio_node: &CfrNode,
    targets: &[(u32, [u8; 4], u16, Dealt)], // (gto_node_idx, pio_perm_gto, street_base_u16, gto_dealt)
    chip_scale: f64,
    in_union: &[bool; NUM_COMBOS],
    river_cache: &mut Option<([u8; 5], Vec<usize>)>,
    is_small_save: &mut bool,
    tracker: &mut CfrLoadTracker<'_, F>,
) -> Result<(), String> {
    if targets.is_empty() {
        return Ok(());
    }
    let spot = &solver.spot;

    match pio_node.ntype {
        TYPE_OOP | TYPE_IP => {
            let decoded = decode_node_strategy(f, pio_node, in_union, river_cache)?;
            tracker.bump(pio_node.data_offset);
            let p = if pio_node.ntype == TYPE_OOP { 0 } else { 1 };
            let nh = spot.hands[p].len();

            // Pre-classify Pio children once using the first target's street_base
            // (all targets share the same betting history & street_base).
            let street_base = targets[0].2;
            let pio_acts: Vec<(PioActKind, u16)> = pio_node
                .children
                .iter()
                .map(|ch| classify_pio_child(pio_node, ch, street_base))
                .collect();

            // Collect per-pio-child targets for recursion
            let mut child_targets: Vec<Vec<(u32, [u8; 4], u16, Dealt)>> =
                vec![Vec::new(); pio_node.children.len()];

            let mut sigma = Vec::new();
            for &(gto_idx, pio_perm, sb, gto_dealt) in targets {
                let gto_node = &spot.tree.nodes[gto_idx as usize];
                if gto_node.kind != KIND_ACTION || gto_node.player as usize != p {
                    continue;
                }
                let na = gto_node.num_children as usize;
                let act_start = gto_node.actions_start as usize;
                let gto_actions = &spot.tree.actions[act_start..act_start + na];

                // Match each GTOpen action to a Pio child index
                let mut matched_pio: Vec<Option<usize>> = vec![None; na];
                for (a_gto, &act) in gto_actions.iter().enumerate() {
                    let (want_kind, want_amt) = match act {
                        Action::Fold => (PioActKind::Fold, 0),
                        Action::Check => (PioActKind::Check, 0),
                        Action::Call(x) => (PioActKind::Call, scale_u16(x, chip_scale)),
                        Action::Bet(x) | Action::Raise(x) => {
                            (PioActKind::BetOrRaise, scale_u16(x, chip_scale))
                        }
                    };
                    let mut best: Option<(usize, i32)> = None;
                    for (a_pio, &(pk, pamt)) in pio_acts.iter().enumerate() {
                        if pk != want_kind {
                            continue;
                        }
                        let diff = (pamt as i32 - want_amt as i32).abs();
                        if best.map_or(true, |(_, bd)| diff < bd) {
                            best = Some((a_pio, diff));
                        }
                    }
                    if let Some((a_pio, _)) = best {
                        matched_pio[a_gto] = Some(a_pio);
                        let gto_child = spot.tree.children[gto_node.children_start as usize + a_gto];
                        child_targets[a_pio].push((gto_child, pio_perm, sb, gto_dealt));
                    }
                }

                if let Some(ref raw_strat) = decoded {
                    sigma.resize(na * nh, 0.0);
                    sigma[..na * nh].fill(0.0);
                    for (i, h) in spot.hands[p].iter().enumerate() {
                        let pc1 = permute_card(h.c1, &pio_perm);
                        let pc2 = permute_card(h.c2, &pio_perm);
                        let ci = combo_index(pc1, pc2);
                        let mut sum = 0.0f32;
                        for (a_gto, opt_pio) in matched_pio.iter().enumerate() {
                            if let Some(a_pio) = opt_pio {
                                let v = raw_strat[*a_pio][ci].max(0.0);
                                sigma[a_gto * nh + i] = v;
                                sum += v;
                            }
                        }
                        if sum > 1e-12 {
                            let inv = 1.0 / sum;
                            for a_gto in 0..na {
                                sigma[a_gto * nh + i] *= inv;
                            }
                        } else {
                            let u = 1.0 / na as f32;
                            for a_gto in 0..na {
                                sigma[a_gto * nh + i] = u;
                            }
                        }
                    }
                    unsafe {
                        solver.strat[p].write_f32(
                            gto_idx,
                            gto_node.data_offset,
                            na * nh,
                            &sigma[..na * nh],
                        );
                    }
                }
            }

            for (a_pio, ch_node) in pio_node.children.iter().enumerate() {
                if !child_targets[a_pio].is_empty() {
                    populate_from_cfr(
                        f,
                        solver,
                        ch_node,
                        &child_targets[a_pio],
                        chip_scale,
                        in_union,
                        river_cache,
                        is_small_save,
                        tracker,
                    )?;
                }
            }
            Ok(())
        }
        TYPE_CHANCE => {
            // Small save placeholder check: turn chance node with flag 0x4 and 1 child
            if (pio_node.flags & FLAG_NO_RIVERS_CHANCE) != 0 && pio_node.nchildren == 1 {
                *is_small_save = true;
                return Ok(());
            }

            let next_sb = pio_node.oop_chips;
            let st_idx = pio_node.street as usize;
            if st_idx >= 5 {
                return Ok(());
            }

            // Map stored Pio dealt card (converted to GTOpen card) -> child index in `pio_node.children`
            let mut stored_map: [Option<usize>; 52] = [None; 52];
            for (ci, ch) in pio_node.children.iter().enumerate() {
                let gto_c = pio_to_gto_card(ch.board[st_idx]);
                stored_map[gto_c as usize] = Some(ci);
            }

            let mut by_pio_child: Vec<Vec<(u32, [u8; 4], u16, Dealt)>> =
                vec![Vec::new(); pio_node.children.len()];

            for &(gto_idx, pio_perm, _, gto_dealt) in targets {
                let gto_node = &spot.tree.nodes[gto_idx as usize];
                if gto_node.kind != KIND_CHANCE {
                    continue;
                }
                let ch_start = gto_node.children_start as usize;
                for c in 0..52u8 {
                    let gto_child = spot.tree.children[ch_start + c as usize];
                    if gto_child == SENTINEL || gto_dealt.contains(c) {
                        continue;
                    }
                    let next_perm = pio_deal_perm(pio_node.suit_table, pio_perm, c)?;
                    let target_card = permute_card(c, &next_perm);
                    if let Some(pio_ci) = stored_map[target_card as usize] {
                        by_pio_child[pio_ci].push((
                            gto_child,
                            next_perm,
                            next_sb,
                            gto_dealt.push(c),
                        ));
                    }
                }
            }

            for (pio_ci, ch_node) in pio_node.children.iter().enumerate() {
                if !by_pio_child[pio_ci].is_empty() {
                    populate_from_cfr(
                        f,
                        solver,
                        ch_node,
                        &by_pio_child[pio_ci],
                        chip_scale,
                        in_union,
                        river_cache,
                        is_small_save,
                        tracker,
                    )?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Load a PioSOLVER 3.0 `.cfr` file into a GTOpen heads-up postflop `Solver`.
///
/// Supports both Small (`no_rivers`) and Full `.cfr` files, strategy blocks
/// `0x0`, `0x2000`, and `0x8000` (plus `0xA000`), compact river storage (`1081`),
/// and suit isomorphism. Returns `(solver, is_small_save)`.
pub fn load_pio_cfr(path: &str, storage: Storage) -> Result<(Solver, bool), String> {
    load_pio_cfr_with_progress(path, storage, |_| {})
}

/// Like [`load_pio_cfr`], reporting streaming progress callbacks during tree
/// parsing and strategy decoding.
pub fn load_pio_cfr_with_progress<F: FnMut(CfrLoadProgress)>(
    path: &str,
    storage: Storage,
    mut on_progress: F,
) -> Result<(Solver, bool), String> {
    let file = File::open(path).map_err(|e| format!("failed to open {path}: {e}"))?;
    let file_size = file.metadata().map_err(|e| e.to_string())?.len();
    if file_size < CFR_HEADER_SIZE {
        return Err(format!("file too small ({file_size} bytes) to be a .cfr file"));
    }

    on_progress(CfrLoadProgress {
        phase: "header",
        bytes_read: 0,
        bytes_total: file_size,
        nodes_done: 0,
        nodes_total: 0,
    });

    let mut f = BufReader::with_capacity(256 * 1024, file);
    let mut hdr = [0u8; 0x20];
    f.read_exact(&mut hdr).map_err(|e| e.to_string())?;

    let magic = u32::from_le_bytes(hdr[0x00..0x04].try_into().unwrap());
    if magic != CFR_MAGIC {
        return Err(format!(
            "bad .cfr magic {magic:#010x} (expected {CFR_MAGIC:#010x})"
        ));
    }
    let major = hdr[0x04];
    let minor = hdr[0x05];
    if (major, minor) < (2, 1) {
        return Err(format!("unsupported .cfr version {major}.{minor}"));
    }
    let info_offset = u64::from_le_bytes(hdr[0x08..0x10].try_into().unwrap());

    // Read footer info text
    let info_text = if info_offset == file_size {
        String::new()
    } else if info_offset >= CFR_HEADER_SIZE && info_offset + 8 <= file_size {
        f.seek(SeekFrom::Start(info_offset))
            .map_err(|e| e.to_string())?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let info_len = u64::from_le_bytes(len_buf);
        if info_len > file_size - info_offset - 8 {
            return Err("truncated .cfr footer info text".to_string());
        }
        let mut text_bytes = vec![0u8; info_len as usize];
        f.read_exact(&mut text_bytes).map_err(|e| e.to_string())?;
        String::from_utf8_lossy(&text_bytes).into_owned()
    } else {
        return Err(format!("invalid .cfr info offset {info_offset:#x}"));
    };

    // Parse full tree headers starting at 0x1000
    f.seek(SeekFrom::Start(CFR_HEADER_SIZE))
        .map_err(|e| e.to_string())?;
    let root = read_cfr_node(&mut f, file_size)?;
    if root.ntype != TYPE_ROOT || root.children.is_empty() {
        return Err("invalid .cfr root node".to_string());
    }

    // Read starting ranges from root data block (0x2970 bytes = 2652 f32)
    let mut range_bytes = vec![0u8; NUM_COMBOS * 2 * 4];
    read_exact_at(&mut f, root.data_offset, &mut range_bytes)?;
    let mut r_oop = Range::default();
    let mut r_ip = Range::default();
    for i in 0..NUM_COMBOS {
        r_oop.weights[i] = f32::from_le_bytes(range_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let j = NUM_COMBOS + i;
        r_ip.weights[i] = f32::from_le_bytes(range_bytes[j * 4..j * 4 + 4].try_into().unwrap());
    }

    // Read eff_stack from root extra (+0x08) if available
    let mut eff_stack_extra = 0u32;
    let mut iter_extra = 0u32;
    if root.extra_size >= 12 {
        let mut re = [0u8; 12];
        read_exact_at(&mut f, root.extra_offset, &mut re)?;
        iter_extra = u32::from_le_bytes(re[4..8].try_into().unwrap());
        eff_stack_extra = u32::from_le_bytes(re[8..12].try_into().unwrap());
    }

    let info_map = parse_info_map(&info_text);

    // Reconstruct board string from binary root node (authoritative)
    let board_len = (root.street as usize).clamp(3, 5);
    let board_cards: Vec<Card> = root.board[..board_len]
        .iter()
        .map(|&pc| pio_to_gto_card(pc))
        .collect();
    let board_str = cards_to_string(&board_cards);

    // Reconstruct TreeConfig & metadata
    let (tree_cfg, chip_scale, iteration, positions, lenient) =
        if let Some(meta_json) = info_map.get("GTOpen.Config") {
            let meta: GtopenMeta = serde_json::from_str(meta_json)
                .map_err(|e| format!("invalid #GTOpen.Config# JSON: {e}"))?;
            (
                meta.tree,
                meta.chip_scale,
                meta.iteration,
                meta.positions,
                true,
            )
        } else {
            let (cfg, scale) = infer_tree_config_from_pio(&info_map, &root, eff_stack_extra)?;
            (cfg, scale, iter_extra, None, false)
        };

    let spot_cfg = SpotConfig {
        board: board_str,
        range_oop: r_oop.to_string_compact(),
        range_ip: r_ip.to_string_compact(),
        tree: tree_cfg,
    };

    on_progress(CfrLoadProgress {
        phase: "tree",
        bytes_read: 0,
        bytes_total: file_size,
        nodes_done: 0,
        nodes_total: 0,
    });

    let spot = if lenient {
        Spot::new_lenient(spot_cfg)?
    } else {
        Spot::new(spot_cfg)?
    };

    let mut solver = Solver::with_storage_uncompacted(Arc::new(spot), storage);
    solver.iteration = iteration.max(1);
    solver.positions = positions;

    let mut in_union = [false; NUM_COMBOS];
    for i in 0..NUM_COMBOS {
        if r_oop.weights[i] > 0.0 || r_ip.weights[i] > 0.0 {
            in_union[i] = true;
        }
    }
    let mut river_cache = None;
    let mut is_small_save = (root.flags & FLAG_ROOT_NO_RIVERS) != 0;
    let nodes_total = count_cfr_action_nodes(&root.children[0]);
    on_progress(CfrLoadProgress {
        phase: "reading",
        bytes_read: 0,
        bytes_total: file_size,
        nodes_done: 0,
        nodes_total,
    });
    let initial_targets = [(0u32, [0u8, 1, 2, 3], 0u16, Dealt::default())];
    let mut tracker = CfrLoadTracker {
        bytes_total: file_size,
        nodes_done: 0,
        nodes_total,
        on_progress: &mut on_progress,
    };
    populate_from_cfr(
        &mut f,
        &solver,
        &root.children[0],
        &initial_targets,
        chip_scale,
        &in_union,
        &mut river_cache,
        &mut is_small_save,
        &mut tracker,
    )?;

    solver.is_small_save = is_small_save;
    on_progress(CfrLoadProgress {
        phase: "finish",
        bytes_read: file_size,
        bytes_total: file_size,
        nodes_done: nodes_total,
        nodes_total,
    });

    Ok((solver, is_small_save))
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::cards::card_from_str;

    #[test]
    fn f16_prob_roundtrip_accuracy() {
        let samples = [
            0.0f32, 0.0001, 0.01, 0.1, 0.25, 0.3333, 0.5, 0.5001, 0.6667, 0.75, 0.9, 0.99, 0.9999,
            1.0,
        ];
        for &p in &samples {
            let enc = encode_pio_prob_f16(p);
            let dec = decode_pio_prob_f16(enc);
            assert!(
                (dec - p).abs() < 5e-4,
                "p={p} -> bits={enc:#06x} -> dec={dec}"
            );
        }
        assert_eq!(decode_pio_prob_f16(encode_pio_prob_f16(0.0)), 0.0);
        assert_eq!(decode_pio_prob_f16(encode_pio_prob_f16(0.5)), 0.5);
        assert_eq!(decode_pio_prob_f16(encode_pio_prob_f16(1.0)), 1.0);
    }

    #[test]
    fn card_conversion_matches_pio() {
        // As = 51 in GTOpen, 0 in Pio
        assert_eq!(gto_to_pio_card(card_from_str("As").unwrap()), 0);
        // 2c = 0 in GTOpen, 51 in Pio
        assert_eq!(gto_to_pio_card(card_from_str("2c").unwrap()), 51);
        // Kh = 46 in GTOpen, 5 in Pio
        assert_eq!(gto_to_pio_card(card_from_str("Kh").unwrap()), 5);
        // 7d = 21 in GTOpen, 30 in Pio
        assert_eq!(gto_to_pio_card(card_from_str("7d").unwrap()), 30);
    }
}
