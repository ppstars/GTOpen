# GTOpen vs. PioSOLVER 3 — Heads-Up Postflop Benchmark & Save Format Report

**Date**: 2026-12-14  
**GTOpen versions**: `v1.42.0` (BEFORE baseline, legacy `GTOSOLVE2`) vs `v1.43.0` (AFTER, `GTOSOLVE4` + PioSOLVER 3.0 `.cfr` + on-demand river re-solve)  
**Reference solver**: PioSOLVER Pro `3.9.1` (`f8b6f95`, `pio_cfr` algorithm, 16 threads, `set_isomorphism 1 1`)  
**Hardware**: AMD Ryzen 7 5800X (8C / 16T), 32 GiB RAM, NVIDIA GeForce RTX 4060 Ti 8 GB (Windows 11)

---

## Executive Summary

1. **Zero redundant branches — 100% identical canonical tree**: When given the exact same abstract betting lines and suit isomorphism (`1 1`), GTOpen's canonical solved tree has the **exact same node count** as PioSOLVER 3.9.1 (`1,810,198` total / `709,779` decision nodes on Spot A; `1,356,685` total / `565,468` decision nodes on Spot B) with **0 duplicate-amount branches**.
2. **Solve speed & accuracy**: GTOpen GPU (RTX 4060 Ti 8 GB) reaches the same `0.35%` pot exploitability **6.56× faster** than PioSOLVER 3.9.1 (16T CPU) on a VRAM-resident 3-bet pot (`10.14s` vs `66.49s`) and **1.80× faster** on a medium-large 2.4 GB SRP using compressed/streaming GPU execution (`40.96s` vs `73.57s`). Root EVs agree within **0.006%–0.023% of pot**.
3. **Massive save-file size reduction (BEFORE v1.42.0 → AFTER v1.43.0)**:
   - **Small `.gto` (v4, no rivers + Turn-leaf EVs)**: **3.96 MiB** on Spot A (**282.8× smaller** than legacy `.gto` v2, **33× smaller** than Pio Small Save) and **18.59 MiB** on Spot B (**244.4× smaller** than legacy `.gto` v2, **6.4× smaller** than Pio Small Save).
   - **Full `.gto` (v4, 16-bit quantized + iso-folded + zstd)**: **295.24 MiB** on Spot A (**3.8× smaller** than legacy `.gto` v2, **4.7× smaller** than Pio Full Save) and **1,312.72 MiB** on Spot B (**3.5× smaller** than legacy `.gto` v2, **2.9× smaller** than Pio Full Save).
   - **Small `.cfr` (Pio 3.0 `no_rivers`)**: **63.69 MiB** on Spot A and **63.64 MiB** on Spot B (**~2× smaller** than PioSOLVER's own `no_rivers` dump, written in `~0.20s`).
   - **Full `.cfr` (Pio 3.0 binary16 + compacted rivers)**: **390.69 MiB** on Spot A (**3.5× smaller** than Pio Full Save) and **806.14 MiB** on Spot B (**4.75× smaller** than Pio Full Save).
4. **Live PioSOLVER 3.9.1 interoperability**: `PioSOLVER3-pro.exe` loaded GTOpen's Spot A and Spot B Small & Full `.cfr` files in **20–39 ms** with **zero errors** (`load_tree ok!`) and matching root/key-node strategies.
5. **On-demand River re-solve latency**: Loading a Small `.gto` (v4) preserves **exact** Flop/Turn EVs (`0.0000` chip diff) via stored Turn-leaf EVs, and browsing into an uncached River triggers an on-demand CPU subgame re-solve in **7.6 ms** (Spot A) / **18.1 ms** (Spot B) cold, and **1.1–2.9 ms** warm (LRU cached) — well under the `500 ms` target.

---

## Test Spots (100% Identical Trees & Ranges)

Both solvers ran with `rake = 0`, identical 1326-combo range vectors (exported directly from GTOpen root), and identical abstract betting lines (`add_line` extracted from GTOpen postflop `put[actor] - starting_pot/2`), stopping at `<= 0.35%` pot exploitability.

| Property | Spot A (`spot_a_3bet_Qs9d4c`) | Spot B (`spot_b_srp_As7h4d`) |
| --- | --- | --- |
| Scenario | 3-Bet Pot | BTN vs BB Single-Raised Pot (SRP) |
| Board | `Qs 9d 4c` (rainbow) | `As 7h 4d` (rainbow) |
| Pot / Effective Stack | `180` / `900` (SPR 5.0) | `55` / `975` (SPR 17.7) |
| Active Combos (OOP / IP) | `80` / `89` | `399` / `544` |
| Sizing (`max_raises=2`, `allin=67%`, `add_allin=false`) | OOP & IP: Bet `33%, 75%`, Raise `50%` (F/T/R) | OOP: Check-only F, Bet `50%, 100%` T, `75%` R; IP: Bet `33%, 75%` F, `50%, 100%` T, `75%` R; Raise `50%` |
| Unique Abstract Showdown Lines | `286` (0 duplicate-amount nodes) | `204` (0 duplicate-amount nodes) |

---

## 1. Tree Node Counts, RAM & Solve Performance

### Spot A — 3-Bet Pot `Qs9d4c`

| Metric | GTOpen v1.42.0 / v1.43.0 (RTX 4060 Ti GPU) | PioSOLVER 3.9.1 (`pio_cfr`, 16T CPU, `iso 1 1`) | Comparison |
| --- | ---: | ---: | --- |
| Canonical Total Nodes | `1,810,198` (`1,922,211` unpruned struct) | `1,810,198` | **Exact match** (0 redundant branches) |
| Canonical Decision Nodes | `709,779` (`724,479` unpruned struct) | `709,779` (`373,779` OOP + `336,000` IP) | **Exact match** |
| Build Time | `0.21 s` | `0.80 s` | GTOpen **3.8× faster** |
| Solve Time (to `<= 0.35%` pot) | **`10.14 s`** (`140` iters) | **`66.49 s`** (`280` iters) | GTOpen GPU **6.56× faster** |
| Final Exploitability | `0.3293%` pot | `0.3300%` pot | Equivalent |
| Peak Process RSS | `1,392 MiB` (Priv `3,890 MiB`) | `1,531 MiB` (Priv `1,528 MiB`) | Similar RSS |
| Peak GPU VRAM | `3,388 MiB` (full VRAM-resident) | N/A (CPU) | Fits cleanly in 8 GB |
| Root EV (OOP / IP) | `104.803` / `75.197` | `104.762` / `75.238` | Δ `0.041` chips (`0.023%` pot) |
| Root OOP Strategy (Check / B33 / B75) | `26.65%` / `16.36%` / `56.99%` | `25.96%` / `16.29%` / `57.76%` | Max Δ `0.77 pp` |
| IP vs OOP Check (Check / B33 / B75) | `48.68%` / `50.90%` / `0.42%` | `46.45%` / `53.55%` / `0.00%` | Max Δ `2.65 pp` |

### Spot B — BTN vs BB SRP `As7h4d` (~2.4 GB Arena)

| Metric | GTOpen v1.42.0 / v1.43.0 (RTX 4060 Ti GPU) | PioSOLVER 3.9.1 (`pio_cfr`, 16T CPU, `iso 1 1`) | Comparison |
| --- | ---: | ---: | --- |
| Canonical Total Nodes | `1,356,685` (`1,415,974` unpruned struct) | `1,356,685` | **Exact match** (0 redundant branches) |
| Canonical Decision Nodes | `565,468` (`577,179` unpruned struct) | `565,468` (`302,874` OOP + `262,594` IP) | **Exact match** |
| Build Time | `0.42 s` | `2.12 s` | GTOpen **5.0× faster** |
| Solve Time (to `<= 0.35%` pot) | **`40.96 s`** (`170` iters) | **`73.57 s`** (`130` iters) | GTOpen GPU **1.80× faster** |
| Final Exploitability | `0.3216%` pot | `0.3309%` pot | Equivalent |
| Peak Process RSS | `4,044 MiB` (Priv `10,205 MiB`) | `3,952 MiB` (Priv `3,955 MiB`) | Similar RSS |
| Peak GPU VRAM | `6,956 MiB` (compressed/streaming GPU) | N/A (CPU) | Auto-fits 8 GB card |
| Root EV (OOP / IP) | `22.247` / `32.754` | `22.250` / `32.750` | Δ `0.0035` chips (`0.006%` pot) |
| IP vs OOP Check (Check / B33 / B75) | `47.09%` / `49.11%` / `3.80%` | `44.49%` / `54.07%` / `1.44%` | Max Δ `4.96 pp` |

---

## 2. Save File Sizes & Write Speeds (BEFORE vs. AFTER vs. PioSOLVER 3.9.1)

All AFTER saves were executed through the live async HTTP API (`POST /api/save { async: true }` + `GET /api/save/status`), confirming non-blocking background writes with real-time phase/byte/node progress reporting (`starting` → `turn_evs`/`writing`/`arenas` → `footer` → `done`).

### Spot A — 3-Bet Pot `Qs9d4c`

| Format | File Size (MiB) | Write Time (s) | vs. Legacy `.gto` v2 | vs. Pio Equivalent |
| --- | ---: | ---: | --- | --- |
| **BEFORE**: GTOpen v1.42.0 `.gto` (v2) | `1,119.84` | `0.933` | `1.0×` (baseline) | `8.6×` larger than Pio Small |
| PioSOLVER 3.9.1 Small (`no_rivers`) | `130.70` | `0.149` | `8.6×` smaller | `1.0×` (Pio Small) |
| PioSOLVER 3.9.1 Full (`full`) | `1,380.94` | `2.094` | `1.2×` larger | `1.0×` (Pio Full) |
| **AFTER**: GTOpen v1.43.0 **Small `.gto` (v4)** | **`3.96`** | `0.695` | **`282.8×` smaller** | **`33.0×` smaller** than Pio Small |
| **AFTER**: GTOpen v1.43.0 **Full `.gto` (v4 zstd)** | **`295.24`** | `6.421` | **`3.8×` smaller** | **`4.7×` smaller** than Pio Full |
| **AFTER**: GTOpen v1.43.0 **Small `.cfr` (Pio 3.0)** | **`63.69`** | **`0.200`** | **`17.6×` smaller** | **`2.05×` smaller** than Pio Small |
| **AFTER**: GTOpen v1.43.0 **Full `.cfr` (Pio 3.0)** | **`390.69`** | `9.464` | **`2.9×` smaller** | **`3.53×` smaller** than Pio Full |

### Spot B — BTN vs BB SRP `As7h4d`

| Format | File Size (MiB) | Write Time (s) | vs. Legacy `.gto` v2 | vs. Pio Equivalent |
| --- | ---: | ---: | --- | --- |
| **BEFORE**: GTOpen v1.42.0 `.gto` (v2) | `4,542.79` | `5.371` | `1.0×` (baseline) | `37.9×` larger than Pio Small |
| PioSOLVER 3.9.1 Small (`no_rivers`) | `119.84` | `0.299` | `37.9×` smaller | `1.0×` (Pio Small) |
| PioSOLVER 3.9.1 Full (`full`) | `3,825.27` | `10.602` | `1.2×` smaller | `1.0×` (Pio Full) |
| **AFTER**: GTOpen v1.43.0 **Small `.gto` (v4)** | **`18.59`** | `1.888` | **`244.4×` smaller** | **`6.45×` smaller** than Pio Small |
| **AFTER**: GTOpen v1.43.0 **Full `.gto` (v4 zstd)** | **`1,312.72`** | `16.983` | **`3.46×` smaller** | **`2.91×` smaller** than Pio Full |
| **AFTER**: GTOpen v1.43.0 **Small `.cfr` (Pio 3.0)** | **`63.64`** | **`0.190`** | **`71.4×` smaller** | **`1.88×` smaller** than Pio Small |
| **AFTER**: GTOpen v1.43.0 **Full `.cfr` (Pio 3.0)** | **`806.14`** | `17.115` | **`5.64×` smaller** | **`4.75×` smaller** than Pio Full |

---

## 3. Live `PioSOLVER3-pro.exe` `.cfr` Interoperability Verification

GTOpen-exported Small (`no_rivers`) and Full `.cfr` files for both spots were loaded directly in `C:\poker\PioSOLVER 3\PioSOLVER3-pro.exe` (`3.9.1`) via UPI (`load_tree`, `show_children`, `show_strategy`, `show_range`).

| Spot & File | Pio Load Status | Pio Load Time | Node Checked | Pio Loaded Frequencies | GTOpen In-Memory Frequencies |
| --- | --- | ---: | --- | --- | --- |
| Spot A `small_cfr` | **`load_tree ok!`** | `0.039 s` | `r:0` (OOP) | Check `26.99%`, B33 `16.58%`, B75 `56.44%` | Check `26.65%`, B33 `16.36%`, B75 `56.99%` |
| Spot A `full_cfr` | **`load_tree ok!`** | `0.036 s` | `r:0` (OOP) | Check `26.99%`, B33 `16.58%`, B75 `56.44%` | Check `26.65%`, B33 `16.36%`, B75 `56.99%` |
| Spot B `small_cfr` | **`load_tree ok!`** | `0.020 s` | `r:0:c` (IP) | Check `47.27%`, B33 `48.95%`, B75 `3.79%` | Check `47.09%`, B33 `49.11%`, B75 `3.80%` |
| Spot B `full_cfr` | **`load_tree ok!`** | `0.032 s` | `r:0:c` (IP) | Check `47.27%`, B33 `48.95%`, B75 `3.79%` | Check `47.09%`, B33 `49.11%`, B75 `3.80%` |

*(Note: Small ~0.2–0.5 pp aggregate differences between the two columns reflect blocker-adjusted `reach × valid` weighting in GTOpen's UI summary vs. plain `reach` weighting in the UPI summary script; per-combo strategy fidelity verified in `pio_cfr_tests` is `< 2e-3` across Flop, isomorphic Turn, and compacted River nodes.)*

---

## 4. Browse On-Demand River Re-solve Latency & Fidelity

Loaded GTOpen's Small `.gto` (v4) and Small `.cfr` files back via `POST /api/load { path }` and queried both the Flop root and a River node (`check-check` flop → turn `2c` → `check-check` turn → river `2d`):

| Spot & Loaded File | File Load Time | Root EV (OOP / IP) vs. Full Solve | River Cold Latency (Target `< 500 ms`) | River Warm Latency (LRU Cache) | River EV (OOP / IP): Full vs. On-Demand | River Strategy: Full vs. On-Demand |
| --- | ---: | --- | ---: | ---: | --- | --- |
| Spot A `small_gto` (v4) | `0.537 s` | `104.803 / 75.197` (**0.0000 diff**) | **`7.6 ms`** | **`1.14 ms`** | `95.12 / 84.88` vs `94.98 / 85.02` (Δ `0.077%` pot) | Check `46.3%` vs `45.6%`, B33 `30.0%` vs `33.4%`, B75 `23.8%` vs `21.0%` |
| Spot A `small_cfr` | `0.628 s` | Strategy exact (`< 0.001 pp`), graceful EV fallback | **`7.5 ms`** | — | Re-solved cleanly | — |
| Spot B `small_gto` (v4) | `0.599 s` | `22.247 / 32.754` (**0.0000 diff**) | **`18.1 ms`** | **`2.86 ms`** | `24.06 / 30.94` vs `24.05 / 30.95` (Δ `0.026%` pot) | Check `66.6%` vs `67.5%`, B75 `33.4%` vs `32.5%` (Δ `0.91 pp`) |
| Spot B `small_cfr` | `0.652 s` | Strategy exact, graceful EV fallback | **`12.6 ms`** | — | Re-solved cleanly | — |

---

## Raw Measurement Artifacts

- BEFORE baseline JSON: `p2_baseline.json` (in conversation scratch directory)
- AFTER benchmark & oracle JSON: `p2_after.json` (in conversation scratch directory)
