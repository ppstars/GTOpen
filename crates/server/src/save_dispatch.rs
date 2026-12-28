//! Dispatch layer isolating server save/load calls into `solver::save` and
//! `solver::pio_cfr`.

use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use solver::{
    cfr::Solver,
    pio_cfr::{self, CfrSaveMode},
    save::SaveMode,
    store::Storage,
};

/// PioSOLVER 3.0 `.cfr` magic (`0x48134ADE` little-endian).
const PIO_CFR_MAGIC: [u8; 4] = 0x4813_4ADEu32.to_le_bytes();

/// Save format/mode selectable from the UI and Batch Solve Queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchSaveMode {
    SmallCfr,
    FullCfr,
    SmallGto,
    FullGto,
    CompactGto,
    PackedGto,
}

impl DispatchSaveMode {
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("full_gto") => Ok(Self::FullGto),
            Some("packed_gto") => Ok(Self::PackedGto),
            Some("compact_gto") => Ok(Self::CompactGto),
            Some("small_gto") => Ok(Self::SmallGto),
            Some("small_cfr") => Ok(Self::SmallCfr),
            Some("full_cfr") => Ok(Self::FullCfr),
            Some(other) => Err(format!(
                "unknown save mode {other:?} (expected small_cfr, full_cfr, small_gto, full_gto, packed_gto, or compact_gto)"
            )),
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::SmallCfr | Self::FullCfr => "cfr",
            Self::SmallGto | Self::FullGto | Self::CompactGto | Self::PackedGto => "gto",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SmallCfr => "small_cfr",
            Self::FullCfr => "full_cfr",
            Self::SmallGto => "small_gto",
            Self::FullGto => "full_gto",
            Self::CompactGto => "compact_gto",
            Self::PackedGto => "packed_gto",
        }
    }
}

/// Progress snapshot emitted while writing a save file.
#[derive(Debug, Clone)]
pub struct DispatchProgress {
    pub phase: &'static str,
    pub bytes_written: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
}

/// Progress snapshot emitted while reading a save file.
#[derive(Debug, Clone)]
pub struct DispatchLoadProgress {
    pub phase: &'static str,
    pub bytes_read: u64,
    pub bytes_total: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
}

/// Live status served by `GET /api/save/status`.
#[derive(Debug, Clone, Serialize, Default)]
pub struct SaveStatus {
    /// "idle" | "saving" | "done" | "error"
    pub state: String,
    pub phase: String,
    pub mode: String,
    pub path: String,
    pub bytes_written: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
    pub percent: f64,
    pub elapsed_secs: f64,
    pub error: String,
}

impl SaveStatus {
    pub fn idle() -> Self {
        Self {
            state: "idle".to_string(),
            ..Default::default()
        }
    }
}

/// Live status served by `GET /api/load/status`.
#[derive(Debug, Clone, Serialize, Default)]
pub struct LoadStatus {
    /// "idle" | "loading" | "done" | "error"
    pub state: String,
    pub phase: String,
    pub path: String,
    pub bytes_read: u64,
    pub bytes_total: u64,
    pub nodes_done: u64,
    pub nodes_total: u64,
    pub percent: f64,
    pub elapsed_secs: f64,
    pub error: String,
}

impl LoadStatus {
    pub fn idle() -> Self {
        Self {
            state: "idle".to_string(),
            ..Default::default()
        }
    }
}

/// Returns true if `path` looks like a PioSOLVER `.cfr` file (by extension or
/// leading 4-byte magic).
pub fn is_cfr_file(path: &str) -> bool {
    if Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cfr"))
    {
        return true;
    }
    if let Ok(mut f) = std::fs::File::open(path) {
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() && magic == PIO_CFR_MAGIC {
            return true;
        }
    }
    false
}

/// Save a heads-up postflop `Solver` to `path` in the requested format/mode,
/// forwarding live progress updates to `on_progress`. Returns bytes written.
pub fn save_with_progress<F: FnMut(DispatchProgress)>(
    solver: &mut Solver,
    path: &str,
    mode: DispatchSaveMode,
    mut on_progress: F,
) -> Result<u64, String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create directory: {e}"))?;
        }
    }
    match mode {
        DispatchSaveMode::PackedGto => save_packed(solver, path, None),
        DispatchSaveMode::SmallCfr => {
            pio_cfr::save_pio_cfr(solver, path, CfrSaveMode::Small, |p| {
                on_progress(DispatchProgress {
                    phase: p.phase,
                    bytes_written: p.bytes_written,
                    nodes_done: p.nodes_done,
                    nodes_total: p.nodes_total,
                });
            })
        }
        DispatchSaveMode::FullCfr => pio_cfr::save_pio_cfr(solver, path, CfrSaveMode::Full, |p| {
            on_progress(DispatchProgress {
                phase: p.phase,
                bytes_written: p.bytes_written,
                nodes_done: p.nodes_done,
                nodes_total: p.nodes_total,
            });
        }),
        DispatchSaveMode::SmallGto => solver.save_v4(path, SaveMode::Small, |p| {
            on_progress(DispatchProgress {
                phase: p.phase,
                bytes_written: p.bytes_written,
                nodes_done: p.nodes_done,
                nodes_total: p.nodes_total,
            });
        }),
        DispatchSaveMode::FullGto => solver.save_v4(path, SaveMode::Full, |p| {
            on_progress(DispatchProgress {
                phase: p.phase,
                bytes_written: p.bytes_written,
                nodes_done: p.nodes_done,
                nodes_total: p.nodes_total,
            });
        }),
        DispatchSaveMode::CompactGto => solver.save_v4(path, SaveMode::Compact, |p| {
            on_progress(DispatchProgress {
                phase: p.phase,
                bytes_written: p.bytes_written,
                nodes_done: p.nodes_done,
                nodes_total: p.nodes_total,
            });
        }),
    }
}

/// Load either a `.gto` save (v2/v3/v4) or a PioSOLVER 3.0 `.cfr` save.
/// Returns `(solver, is_small_save)`.
pub fn load_any(path: &str, storage: Storage) -> Result<(Solver, bool), String> {
    load_any_with_progress(path, storage, |_| {})
}

/// Like [`load_any`], forwarding streaming load progress updates to `on_progress`.
pub fn load_any_with_progress<F: FnMut(DispatchLoadProgress)>(
    path: &str,
    storage: Storage,
    mut on_progress: F,
) -> Result<(Solver, bool), String> {
    if is_cfr_file(path) {
        pio_cfr::load_pio_cfr_with_progress(path, storage, |p| {
            on_progress(DispatchLoadProgress {
                phase: p.phase,
                bytes_read: p.bytes_read,
                bytes_total: p.bytes_total,
                nodes_done: p.nodes_done,
                nodes_total: p.nodes_total,
            });
        })
    } else {
        let solver = Solver::load_with_storage_progress(path, storage, |p| {
            on_progress(DispatchLoadProgress {
                phase: p.phase,
                bytes_read: p.bytes_read,
                bytes_total: p.bytes_total,
                nodes_done: p.nodes_done,
                nodes_total: p.nodes_total,
            });
        })?;
        let is_small = solver.is_small_save;
        Ok((solver, is_small))
    }
}

pub fn save_packed(solver: &Solver, path: &str, accuracy: Option<f64>) -> Result<u64, String> {
    if solver.is_small_save {
        return Err("Rebuild the full tree before saving all streets".into());
    }
    if let Some(parent) = Path::new(path).parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    solver.save_small(path, accuracy)?;
    std::fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| e.to_string())
}
