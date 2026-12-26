//! Named, portable Setup JSON files. Never opens or changes the active solver.
use crate::{bad_request, saves_dir, ApiError};
use axum::{http::StatusCode, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs, path::PathBuf, sync::Mutex};

const PREFIX: &str = "setup-";
const SCHEMA: &str = "gtopen-tree-config/1";
static WRITER: Mutex<()> = Mutex::new(());

#[derive(Deserialize)]
pub struct Name {
    name: String,
}

#[derive(Deserialize)]
pub struct Save {
    name: String,
    config: Value,
    #[serde(default)]
    overwrite: bool,
}

fn io(e: std::io::Error) -> ApiError {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

fn directory() -> Result<PathBuf, ApiError> {
    let dir = saves_dir().join("configs");
    fs::create_dir_all(&dir).map_err(io)?;
    Ok(dir)
}

fn filename(name: &str) -> Result<String, ApiError> {
    if name.is_empty()
        || name.trim() != name
        || name.len() > 180
        || !name
            .chars()
            .all(|c| c.is_alphanumeric() || " ._-()+%".contains(c))
    {
        return Err(bad_request(
            "Use letters, numbers, spaces or . _ - ( ) + % in the name.",
        ));
    }
    Ok(format!("{PREFIX}{name}.json"))
}

fn read_config(path: &std::path::Path) -> Result<Value, ApiError> {
    let meta = fs::symlink_metadata(path).map_err(io)?;
    if !meta.is_file() || meta.len() > 2_097_152 {
        return Err(bad_request("Invalid setup file or file too large."));
    }
    let value: Value = serde_json::from_slice(&fs::read(path).map_err(io)?)
        .map_err(|_| bad_request("Cannot read setup JSON."))?;
    if value["schema"] != SCHEMA {
        return Err(bad_request("Unknown setup format."));
    }
    Ok(value)
}

pub async fn list() -> Result<Json<Vec<String>>, ApiError> {
    let mut names = Vec::new();
    for entry in fs::read_dir(directory()?).map_err(io)? {
        let entry = entry.map_err(io)?;
        if !entry.file_type().map_err(io)?.is_file() {
            continue;
        }
        let file = entry.file_name();
        if let Some(name) = file
            .to_str()
            .and_then(|s| s.strip_prefix(PREFIX))
            .and_then(|s| s.strip_suffix(".json"))
        {
            if filename(name).is_ok() {
                names.push(name.to_owned());
            }
        }
    }
    names.sort();
    Ok(Json(names))
}

pub async fn load(Json(input): Json<Name>) -> Result<Json<Value>, ApiError> {
    read_config(&directory()?.join(filename(&input.name)?)).map(Json)
}

pub async fn save(Json(input): Json<Save>) -> Result<Json<Value>, ApiError> {
    let path = directory()?.join(filename(&input.name)?);
    let bytes = serde_json::to_vec_pretty(&input.config).map_err(|e| bad_request(e.to_string()))?;
    if input.config["schema"] != SCHEMA || bytes.len() > 2_000_000 {
        return Err(bad_request("Invalid setup or file too large."));
    }
    let _guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if path.try_exists().map_err(io)? {
        if !input.overwrite {
            return Err((
                StatusCode::CONFLICT,
                "A setup with this name already exists.".into(),
            ));
        }
        read_config(&path)?;
    }
    // Publish only a complete JSON file. A failed write must leave the old setup intact.
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&tmp).map_err(io)?;
    let write = std::io::Write::write_all(&mut file, &bytes);
    drop(file);
    if let Err(e) = write.and_then(|_| fs::rename(&tmp, &path)) {
        let _ = fs::remove_file(tmp);
        return Err(io(e));
    }
    Ok(Json(json!({"ok": true})))
}

pub async fn delete(Json(input): Json<Name>) -> Result<Json<Value>, ApiError> {
    let path = directory()?.join(filename(&input.name)?);
    let _guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    read_config(&path)?;
    fs::remove_file(path).map_err(io)?;
    Ok(Json(json!({"ok": true})))
}

#[cfg(test)]
mod tests {
    #[test]
    fn setup_names_are_single_files() {
        assert_eq!(super::filename("河牌 5%").unwrap(), "setup-河牌 5%.json");
        for name in ["", " a", "../test", r"a\b", "drive:stream", "a\nb"] {
            assert!(super::filename(name).is_err());
        }
    }
}
