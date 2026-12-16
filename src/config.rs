//! Optional JSON runtime config (`qwen4.json`). Every value has a built-in default.

use std::io;
use std::path::Path;
use std::sync::OnceLock;

use crate::json::{parse_json, JsonVal};

/// Picked up from the working directory when neither `--config` nor `QWEN4_CONFIG` is given.
pub const DEFAULT_CONFIG_PATH: &str = "qwen4.json";
pub const CONFIG_ENV_VAR: &str = "QWEN4_CONFIG";

const MIB: u64 = 1024 * 1024;
const MAX_OVERHEAD_MIB: u64 = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppConfig {
    /// RAM reserved inside the budget for allocations the planner does not itemize.
    pub runtime_overhead_mib: u64,
    /// Extra budget granted to `Zone 1` hot experts when exact `--top-k 8` is requested (`0` keeps the
    /// effective budget exactly at `--ram`).
    pub top8_extra_ram_mib: u64,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            runtime_overhead_mib: 400,
            top8_extra_ram_mib: 2048,
        }
    }
}

static ACTIVE: OnceLock<AppConfig> = OnceLock::new();

fn parse_config(src: &str) -> Result<AppConfig, String> {
    let JsonVal::Obj(entries) = parse_json(src)? else {
        return Err("top level must be a JSON object".to_string());
    };
    let mut cfg = AppConfig::default();
    for (key, val) in &entries {
        match key.as_str() {
            "runtime_overhead_mib" => {
                cfg.runtime_overhead_mib = val
                    .as_f64()
                    .filter(|n| n.fract() == 0.0 && (0.0..=MAX_OVERHEAD_MIB as f64).contains(n))
                    .ok_or_else(|| {
                        format!("'{key}' must be an integer in 0..={MAX_OVERHEAD_MIB}")
                    })? as u64;
            }
            "top8_extra_ram_mib" => {
                cfg.top8_extra_ram_mib = val
                    .as_f64()
                    .filter(|n| n.fract() == 0.0 && (0.0..=MAX_OVERHEAD_MIB as f64).contains(n))
                    .ok_or_else(|| {
                        format!("'{key}' must be an integer in 0..={MAX_OVERHEAD_MIB}")
                    })? as u64;
            }
            other => return Err(format!("unknown key '{other}'")),
        }
    }
    Ok(cfg)
}

/// Loads the config once at startup. An explicitly requested file must exist;
/// a missing default file silently falls back to built-in defaults.
pub fn init(explicit: Option<&Path>) -> io::Result<()> {
    let from_env = std::env::var_os(CONFIG_ENV_VAR);
    let requested = explicit.or_else(|| from_env.as_deref().map(Path::new));
    let path = requested.unwrap_or_else(|| Path::new(DEFAULT_CONFIG_PATH));
    let cfg = match std::fs::read_to_string(path) {
        Ok(src) => parse_config(&src).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {e}", path.display()),
            )
        })?,
        Err(e) if requested.is_none() && e.kind() == io::ErrorKind::NotFound => {
            AppConfig::default()
        }
        Err(e) => {
            return Err(io::Error::new(e.kind(), format!("{}: {e}", path.display())));
        }
    };
    let _ = ACTIVE.set(cfg);
    Ok(())
}

pub fn runtime_overhead_bytes() -> u64 {
    ACTIVE
        .get()
        .copied()
        .unwrap_or_default()
        .runtime_overhead_mib
        * MIB
}

pub fn top8_extra_ram_bytes() -> u64 {
    ACTIVE.get().copied().unwrap_or_default().top8_extra_ram_mib * MIB
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_config_values_and_errors() {
        assert_eq!(parse_config("{}").unwrap(), AppConfig::default());
        assert_eq!(
            parse_config(r#"{"runtime_overhead_mib": 512}"#)
                .unwrap()
                .runtime_overhead_mib,
            512
        );
        assert!(parse_config(r#"{"runtime_overhead_mib": -1}"#).is_err());
        assert!(parse_config(r#"{"runtime_overhead_mib": 1.5}"#).is_err());
        assert!(parse_config(r#"{"runtime_overhed_mib": 400}"#).is_err());
        assert_eq!(
            parse_config(r#"{"top8_extra_ram_mib": 0}"#)
                .unwrap()
                .top8_extra_ram_mib,
            0
        );
        assert!(parse_config(r#"{"top8_extra_ram_mib": -5}"#).is_err());
        assert!(parse_config("[]").is_err());
    }
}
