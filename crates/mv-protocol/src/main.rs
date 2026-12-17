//! Offline semantic validation for producers and static archive maintainers.
use anyhow::{Context, Result, ensure};
use mv_protocol::{
    MAX_FILE_BYTES, parse_json, validate_archive, validate_definition, validate_measurement,
};
use std::{env, fs, path::PathBuf};

fn main() -> Result<()> {
    let mut paths = env::args_os().skip(1).map(PathBuf::from);
    let path = paths
        .next()
        .context("usage: mv-protocol ARCHIVE | DEFINITION [MEASUREMENT ...]")?;
    let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
    let first = parse_json(&bytes)?;
    if first.get("definitions").is_some() {
        ensure!(paths.next().is_none(), "pass one archive at a time");
        return validate_archive(&first);
    }
    ensure!(
        bytes.len() <= MAX_FILE_BYTES,
        "definition exceeds file limit"
    );
    validate_definition(&first)?;
    let mut seen = std::collections::BTreeSet::new();
    for path in paths {
        let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
        ensure!(
            bytes.len() <= MAX_FILE_BYTES,
            "oversized measurement {}",
            path.display()
        );
        let measurement = parse_json(&bytes).with_context(|| path.display().to_string())?;
        validate_measurement(&measurement, &first).with_context(|| path.display().to_string())?;
        ensure!(
            seen.insert(measurement["measurement_id"].as_str().unwrap().to_owned()),
            "duplicate measurement ID"
        );
    }
    Ok(())
}
