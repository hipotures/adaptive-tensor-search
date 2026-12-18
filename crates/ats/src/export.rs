//! Explicit compact scientific export. Never publishes Git or private spool data.
use anyhow::{bail,Context,Result};
use fmm::scheme::{Scheme,Ring};
use serde_json::{json,Value};
use std::{fs,path::{Path,PathBuf}};
use crate::core;
fn field<'a>(v:&'a Value,k:&str)->Result<&'a str>{v[k].as_str().with_context(||format!("missing string {k}"))}
fn number(v:&Value,k:&str)->Result<u64>{v[k].as_u64().with_context(||format!("missing integer {k}"))}
fn safe(s:&str)->Result<&str>{if !mv_protocol::valid_id(s){bail!("invalid artifact ID");}Ok(s)}
fn capped(path:&Path,bytes:&[u8])->Result<()>{
    if bytes.len()>1024*1024{bail!("compact artifact exceeds 1 MiB: {}",path.display());}
    core::atomic_write(path,bytes)
}
fn pretty(path:&Path,v:&Value)->Result<()>{capped(path,&serde_json::to_vec_pretty(v)?)}
pub(crate) fn scheme(path:&Path,rank:u64,digest:&str,fmt:&str,ring:Ring)->Result<Scheme>{
    let s=Scheme::parse(&fs::read_to_string(path)?).map_err(anyhow::Error::msg)?;
    s.verify().map_err(anyhow::Error::msg)?;
    if s.ring!=ring||s.rank() as u64!=rank||s.fmt!=fmm::scheme::Format::parse(fmt).map_err(anyhow::Error::msg)?||core::digest(s.to_text("ats","canonical serialization").as_bytes())!=digest{bail!("witness mismatch: {}",path.display());}
    Ok(s)
}
pub fn export(run:&Path,out:&Path,include_observations:bool)->Result<()>{
    if out.exists(){bail!("export destination already exists");}
    let mut manifest:Value=serde_json::from_slice(&fs::read(run.join("run.json"))?)?;
    let mut rows:Vec<Value>=serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
    if rows.is_empty(){bail!("no completed trials to export");}
    let parent=out.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp=parent.join(format!(".ats-export-{}.tmp",crate::telemetry::id()));fs::create_dir(&tmp)?;
    let result=(||->Result<()>{
        if let Some(obj)=manifest.as_object_mut(){obj.remove("history");}
        if let Some(b)=manifest["budget"].as_object_mut(){b.remove("paired_data");b.remove("budget_data");}
        if let Some(cases)=manifest["cases"].as_array_mut(){for c in cases{if let Some(obj)=c.as_object_mut(){obj.remove("seed");}}}
        let mut table=String::from("# Verified ATS trial results\n\n| Case | Ring | Repeat | Policy | Start | Best | Target | Wall s | Kernel s | Time to target s |\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|\n");
        for r in &mut rows{
            let cid=safe(field(&r["case"],"id")?)?.to_owned();let fmt=field(&r["case"],"format")?.to_owned();
            let method=safe(field(r,"method")?)?.to_owned();let repeat=number(r,"repeat")?;
            let attempt=safe(field(r,"attempt")?)?.to_owned();
            if !attempt.starts_with("attempt-"){bail!("invalid attempt ID");}
            let rel=PathBuf::from(&cid).join(format!("r{repeat:03}")).join(&method);
            let dir=run.join(&rel).join(attempt);let dst=tmp.join("trials").join(&rel);
            let ring:core::SearchRing=serde_json::from_value(r["case"].get("ring").cloned().unwrap_or(json!("zt")))?;
            let sr=number(&r["case"],"start_rank")?;let br=number(r,"best_rank")?;let target=number(&r["case"],"target")?;
            let initial=scheme(&dir.join("start.scheme.txt"),sr,field(r,"start_hash")?,&fmt,ring.engine())?;
            let best=scheme(&dir.join("best.scheme.txt"),br,field(r,"best_hash")?,&fmt,ring.engine())?;
            capped(&dst.join("start.scheme.txt"),initial.to_text("start","ATS verified input").as_bytes())?;
            capped(&dst.join("best.scheme.txt"),best.to_text("best","ATS verified result").as_bytes())?;
            let events=fs::read(dir.join("improvements.jsonl"))?;
            capped(&dst.join("improvements.jsonl"),&events)?;
            if include_observations{let obs=fs::read(dir.join("observations.jsonl"))?;capped(&dst.join("observations.jsonl"),&obs)?;}
            let wall=r["wall_s"].as_f64().context("missing wall_s")?;let kernel=r["kernel_s"].as_f64().context("missing kernel_s")?;
            let hit=r["time_to_target_s"].as_f64().map(|x|format!("{x:.3}")).unwrap_or_else(||"censored".into());
            table.push_str(&format!("| {cid} | {} | {repeat} | {method} | {sr} | {br} | {target} | {wall:.3} | {kernel:.3} | {hit} |\n",ring.name()));
            r.as_object_mut().unwrap().remove("attempt");r["case"].as_object_mut().unwrap().remove("seed");
            r["evidence"]=json!(PathBuf::from("trials").join(&rel));
            pretty(&dst.join("result.json"),r)?;
        }
        let count=rows.len();pretty(&tmp.join("manifest.json"),&manifest)?;
        pretty(&tmp.join("summary.json"),&json!({"completed_trials":count,"observations_included":include_observations,"results":rows}))?;
        capped(&tmp.join("summary.md"),table.as_bytes())?;
        if out.exists(){bail!("export destination appeared during export");}fs::rename(&tmp,out)?;
        Ok(())
    })();
    if result.is_err(){let _=fs::remove_dir_all(&tmp);}
    result?;println!("Verified compact export: {}",out.display());Ok(())
}
