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
/// Resolve only campaign-local pinned files, even when the archive has moved.
pub(crate) fn starts(run:&Path, manifest:&Value, case:&core::Case)->Result<Vec<Scheme>> {
    safe(&case.id)?;
    let count = match manifest["budget"].get("extra_start") {
        None => 0,
        Some(paths) => paths.as_array().context("invalid extra starts")?.len(),
    };
    if count>0 && manifest["cases"].as_array().is_none_or(|v|v.len()!=1) {
        bail!("extra starts require one case");
    }
    let mut seen=std::collections::HashSet::new();
    let mut seeds=Vec::new();
    for i in 0..=count {
        let name=if i==0{format!("{}.scheme.txt",case.id)}else{format!("extra-{:03}.scheme.txt",i-1)};
        let mut c=case.clone();
        c.seed=Some(PathBuf::from("inputs").join(name));
        let scheme=c.load(run)?;
        if !seen.insert(scheme.fingerprint()){bail!("duplicate pinned seed");}
        seeds.push(scheme);
    }
    let hashes=seeds.iter().map(crate::paired::hash).collect::<Vec<_>>();
    if manifest.get("input_hashes").is_some() && manifest["input_hashes"][&case.id]!=json!(hashes){
        bail!("pinned input digest mismatch for {}",case.id);
    }
    Ok(seeds)
}

fn export_inputs(run:&Path, dst:&Path, manifest:&mut Value)->Result<()> {
    let cases:Vec<core::Case>=serde_json::from_value(manifest["cases"].clone())?;
    let mut verified=serde_json::Map::new();
    let mut extra=Vec::new();
    for case in &cases {
        let seeds=starts(run,manifest,case)?;
        verified.insert(case.id.clone(),json!(seeds.iter().map(crate::paired::hash).collect::<Vec<_>>()));
        for (i,s) in seeds.iter().enumerate() {
            let name=if i==0{format!("{}.scheme.txt",case.id)}else{format!("extra-{:03}.scheme.txt",i-1)};
            let rel=PathBuf::from("inputs").join(name);
            capped(&dst.join(&rel),s.to_text("start","ATS verified input").as_bytes())?;
            if i>0 {extra.push(rel);}
        }
    }
    manifest["input_hashes"]=Value::Object(verified);
    manifest["budget"]=crate::catalog::public_budget(manifest["budget"].clone());
    manifest["budget"]["extra_start"]=json!(extra);
    for case in manifest["cases"].as_array_mut().unwrap(){
        case["seed"]=json!(format!("inputs/{}.scheme.txt",field(case,"id")?));
    }
    Ok(())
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
        export_inputs(run,&tmp,&mut manifest)?;
        let mut table=String::from("# Verified ATS trial results\n\nBest and target time refer to the search ring. Completion includes final harvest processing.\n\n| Case | Ring | Repeat | Policy | Start | Best | Target | Search s | Completion s | Kernel s | Time to target s | Best lifted Z_T |\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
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
            if manifest["input_hashes"][&cid][0]!=r["start_hash"]{bail!("trial and pinned seed disagree");}
            let mut lifts=serde_json::Map::new();
            for (class,lift) in crate::witnesses::winners(&dir,&best)?{
                let file=format!("best-{class}.scheme.txt");
                let text=lift.text();
                capped(&dst.join(&file),text.as_bytes())?;
                let mut record=json!({"rank":lift.rank,"nnz":lift.nnz,"path":file,
                    "sha256":core::digest(text.as_bytes()),"original_sha256":lift.digest});
                if let Some(input)=lift.source {
                    let source=format!("best-{class}-input.scheme.txt");
                    capped(&dst.join(&source),input.to_text("source","ATS verified lift input").as_bytes())?;
                    record["input"]=json!(source);
                }
                lifts.insert(class.to_owned(),record);
            }
            if !lifts.is_empty(){r["verified_lifts"]=Value::Object(lifts);}
            let events=fs::read(dir.join("improvements.jsonl"))?;
            capped(&dst.join("improvements.jsonl"),&events)?;
            if include_observations{let obs=fs::read(dir.join("observations.jsonl"))?;capped(&dst.join("observations.jsonl"),&obs)?;}
            let wall=r["wall_s"].as_f64().context("missing wall_s")?;let kernel=r["kernel_s"].as_f64().context("missing kernel_s")?;
            let hit=r["time_to_target_s"].as_f64().map(|x|format!("{x:.3}")).unwrap_or_else(||"censored".into());
            let completion=r["completion_wall_s"].as_f64().map(|t|format!("{t:.3}")).unwrap_or_else(||"—".into());
            let zt=r["verified_lifts"]["zt"]["rank"].as_u64().map(|rank|rank.to_string()).unwrap_or_else(||"—".into());
            table.push_str(&format!("| {cid} | {} | {repeat} | {method} | {sr} | {br} | {target} | {wall:.3} | {completion} | {kernel:.3} | {hit} | {zt} |\n",ring.name()));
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
