//! Durable, best-effort publication of exact ternary records to the canonical RaD catalog.
//! No network operations run on the GPU search thread.
use crate::{core,telemetry};
use anyhow::{bail,Context,Result};
use fmm::scheme::{Format,Ring,Scheme};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::BTreeMap,fs,path::{Path,PathBuf},process::Command,sync::mpsc::{self,Sender},thread,time::Duration};

const TOPIC:&str="matrix-multiplication-flip-graph";
const IMPORT:&str="matrix-multiplication-flip-graph/runs/ats-catalog-imports/results";
const DIRS:[&str;3]=[
    "matrix-multiplication-flip-graph/runs/20261129T1003Z-structured-formats-n6/results",
    "matrix-multiplication-flip-graph/runs/20261129T0925Z-structured-uu6/results",IMPORT
];
const HTTPS:&str="https://github.com/hipotures/rad.git";
const SSH:&str="git@github.com:hipotures/rad.git";
const OPS:[&str;21]=["uu","ut","st","kt","wt","ul","us","uw","uk","ug","gt","sg","wg","kg","ss","sw","ww","sk","kk","sl","kw"];

fn format_parts(s:&str)->Option<(&str,usize)>{
    let op=s.get(..2)?;
    let n:usize=s.get(2..)?.parse().ok()?;
    (OPS.contains(&op)&&(4..=10).contains(&n)&&s==format!("{op}{n}")).then_some((op,n))
}
fn digest(s:&Scheme)->String{core::digest(s.to_text("ats","canonical serialization").as_bytes())}
fn hex(s:&str,len:usize)->bool{s.len()==len&&s.bytes().all(|b|b.is_ascii_hexdigit())}
fn write_json(p:&Path,v:&impl Serialize)->Result<()>{core::atomic_write(p,&serde_json::to_vec_pretty(v)?)}

#[derive(Clone,Debug,Serialize,Deserialize)]
struct Candidate{
    schema:u32,format:String,rank:usize,sha256:String,scheme:String,
    discovered_utc:String,provenance:Value,
}
impl Candidate{
    fn new(s:&Scheme,provenance:Value)->Result<Self>{
        if s.ring!=Ring::ZT||format_parts(&s.fmt.to_string()).is_none(){bail!("unsupported catalog tensor/ring");}
        s.verify().map_err(anyhow::Error::msg)?;
        Ok(Self{schema:1,format:s.fmt.to_string(),rank:s.rank(),sha256:digest(s),
            scheme:s.to_text("ats","canonical serialization"),discovered_utc:telemetry::now(),provenance})
    }
    fn validate(&self)->Result<Scheme>{
        if self.schema!=1||format_parts(&self.format).is_none()||!hex(&self.sha256,64)||self.scheme.len()>512*1024{
            bail!("invalid catalog candidate metadata");
        }
        let s=Scheme::parse(&self.scheme).map_err(anyhow::Error::msg)?;
        if s.ring!=Ring::ZT||s.fmt.to_string()!=self.format||s.rank()!=self.rank||digest(&s)!=self.sha256{bail!("catalog candidate mismatch");}
        s.verify().map_err(anyhow::Error::msg)?;
        Ok(s)
    }
}
fn queue_dir(root:&Path)->PathBuf{root.join("work/catalog-publication")}
/// Called only for a newly verified incumbent. Queue survives process exit and network failure.
pub fn enqueue(root:&Path,s:&Scheme,provenance:Value)->Result<bool>{
    if s.ring!=Ring::ZT||format_parts(&s.fmt.to_string()).is_none(){return Ok(false);}
    let c=Candidate::new(s,provenance)?;
    let q=queue_dir(root);
    let name=format!("{}-{}.json",c.format,c.sha256);
    if q.join("done").join(&name).is_file()||q.join("pending").join(&name).is_file(){return Ok(false);}
    write_json(&q.join("pending").join(name),&c)?;Ok(true)
}
/// A rational lift is queued separately from ZT candidates. Its source is
/// retained for independent verification and provenance, never as a catalog record.
#[derive(Serialize,Deserialize)]
struct RationalCandidate{
    input:String,terms:crate::lifting::RationalTerms,sha256:String,
    discovered_utc:String,provenance:Value,
}
impl RationalCandidate{
    fn validate(&self)->Result<Scheme>{
        let input=Scheme::parse(&self.input).map_err(anyhow::Error::msg)?;
        input.verify().map_err(anyhow::Error::msg)?;
        if input.ring==Ring::ZT||format_parts(&input.fmt.to_string()).is_none(){
            bail!("unsupported rational lift source");
        }
        crate::lifting::verify_rational(&input,&self.terms)?;
        let text=crate::lifting::rational_text(&input,&self.terms,"ats");
        if text.len()>1024*1024||core::digest(text.as_bytes())!=self.sha256{bail!("rational candidate mismatch");}
        Ok(input)
    }
}
pub fn enqueue_rational(root:&Path,input:&Scheme,terms:&crate::lifting::RationalTerms,provenance:Value)->Result<bool>{
    if format_parts(&input.fmt.to_string()).is_none(){return Ok(false);}
    if fmm::f3lift::classify_rational(terms)==fmm::f3lift::RationalClass::Ternary {
        input.verify().map_err(anyhow::Error::msg)?;
        if input.ring==Ring::ZT{bail!("expected a finite-field lift input");}
        crate::lifting::verify_rational(input,terms)?;
        let z=crate::lifting::ternary_from_rational(input,terms)?.context("ternary conversion failed")?;
        return enqueue(root,&z,provenance);
    }
    let text=crate::lifting::rational_text(input,terms,"ats");
    let c=RationalCandidate{input:input.to_text("ats","lift input"),terms:terms.clone(),
        sha256:core::digest(text.as_bytes()),discovered_utc:telemetry::now(),provenance};
    c.validate()?;
    let q=queue_dir(root);
    let name=format!("{}-{}-q.json",input.fmt,c.sha256);
    if q.join("done").join(&name).is_file()||q.join("pending-rational").join(&name).is_file(){return Ok(false);}
    write_json(&q.join("pending-rational").join(name),&c)?;
    Ok(true)
}
fn twin(s:&Scheme)->Result<Option<Scheme>>{
    let name=s.fmt.to_string();
    let Some((op,n))=format_parts(&name) else{return Ok(None)};
    let target=match op{"uu"=>"ut","ut"=>"uu","ug"=>"gt","gt"=>"ug",_=>return Ok(None)};
    let mut t=s.clone();
    t.fmt=Format::parse(&format!("{target}{n}")).map_err(anyhow::Error::msg)?;
    for v in &mut t.terms{v.swap(0,2);}
    for v in &mut t.neg{v.swap(0,2);}
    t.verify().map_err(anyhow::Error::msg).context("exact isomorphic twin verification")?;
    Ok(Some(t))
}
fn best_zt(catalog:&Value,fmt:&str)->Option<u64>{
    let (op,n)=format_parts(fmt)?;
    let cell=&catalog["formats"][op][n.to_string()];
    let a=(cell["best_zt"]["ring"].as_str().is_none_or(|r|r=="Z_T")).then(||cell["best_zt"]["rank"].as_u64()).flatten();
    let b=(cell["best_overall"]["ring"]=="Z_T").then(||cell["best_overall"]["rank"].as_u64()).flatten();
    a.into_iter().chain(b).min()
}
fn remote(root:&Path)->Result<String>{
    let allowed=|s:&str|matches!(s,HTTPS|SSH|"https://github.com/hipotures/rad"|"ssh://git@github.com/hipotures/rad.git");
    if let Ok(s)=std::env::var("ATS_RAD_REMOTE"){
        if !allowed(&s){bail!("ATS_RAD_REMOTE must be a credential-free URL for hipotures/rad");}
        return Ok(s);
    }
    if let Some(parent)=root.parent(){
        if let Ok(s)=git(&parent.join("rad"),&["remote","get-url","origin"]){
            let s=s.trim();if allowed(s){return Ok(s.into());}
        }
    }
    Ok(HTTPS.into())
}
fn command(dir:&Path,program:&str,args:&[&str])->Result<String>{
    // Bound network/verification waits; never prompt on a background publication thread.
    let output=Command::new("timeout").args(["--kill-after=5s","120s",program]).args(args)
        .current_dir(dir).env("GIT_TERMINAL_PROMPT","0").env("GCM_INTERACTIVE","Never")
        .env("GIT_SSH_COMMAND","ssh -o BatchMode=yes")
        .output().with_context(||format!("launch {program} (requires coreutils timeout)"))?;
    if !output.status.success(){
        let err=String::from_utf8_lossy(&output.stderr);
        bail!("{program} {} failed ({}): {}",args.first().unwrap_or(&""),output.status,err.chars().take(1000).collect::<String>());
    }
    Ok(String::from_utf8(output.stdout)?)
}
fn git(dir:&Path,args:&[&str])->Result<String>{command(dir,"git",args)}
pub fn snapshot(root:&Path)->Result<Vec<u8>>{
    Ok(command(root,"gh",&["api","-H","Accept: application/vnd.github.raw+json",
        "repos/hipotures/rad/contents/matrix-multiplication-flip-graph/rank-catalog.json?ref=main"])?.into_bytes())
}
struct Checkout(PathBuf);
impl Drop for Checkout{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn checkout(q:&Path,url:&str)->Result<Checkout>{
    fs::create_dir_all(q)?;
    let path=q.join(format!("checkout-{}",telemetry::id()));
    let c=Checkout(path.clone());
    let p=path.to_str().context("non-UTF8 checkout path")?;
    git(q,&["clone","--depth=1","--filter=blob:none","--sparse","--no-tags","--branch","main","--",url,p])?;
    // Only the catalog, verifier, audit and the three authoritative scheme directories.
    let patterns=[
        "/.gitignore","/AGENTS.md","/tools/archive_workspace.py","/tools/text_evidence.py",
        "/matrix-multiplication-flip-graph/.gitignore",
        "/matrix-multiplication-flip-graph/rank-catalog.json",
        "/matrix-multiplication-flip-graph/catalog/verify.py",
        "/matrix-multiplication-flip-graph/code/build_scorecard.py",
        "/matrix-multiplication-flip-graph/runs/20261129T1003Z-structured-formats-n6/results/",
        "/matrix-multiplication-flip-graph/runs/20261129T0925Z-structured-uu6/results/",
        "/matrix-multiplication-flip-graph/runs/ats-catalog-imports/",
    ];
    let mut args=vec!["sparse-checkout","set","--no-cone"];args.extend(patterns);
    git(&path,&args)?;
    if !fs::read_to_string(path.join(TOPIC).join("code/build_scorecard.py"))?.contains("runs/ats-catalog-imports/results"){
        bail!("RaD scorecard does not yet include ATS imports");
    }
    Ok(c)
}
fn independent_ring(repo:&Path,fmt:&str,path:&Path)->Result<(u64,String)>{
    let (op,n)=format_parts(fmt).context("unsupported verification format")?;
    let text=command(repo,"python3",&["matrix-multiplication-flip-graph/catalog/verify.py",op,&n.to_string(),path.to_str().context("non-UTF8 scheme path")?])?;
    let field=|k:&str|text.split_whitespace().find_map(|x|x.strip_prefix(k));
    if field("mismatches=")!=Some("0"){bail!("independent verification did not report zero mismatches");}
    Ok((field("rank=").context("missing verified rank")?.parse()?,field("ring=").context("missing verified ring")?.to_owned()))
}
fn independent(repo:&Path,fmt:&str,path:&Path)->Result<(u64,bool)>{
    let (rank,ring)=independent_ring(repo,fmt,path)?;
    Ok((rank,ring=="Z_T"))
}
fn named_rank(name:&str,fmt:&str)->Option<u64>{
    let rest=name.strip_prefix(fmt)?.strip_prefix("_r")?;
    let (rank,tag)=rest.split_once('_')?;
    let tag=tag.strip_suffix(".scheme.txt")?;
    // Match the exact grammar of RaD build_scorecard.py.
    let parts:Vec<_>=tag.split('_').collect();
    if !(parts.len()==1||parts.len()==2)||!matches!(*parts.last()?,"zt"|"z"|"q"){return None;}
    if parts.len()==2&&(parts[0].is_empty()||!parts[0].bytes().all(|c|c.is_ascii_lowercase()||c.is_ascii_digit())){return None;}
    rank.parse().ok()
}
/// The generated JSON can lag behind a pushed witness. Inspect lower/equal-rank
/// tracked candidates in the same directories that the actual builder scans.
fn already_bounded(repo:&Path,catalog:&Value,fmt:&str,rank:u64)->Result<bool>{
    if best_zt(catalog,fmt).is_some_and(|r|r<=rank){return Ok(true);}
    for dir in DIRS{
        let names=git(repo,&["ls-files","--",dir])?;
        for rel in names.lines(){
            let p=Path::new(rel);
            let Some(name)=p.file_name().and_then(|n|n.to_str()) else{continue};
            if !named_rank(name,fmt).is_some_and(|r|r<=rank){continue;}
            let text=fs::read_to_string(repo.join(p))?;
            if text.lines().any(|l|matches!(l.trim(),"# field=F2"|"# field=F3"|"# field=F5")){continue;}
            let (r,zt)=independent(repo,fmt,p)?;
            if zt&&r<=rank{return Ok(true);}
        }
    }
    Ok(false)
}
fn filename(s:&Scheme)->String{format!("{}_r{}_ats{}_zt",s.fmt,s.rank(),&digest(s)[..24])}
fn publish_one(repo:&Path,catalog:&Value,c:&Candidate,s:&Scheme,staged:&mut Vec<String>,bounds:&mut BTreeMap<String,u64>)->Result<Value>{
    let fmt=s.fmt.to_string();let rank=s.rank() as u64;
    if rank>=Scheme::naive_in(s.fmt,Ring::ZT).rank() as u64{
        return Ok(json!({"format":fmt,"rank":rank,"status":"not_below_naive"}));
    }
    if bounds.get(&fmt).is_some_and(|r|*r<=rank)||already_bounded(repo,catalog,&fmt,rank)?{
        return Ok(json!({"format":fmt,"rank":rank,"status":"existing_bound"}));
    }
    let base=filename(s);
    let rel=format!("{IMPORT}/{base}.scheme.txt");
    let meta=format!("{IMPORT}/{base}.json");
    let file=repo.join(&rel);
    if file.exists()||repo.join(&meta).exists(){bail!("unexpected catalog filename collision");}
    let body=s.to_text(&base,&format!("ATS {} sha256={} (exact ZT)",c.provenance["source_revision"].as_str().unwrap_or("unknown"),digest(s)));
    if body.len()>1024*1024{bail!("catalog witness exceeds 1 MiB");}
    core::atomic_write(&file,body.as_bytes())?;
    let (checked,zt)=independent(repo,&fmt,Path::new(&rel))?;
    if checked!=rank||!zt{bail!("independent rank/ring mismatch");}
    let record=json!({"schema":1,"repository":"https://github.com/hipotures/adaptive-tensor-search",
        "format":fmt,"rank":rank,"ring":"Z_T","sha256":digest(s),"discovered_utc":c.discovered_utc,
        "original_format":c.format,"original_sha256":c.sha256,"isomorphic_twin":fmt!=c.format,
        "provenance":c.provenance,"verification":"Rust exact identity and RaD independent rational verifier"});
    let bytes=serde_json::to_vec_pretty(&record)?;
    if bytes.len()>1024*1024{bail!("catalog provenance exceeds 1 MiB");}
    core::atomic_write(&repo.join(&meta),&bytes)?;
    staged.extend([rel.clone(),meta]);bounds.insert(fmt.clone(),rank);
    Ok(json!({"format":fmt,"rank":rank,"status":"published","path":rel}))
}
fn publish_rational(repo:&Path,catalog:&Value,c:&RationalCandidate,input:&Scheme,staged:&mut Vec<String>,bounds:&mut BTreeMap<String,u64>)->Result<Value>{
    let fmt=input.fmt.to_string();let rank=input.rank() as u64;
    let (op,n)=format_parts(&fmt).context("unsupported rational format")?;
    let overall=&catalog["formats"][op][n.to_string()]["best_overall"];
    if rank>=input.fmt.naive_rank() as u64{
        return Ok(json!({"format":fmt,"rank":rank,"status":"not_below_naive"}));
    }
    // A rational witness improves the characteristic-zero overall bound.
    // Finite-field catalog entries cannot suppress this publication.
    let known=overall["ring"].as_str().is_some_and(|r|r=="Z_T"||r=="Z"||r=="Q"||r.starts_with("Z[1/"))
        && overall["rank"].as_u64().is_some_and(|r|r<=rank);
    if known||bounds.get(&fmt).is_some_and(|r|*r<=rank)||already_bounded(repo,catalog,&fmt,rank)?{
        return Ok(json!({"format":fmt,"rank":rank,"status":"existing_bound"}));
    }
    // The rank catalog can lag behind its authoritative tracked witnesses.
    for dir in DIRS{
        for rel in git(repo,&["ls-files","--",dir])?.lines(){
            let path=Path::new(rel);
            let Some(name)=path.file_name().and_then(|n|n.to_str()) else{continue};
            if !named_rank(name,&fmt).is_some_and(|r|r<=rank){continue;}
            let text=fs::read_to_string(repo.join(path))?;
            if text.lines().any(|l|matches!(l.trim(),"# field=F2"|"# field=F3"|"# field=F5")){continue;}
            let (checked,_)=independent_ring(repo,&fmt,path)?;
            if checked<=rank{return Ok(json!({"format":fmt,"rank":rank,"status":"existing_bound"}));}
        }
    }
    let base=format!("{}_r{}_ats{}_q",fmt,rank,&c.sha256[..24]);
    let rel=format!("{IMPORT}/{base}.scheme.txt");
    let meta=format!("{IMPORT}/{base}.json");
    if repo.join(&rel).exists()||repo.join(&meta).exists(){bail!("unexpected catalog filename collision");}
    let body=crate::lifting::rational_text(input,&c.terms,&base);
    core::atomic_write(&repo.join(&rel),body.as_bytes())?;
    let (checked,ring)=independent_ring(repo,&fmt,Path::new(&rel))?;
    if checked!=rank||ring=="Z_T"||matches!(ring.as_str(),"F2"|"F3"|"F5"){bail!("independent rational rank/ring mismatch");}
    let record=json!({"schema":1,"repository":"https://github.com/hipotures/adaptive-tensor-search",
        "format":fmt,"rank":rank,"ring":ring,"sha256":c.sha256,"discovered_utc":c.discovered_utc,
        "provenance":c.provenance,"verification":"Rust exact rational identity and RaD independent rational verifier"});
    core::atomic_write(&repo.join(&meta),&serde_json::to_vec_pretty(&record)?)?;
    staged.extend([rel.clone(),meta]);bounds.insert(fmt.clone(),rank);
    Ok(json!({"format":fmt,"rank":rank,"ring":ring,"status":"published","path":rel}))
}
fn push_verified(repo:&Path,paths:&[String])->Result<String>{
    let mut args=vec!["add","--"];args.extend(paths.iter().map(String::as_str));
    git(repo,&args)?;
    command(repo,"python3",&["tools/archive_workspace.py","audit","--staged-only"])?;
    git(repo,&["commit","-m","Record independently verified ATS characteristic-zero rank bounds"])?;
    let commit=git(repo,&["rev-parse","HEAD"])?.trim().to_owned();
    // Never force or rebase a stale decision: retain pending entries and re-evaluate on a fresh checkout.
    git(repo,&["push","origin","HEAD:refs/heads/main"])?;
    let head=git(repo,&["ls-remote","--exit-code","origin","refs/heads/main"])?;
    if head.split_whitespace().next()!=Some(commit.as_str()){
        git(repo,&["fetch","--depth=1","origin","main"])?;
        for p in paths{
            let expected=git(repo,&["rev-parse",&format!("HEAD:{p}")])?;
            let actual=git(repo,&["rev-parse",&format!("FETCH_HEAD:{p}")])?;
            if expected.trim()!=actual.trim(){bail!("remote publication verification failed for {p}");}
        }
    }
    Ok(commit)
}
pub fn flush(root:&Path)->Result<usize>{flush_to(root,None,false)}
pub fn flush_verbose(root:&Path)->Result<usize>{flush_to(root,None,true)}
/// Retain configuration without leaking local filesystem paths.
pub fn public_budget(mut budget:Value)->Value{
    if let Some(b)=budget.as_object_mut(){b.remove("extra_start");b.remove("signed_starts");b.remove("paired_data");b.remove("budget_data");b.remove("out");}
    budget
}
/// Recover completed, locally verified improvements without resuming the search.
pub fn import_run(root:&Path,requested:&Path)->Result<usize>{
    let run=if requested.is_dir(){fs::canonicalize(requested)?}else{
        let id=requested.to_str().context("invalid campaign ID")?;
        if !mv_protocol::valid_id(id){bail!("campaign path not found");}
        fs::canonicalize(root.join("work/runs").join(id))?
    };
    let campaign=run.file_name().and_then(|n|n.to_str()).filter(|id|mv_protocol::valid_id(id)).context("invalid campaign ID")?;
    let lock=fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(run.join("run.lock"))?;
    #[cfg(unix)]{use std::os::fd::AsRawFd;if unsafe{libc::flock(lock.as_raw_fd(),libc::LOCK_EX|libc::LOCK_NB)}!=0{bail!("campaign is active; import only completed trials");}}
    let m:Value=serde_json::from_slice(&fs::read(run.join("run.json"))?)?;
    if m["schema"]!=1{bail!("unsupported campaign schema");}
    let cases:Vec<core::Case>=serde_json::from_value(m["cases"].clone())?;
    let methods:Vec<crate::policy::Method>=serde_json::from_value(m["methods"].clone())?;
    let repeats=m["repeats"].as_u64().filter(|n|(1..=100).contains(n)).context("invalid repeat count")?;
    let seed=m["budget"]["seed"].as_u64().context("missing campaign seed")?;
    let mut completed=0;let mut eligible=0;let mut queued=0;
    for case in cases{
        if !mv_protocol::valid_id(&case.id){bail!("invalid case ID");}
        if format_parts(&case.format).is_none(){continue;}
        let seeds=crate::export::starts(&run,&m,&case)?;
        let hashes:Vec<_>=seeds.iter().map(digest).collect();
        for repeat in 0..repeats{
            for method in &methods{
                let trial=run.join(&case.id).join(format!("r{repeat:03}")).join(method.name());
                let result=trial.join("result.json");
                if !result.is_file(){continue;}
                let r:Value=serde_json::from_slice(&fs::read(&result)?)?;
                let number=|k:&str|r[k].as_u64().with_context(||format!("missing integer {k}"));
                let field=|k:&str|r[k].as_str().with_context(||format!("missing string {k}"));
                if serde_json::from_value::<core::Case>(r["case"].clone())?.ring!=case.ring||r["case"]["id"]!=case.id||r["case"]["format"]!=case.format||r["case"]["start_rank"]!=case.start_rank
                    ||r["case"]["target"]!=case.target||r["method"]!=method.name()||number("repeat")?!=repeat||number("seed")?!=seed.wrapping_add(repeat){
                    bail!("completed result does not match manifest: {}",result.display());
                }
                let attempt=field("attempt")?;
                if !attempt.starts_with("attempt-")||!mv_protocol::valid_id(attempt){bail!("invalid attempt ID");}
                let dir=trial.join(attempt);
                let start_hash=field("start_hash")?;
                crate::export::scheme(&dir.join("start.scheme.txt"),case.start_rank as u64,start_hash,&case.format,case.ring.engine())?;
                if hashes[0]!=start_hash{bail!("trial and pinned seed disagree");}
                let best=crate::export::scheme(&dir.join("best.scheme.txt"),number("best_rank")?,field("best_hash")?,&case.format,case.ring.engine())?;
                completed+=1;
                let naive=best.fmt.naive_rank();
                let bound=m["rank_references"][&case.format]["catalog_zt"].as_u64().unwrap_or(naive as u64);
                let provenance=json!({"source_revision":m["source_revision"],"campaign":campaign,"case":case.id,
                    "format":case.format,"policy":method.name(),"repeat":repeat,"seed":number("seed")?,
                    "start_rank":case.start_rank,"start_hash":start_hash,"trial_wall_s":r["wall_s"],"trial_kernel_s":r["kernel_s"],
                    "walker_state":r["diagnostics"]["walker_state"],"budget":public_budget(m["budget"].clone()),
                    "seed_hashes":hashes,"binary_sha256":m["binary_sha256"],
                    "recovered":true,"timestamp_source":"archive import time"});
                if best.ring==Ring::ZT && best.rank()<case.start_rank && best.rank()<naive && (best.rank() as u64)<bound {
                    eligible+=1;
                    if enqueue(root,&best,provenance.clone())?{queued+=1;}
                }
                for (_,lift) in crate::witnesses::winners(&dir,&best)? {
                    if lift.rank>=naive {continue;}
                    let mut prov=provenance.clone();
                    prov["lift_input_ring"]=json!(best.ring.name());
                    prov["original_lift_sha256"]=json!(lift.digest);
                    let fresh=match lift.witness {
                        crate::lifting::Witness::Ternary(z) if (lift.rank as u64)<bound => enqueue(root,&z,prov)?,
                        crate::lifting::Witness::Ternary(_) => continue,
                        crate::lifting::Witness::Rational(q) => enqueue_rational(root,&lift.source.context("missing lift input")?,&q,prov)?,
                    };
                    eligible+=1;
                    queued+=fresh as usize;
                }
            }
        }
    }
    println!("[catalog] imported {campaign}: {completed} completed trial(s), {eligible} eligible improvement(s), {queued} newly queued");
    Ok(queued)
}

/// Recover the best retained verified horizon per supported format.
pub fn import_paired(root:&Path,path:&Path)->Result<usize>{
    if fs::metadata(path)?.len()>128*1024*1024{bail!("paired dataset exceeds 128 MiB");}
    let raw=fs::read(path)?;
    let ds:crate::paired::Dataset=serde_json::from_slice(&raw)?;
    if ds.schema!=1{bail!("unsupported paired dataset schema");}
    let mut best=BTreeMap::new();
    for group in &ds.groups{
        if format_parts(&group.format).is_none(){continue;}
        let fmt=Format::parse(&group.format).map_err(anyhow::Error::msg)?;
        let input=crate::paired::checked(&group.input,fmt)?;
        if crate::paired::hash(&input)!=group.input_hash{bail!("paired input hash mismatch");}
        for rollout in &group.rollouts{
            for snapshot in &rollout.snapshots{
                let witness=crate::paired::checked(&snapshot.scheme,fmt)?;
                if witness.rank()!=snapshot.rank{bail!("paired snapshot rank mismatch");}
                if best.get(&group.format).is_none_or(|(_,_,s):&(&crate::paired::Group,&crate::paired::Rollout,&crate::paired::Snapshot)|snapshot.rank<s.rank){
                    best.insert(group.format.clone(),(group,rollout,snapshot));
                }
            }
        }
    }
    let mut queued=0;
    for (name,(group,rollout,snapshot)) in best{
        let fmt=Format::parse(&name).map_err(anyhow::Error::msg)?;
        let input=crate::paired::checked(&group.input,fmt)?;
        if crate::paired::hash(&input)!=group.input_hash{bail!("paired input hash mismatch");}
        let scheme=crate::paired::checked(&snapshot.scheme,fmt)?;
        if scheme.rank()!=snapshot.rank{bail!("paired snapshot rank mismatch");}
        if scheme.rank()>=Scheme::naive_in(fmt,Ring::ZT).rank(){continue;}
        let provenance=json!({"source_revision":ds.source_revision,"dataset_sha256":core::digest(&raw),
            "format":name,"policy":"collect-paired","group":group.index,"seed":group.seed,"arm":rollout.arm,
            "start_rank":input.rank(),"start_hash":group.input_hash,"quanta":snapshot.quanta,
            "rollout_wall_s":snapshot.wall_s,"rollout_kernel_s":snapshot.kernel_s,"budget":public_budget(json!(ds.config)),
            "recovered":true,"timestamp_source":"archive import time"});
        if enqueue(root,&scheme,provenance)?{queued+=1;}
    }
    println!("[catalog] imported paired dataset: {queued} newly queued candidate(s)");
    Ok(queued)
}

fn flush_to(root:&Path,test_remote:Option<&str>,verbose:bool)->Result<usize>{
    let q=queue_dir(root);
    let pending=q.join("pending");
    let rational_pending=q.join("pending-rational");
    if !pending.is_dir()&&!rational_pending.is_dir(){if verbose{println!("[catalog] queue empty; nothing to publish");}return Ok(0);}
    let lock=fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(q.join("publisher.lock"))?;
    #[cfg(unix)]{use std::os::fd::AsRawFd;if unsafe{libc::flock(lock.as_raw_fd(),libc::LOCK_EX|libc::LOCK_NB)}!=0{bail!("another ATS catalog publisher is active");}}
    let mut files=Vec::new();
    for dir in [&pending,&rational_pending] {
        if !dir.is_dir(){continue;}
        for entry in fs::read_dir(dir)? {
            let entry=entry?;
            let p=entry.path();
            if entry.file_type()?.is_file() && p.extension().and_then(|x|x.to_str())==Some("json"){
                files.push((dir==&rational_pending,p));
            }
        }
    }
    if files.is_empty(){if verbose{println!("[catalog] queue empty; nothing to publish");}return Ok(0);}
    let url=match test_remote{Some(url)=>url.to_owned(),None=>remote(root)?};
    let checkout=checkout(&q,&url)?;
    let repo=&checkout.0;
    let catalog:Value=serde_json::from_slice(&fs::read(repo.join(TOPIC).join("rank-catalog.json"))?)?;
    if !catalog["formats"].is_object(){bail!("invalid RaD rank catalog");}
    // Index only the sort keys and paths. Large rational coefficient arrays stay on disk.
    // Ternary records are independent of overall bounds, so consider them first.
    let mut order=Vec::new();
    for (rational,p) in files {
        let bytes=fs::read(&p)?;
        let key=if rational {
            let c:RationalCandidate=serde_json::from_slice(&bytes)?;
            let nonternary=fmm::f3lift::classify_rational(&c.terms)!=fmm::f3lift::RationalClass::Ternary;
            let nnz=c.terms.iter().flatten().flatten().filter(|&&(n,_)|n!=0).count();
            (nonternary,c.terms.len(),nnz,c.sha256)
        }else{
            let c:Candidate=serde_json::from_slice(&bytes)?;
            let s=Scheme::parse(&c.scheme).map_err(anyhow::Error::msg)?;
            (false,c.rank,crate::harvester::scheme_nnz(&s) as usize,c.sha256)
        };
        order.push((key,rational,p));
    }
    order.sort_unstable();
    let count=order.len();
    let mut staged=Vec::new();let mut bounds=BTreeMap::new();let mut receipts=Vec::new();
    for ((_,_,_,sha),rational,p) in order {
        let raw=fs::read(&p)?;
        let (c,s)=if rational {
            let c:RationalCandidate=serde_json::from_slice(&raw)?;
            if c.sha256!=sha{bail!("queue changed during publication");}
            let input=c.validate()?;
            if let Some(z)=crate::lifting::ternary_from_rational(&input,&c.terms)? {
                // Older F2 harvesters placed ternary reconstructions in the rational queue.
                (Candidate::new(&z,c.provenance)?,z)
            }else{
                let outcome=publish_rational(repo,&catalog,&c,&input,&mut staged,&mut bounds)?;
                receipts.push((p,json!({"candidate":sha,"format":input.fmt.to_string(),"rank":input.rank(),
                    "outcomes":[outcome],"checked_utc":telemetry::now()})));
                continue;
            }
        }else{
            let c:Candidate=serde_json::from_slice(&raw)?;
            if c.sha256!=sha{bail!("queue changed during publication");}
            let s=c.validate()?;
            (c,s)
        };
        let mut outcomes=vec![publish_one(repo,&catalog,&c,&s,&mut staged,&mut bounds)?];
        if let Some(t)=twin(&s)?{outcomes.push(publish_one(repo,&catalog,&c,&t,&mut staged,&mut bounds)?);}
        receipts.push((p,json!({"candidate":sha,"format":c.format,"rank":c.rank,"outcomes":outcomes,"checked_utc":telemetry::now()})));
    }
    let commit=if staged.is_empty(){None}else{Some(push_verified(repo,&staged)?)};
    for (p,mut record) in receipts{
        record["rad_commit"]=json!(commit);
        write_json(&q.join("done").join(p.file_name().context("missing queue filename")?),&record)?;
        fs::remove_file(p)?;
    }
    println!("[catalog] processed {} candidate(s), published {} witness(es), RaD commit={}",count,staged.len()/2,commit.as_deref().unwrap_or("none (no new bounds)"));
    Ok(staged.len()/2)
}
pub struct LivePublisher{stop:Option<Sender<()>>,worker:Option<thread::JoinHandle<()>>}
impl LivePublisher{
    pub fn enabled(root:&Path,enabled:bool)->Option<Self>{
        if !enabled{return None;}
        if std::env::var_os("A2_RUN_ID").is_some() {
            eprintln!("[catalog] offline A2 runner, retaining the durable queue for host publication");
            return None;
        }
        match Self::start(root){Ok(p)=>Some(p),Err(e)=>{eprintln!("[catalog] worker unavailable; candidates will remain queued: {e:#}");None}}
    }
    pub fn start(root:&Path)->Result<Self>{
        let root=root.to_path_buf();let (tx,rx)=mpsc::channel();
        let worker=thread::Builder::new().name("ats-catalog-publisher".into()).spawn(move||{
            let mut delay=30u64;
            loop{
                if let Err(e)=flush(&root){
                    eprintln!("[catalog] publication deferred; queue retained: {e:#}");
                    delay=(delay*2).min(600);
                }else{delay=30;}
                match rx.recv_timeout(Duration::from_secs(delay)){
                    Err(mpsc::RecvTimeoutError::Timeout)=>continue,
                    _=>{if let Err(e)=flush(&root){eprintln!("[catalog] final publication deferred; run ats publish-catalog: {e:#}");}break;}
                }
            }
        })?;
        Ok(Self{stop:Some(tx),worker:Some(worker)})
    }
}
impl Drop for LivePublisher{
    fn drop(&mut self){if let Some(tx)=self.stop.take(){let _=tx.send(());}if let Some(t)=self.worker.take(){if t.join().is_err(){eprintln!("[catalog] publisher panicked; pending queue retained");}}}
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn finite_witnesses_cannot_enter_characteristic_zero_catalog(){
        let root=std::env::temp_dir().join(telemetry::id());
        for ring in [Ring::F2,Ring::F3,Ring::F5]{
            let s=Scheme::naive_in(Format::parse("ww4").unwrap(),ring);
            assert!(Candidate::new(&s,json!({})).is_err());
            assert!(!enqueue(&root,&s,json!({})).unwrap());
        }
        assert!(!root.exists());
    }
    #[test]fn rational_queue_retains_source_ring_and_exact_coefficients(){
        let root=std::env::temp_dir().join(telemetry::id());
        let input=Scheme::naive_in(Format::parse("ww4").unwrap(),Ring::F3);
        let mut terms=fmm::f3lift::f3_support_lift_attempts(&input,1,false).rational.unwrap();
        // Gauge one exact factor by 2 and another by 1/2.
        for (num,_) in &mut terms[0][0]{*num*=2;}
        for (_,den) in &mut terms[0][2]{*den*=2;}
        assert!(enqueue_rational(&root,&input,&terms,json!({})).unwrap());
        assert!(!enqueue_rational(&root,&input,&terms,json!({})).unwrap());
        let pending=queue_dir(&root).join("pending-rational");
        let p=fs::read_dir(pending).unwrap().next().unwrap().unwrap().path();
        let candidate:RationalCandidate=serde_json::from_slice(&fs::read(p).unwrap()).unwrap();
        assert_eq!(candidate.validate().unwrap().ring,Ring::F3);
        assert!(!queue_dir(&root).join("pending").exists());
        terms[0][0][0].1=0;
        assert!(enqueue_rational(&root,&input,&terms,json!({})).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]fn catalog_threshold_and_filename(){
        let c=json!({"formats":{"ww":{"5":{"best_overall":{"rank":64,"ring":"Z[1/2]"},"best_zt":{"rank":65}}},"kk":{"5":{"best_overall":{"rank":45,"ring":"Z_T"},"best_zt":null}}}});
        assert_eq!(best_zt(&c,"ww5"),Some(65));assert_eq!(best_zt(&c,"kk5"),Some(45));assert_eq!(best_zt(&c,"uu4"),None);
        assert_eq!(named_rank("ww5_r64_ats123_zt.scheme.txt","ww5"),Some(64));
        assert_eq!(named_rank("ww5_r64_ats_bad_zt.scheme.txt","ww5"),None);
        assert_eq!(named_rank("ww5_r64_f2.scheme.txt","ww5"),None);
        assert_eq!(format_parts("ug4x8"),None);
    }
    #[test]fn local_git_publication_end_to_end(){
        let Some(fixture)=std::env::var_os("ATS_RAD_TEST_FIXTURE") else{return};
        let fixture=PathBuf::from(fixture);
        let root=std::env::temp_dir().join(format!("ats-catalog-e2e-{}",telemetry::id()));
        fs::create_dir_all(&root).unwrap();
        let _cleanup=Checkout(root.clone());
        let source=root.join("source");fs::create_dir(&source).unwrap();
        let bare=root.join("remote.git");
        git(&root,&["init","--bare","--initial-branch=main",bare.to_str().unwrap()]).unwrap();
        git(&source,&["init","--initial-branch=main"]).unwrap();
        for rel in [".gitignore","AGENTS.md","tools/archive_workspace.py","tools/text_evidence.py",
            "matrix-multiplication-flip-graph/.gitignore","matrix-multiplication-flip-graph/catalog/verify.py",
            "matrix-multiplication-flip-graph/code/build_scorecard.py"]{
            let dst=source.join(rel);fs::create_dir_all(dst.parent().unwrap()).unwrap();fs::copy(fixture.join(rel),dst).unwrap();
        }
        let catalog_path=source.join(TOPIC).join("rank-catalog.json");
        write_json(&catalog_path,&json!({"formats":{}})).unwrap();
        git(&source,&["add","--","."]).unwrap();
        git(&source,&["commit","-m","Test fixture only"]).unwrap();
        let url=format!("file://{}",bare.display());
        git(&source,&["remote","add","origin",&url]).unwrap();
        git(&source,&["push","origin","HEAD:refs/heads/main"]).unwrap();
        let seed=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/seeds/uu6_r50_zt.scheme.txt");
        let s=Scheme::parse(&fs::read_to_string(seed).unwrap()).unwrap();
        assert_eq!(s.rank(),50);
        enqueue(&root,&s,json!({"source_revision":"test-local-fixture","policy":"test","seed":1})).unwrap();
        assert_eq!(flush_to(&root,Some(&url),false).unwrap(),2);
        let head=git(&bare,&["rev-parse","refs/heads/main"]).unwrap();
        let names=git(&bare,&["ls-tree","-r","--name-only","refs/heads/main",IMPORT]).unwrap();
        assert!(names.lines().any(|p|p.contains("uu6_r50_ats")&&p.ends_with(".scheme.txt")));
        assert!(names.lines().any(|p|p.contains("ut6_r50_ats")&&p.ends_with(".scheme.txt")));
        assert_eq!(names.lines().count(),4);
        // Keep the generated catalog deliberately stale; force another examination
        // of the same candidate and require no additional commit.
        let q=queue_dir(&root);
        fs::remove_dir_all(q.join("done")).unwrap();
        enqueue(&root,&s,json!({"source_revision":"test-local-fixture","seed":2})).unwrap();
        assert_eq!(flush_to(&root,Some(&url),false).unwrap(),0);
        assert_eq!(git(&bare,&["rev-parse","refs/heads/main"]).unwrap(),head);
        assert_eq!(fs::read_dir(q.join("pending")).unwrap().count(),0);
    }
    #[test]fn recover_completed_campaign(){
        let root=std::env::temp_dir().join(format!("ats-catalog-import-{}",telemetry::id()));
        let _cleanup=Checkout(root.clone());
        let run=root.join("work/runs/ats-test");
        let fmt=Format::parse("uu6").unwrap();
        let start=Scheme::naive_in(fmt,Ring::ZT);
        let seed=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/seeds/uu6_r50_zt.scheme.txt");
        let best=Scheme::parse(&fs::read_to_string(seed).unwrap()).unwrap();
        assert!(best.rank()<start.rank());
        let case=json!({"id":"uu6-test","suite":"test","format":"uu6","seed":null,"start_rank":start.rank(),"target":50});
        write_json(&run.join("run.json"),&json!({"schema":1,"cases":[case],"methods":["static"],"repeats":1,"budget":{"seed":7,"publish_catalog":false,"paired_data":"/private/path"},"source_revision":"test"})).unwrap();
        let trial=run.join("uu6-test/r000/static");let dir=trial.join("attempt-test");
        for p in [run.join("inputs/uu6-test.scheme.txt"),dir.join("start.scheme.txt")]{core::atomic_write(&p,start.to_text("start","test").as_bytes()).unwrap();}
        core::atomic_write(&dir.join("best.scheme.txt"),best.to_text("best","test").as_bytes()).unwrap();
        let mut row=json!({"case":case,"method":"static","repeat":0,"seed":7,"attempt":"attempt-test",
            "best_rank":best.rank(),"best_hash":digest(&best),"start_hash":digest(&start)});
        write_json(&trial.join("result.json"),&row).unwrap();
        assert_eq!(import_run(&root,Path::new("ats-test")).unwrap(),1);
        assert_eq!(import_run(&root,&run).unwrap(),0);
        let p=queue_dir(&root).join("pending").join(format!("uu6-{}.json",digest(&best)));
        let v:Candidate=serde_json::from_slice(&fs::read(p).unwrap()).unwrap();
        assert!(v.validate().is_ok());assert!(v.provenance["budget"].get("paired_data").is_none());
        row["best_hash"]=json!("bad");write_json(&trial.join("result.json"),&row).unwrap();
        assert!(import_run(&root,&run).is_err());
    }
    #[test]fn exact_twins_and_durable_queue(){
        let root=std::env::temp_dir().join(format!("ats-catalog-test-{}",telemetry::id()));
        for name in ["uu6","ut6","ug7","gt7"]{
            let s=Scheme::naive_in(Format::parse(name).unwrap(),Ring::ZT);
            let t=twin(&s).unwrap().unwrap();
            assert_eq!(s,twin(&t).unwrap().unwrap());
            enqueue(&root,&s,json!({"source_revision":"test"})).unwrap();
            enqueue(&root,&s,json!({"source_revision":"test"})).unwrap();
        }
        let q=queue_dir(&root);
        let entries:Vec<_>=fs::read_dir(q.join("pending")).unwrap().collect();
        assert_eq!(entries.len(),4);
        for p in entries{let c:Candidate=serde_json::from_slice(&fs::read(p.unwrap().path()).unwrap()).unwrap();assert!(c.validate().is_ok());}
        fs::remove_dir_all(root).unwrap();
    }
}
