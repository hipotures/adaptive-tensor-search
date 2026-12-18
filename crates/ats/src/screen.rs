//! Native multi-format screening. One independent campaign per format/algorithm;
//! all dashboard slot ranges refer to the same frozen screening plan.
use anyhow::{bail,Context,Result};
use fmm::scheme::{Format,Scheme};
use std::{collections::BTreeSet,path::{Path,PathBuf}};
use crate::{Budget,core::{self,Case},paired,policy::Method,session};
#[derive(Clone)]
pub struct Job{pub case:Case,pub method:Method,pub budget:Budget}
pub fn jobs(formats:&str,algorithms:&str,repeats:u32,start_dir:Option<&Path>,target:Option<usize>,base:&Budget,catalog:Option<&[u8]>)->Result<Vec<Job>>{
    use clap::ValueEnum;
    if repeats==0||repeats>100{bail!("repeats must be in [1,100]");}
    if base.joint_mode!=paired::Mode::Off{bail!("screen selects joint mode through algorithms");}
    let mut modes=vec![];
    for name in algorithms.split(',').map(str::trim){
        let mode=match name{
            "random-joint"=>(Method::FrontierMl,paired::Mode::Random),
            "paired-ridge"=>(Method::FrontierMl,paired::Mode::Learned),
            _=>(Method::from_str(name,true).map_err(anyhow::Error::msg)?,paired::Mode::Off),
        };
        if modes.contains(&mode){bail!("duplicate algorithm {name}");}
        modes.push(mode);
    }
    if base.paired_data.is_some()&&!modes.iter().any(|(_,mode)|*mode==paired::Mode::Learned){bail!("paired-data requires paired-ridge");}
    let mut seen=BTreeSet::new();let mut result=vec![];
    for name in formats.split(',').map(str::trim){
        let fmt=Format::parse(name).map_err(anyhow::Error::msg)?;
        let name=fmt.to_string();if !seen.insert(name.clone()){bail!("duplicate format {name}");}
        let naive=Scheme::naive_in(fmt,base.ring.engine());
        let seed=start_dir.map(|dir|std::fs::canonicalize(dir.join(format!("{name}.scheme.txt")))).transpose()?;
        let initial=if let Some(p)=&seed{Scheme::parse(&std::fs::read_to_string(p)?).map_err(anyhow::Error::msg)?}else{naive.clone()};
        initial.verify().map_err(anyhow::Error::msg)?;
        if initial.fmt!=fmt||initial.ring!=base.ring.engine()||initial.rank()<2{bail!("invalid screen input {name}");}
        let target=match target { Some(rank)=>rank, None=>session::improvement_target(&name,base.ring,naive.rank(),initial.rank(),catalog)? };
        if target==0||target>=initial.rank(){bail!("target must be positive and below start rank for {name}");}
        let case=Case{ring:base.ring,id:"custom".into(),suite:"frontier".into(),format:name,seed,start_rank:initial.rank(),target};
        for &(method,joint) in &modes{
            let mut budget=base.clone();budget.joint_mode=joint;
            if joint!=paired::Mode::Learned{budget.paired_data=None;budget.paired_sha256=None;}
            budget.validate()?;
            result.push(Job{case:case.clone(),method,budget});
        }
    }
    if result.is_empty()||result.len().checked_mul(repeats as usize).is_none_or(|n|n>1_000_000){bail!("invalid screening size");}
    Ok(result)
}
#[cfg(feature="gpu")]
pub fn execute(root:&Path,mut jobs:Vec<Job>,repeats:u32,context:session::RunContext)->Result<()>{
    use serde_json::json;
    use std::{collections::BTreeMap,fs};
    let root=fs::canonicalize(root)?;
    let id=format!("screen-{}",crate::telemetry::id());
    let dir=root.join("work/screens").join(&id);fs::create_dir_all(&dir)?;
    // Freeze shared inputs before the first child starts. No future campaign
    // can silently enter the ML training set midway through this screen.
    let mut pinned=BTreeMap::<PathBuf,PathBuf>::new();
    for job in &mut jobs{
        if let Some(path)=&job.case.seed{
            if !pinned.contains_key(path){
                let dst=dir.join("inputs").join(format!("{}.scheme.txt",job.case.format));
                core::atomic_write(&dst,&fs::read(path)?)?;pinned.insert(path.clone(),dst);
            }
            job.case.seed=Some(pinned[path].clone());
        }
        for (path,limit,label) in [
            (&mut job.budget.paired_data,128*1024*1024u64,"paired-data"),
            (&mut job.budget.time_policy.budget_data,32*1024*1024u64,"budget-data")
        ]{
            if let Some(p)=path.as_ref(){
                if !pinned.contains_key(p){
                    if fs::metadata(p)?.len()>limit{bail!("{label} exceeds size limit");}
                    let dst=dir.join("inputs").join(format!("{label}.json"));
                    core::atomic_write(&dst,&fs::read(p)?)?;pinned.insert(p.clone(),dst);
                }
                *path=Some(pinned[p].clone());
            }
        }
    }
    if let Some(bytes)=&context.catalog{core::atomic_write(&dir.join("inputs/rank-catalog.json"),bytes)?;}
    let total=jobs.len()*repeats as usize;
    core::atomic_write(&dir.join("plan.json"),&serde_json::to_vec_pretty(&json!({"schema":1,"id":id,"total":total,"repeats":repeats,
        "session":context.session,"jobs":jobs.iter().map(|j|json!({"case":j.case,"method":j.method,"budget":j.budget})).collect::<Vec<_>>()}))?)?;
    println!("Screen plan: {} ({} trials)",dir.display(),total);
    for (i,job) in jobs.into_iter().enumerate(){
        let mut child=context.clone();child.plan=Some(session::Plan{id:id.clone(),total,offset:i*repeats as usize});
        println!("[screen] {}/{} · {} · {} · {}",i*repeats as usize+1,total,job.case.format,job.method.name(),job.budget.joint_mode.name());
        crate::runner::start(&root,vec![job.case],vec![job.method],repeats,None,job.budget,child)
            .with_context(||format!("screen {id}, child {} failed; completed child campaigns retained",i+1))?;
    }
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    use clap::Parser;
    #[test]fn plan_matrix(){
        let cli=crate::Cli::try_parse_from(["ats","screen","--formats","wt5,kt6","--algorithms","static-advanced,random-joint","--repeats","3","--walker-state","persistent"]).unwrap();
        let crate::Cmd::Screen{formats,algorithms,repeats,budget,..}=cli.cmd else{panic!()};
        let catalog=br#"{"head_commit":"test","formats":{"wt":{"5":{"naive":75,"best_zt":{"rank":41}}},"kt":{"6":{"naive":90,"best_zt":{"rank":53}}}}}"#;
        let jobs=jobs(&formats,&algorithms,repeats,None,None,&budget,Some(catalog)).unwrap();
        assert_eq!(jobs.len()*repeats as usize,12);
        assert_eq!(jobs[0].case.start_rank,75);
        assert_eq!(jobs[0].case.target,40);
        assert_eq!(jobs[1].budget.joint_mode,paired::Mode::Random);
        assert!(super::jobs("wt5,wt5","static",1,None,None,&budget,Some(catalog)).is_err());
    }
}
