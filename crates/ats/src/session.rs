//! Research session identity and pinned catalog references.
use anyhow::{bail,Context,Result};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{fs,path::{Path,PathBuf}};
use crate::{core,telemetry};

#[derive(Clone,Debug,Default,clap::Args)]
pub struct Options{
    /// ID returned by session-new; benchmark and screen create a session if absent.
    #[arg(long,global=true,requires="experiment")]
    session:Option<String>,
    /// Research experiment group within the session (reuse the same name).
    #[arg(long,global=true,requires="session")]
    experiment:Option<String>,
    /// Local immutable rank catalog snapshot, including historical v1 catalogs.
    #[arg(long,global=true)]
    catalog_snapshot:Option<PathBuf>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
struct Identity{
    id:String,title:String,
    #[serde(default)] catalog:Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")] planned_trials:Option<u32>,
    #[serde(default)] open:bool,
}
#[derive(Clone,Debug,Default)]
pub struct RunContext{pub session:Option<Value>,pub catalog:Option<Vec<u8>>,pub plan:Option<Plan>}
/// A contiguous slot range in an immutable campaign plan. Offset is zero-based.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Plan{pub id:String,pub total:usize,pub offset:usize}
impl Plan{
    pub fn row(&self,first:usize,slots:usize,completed:usize)->Result<Value>{
        let offset=self.offset.checked_add(first).context("plan offset overflow")?;
        if !mv_protocol::valid_id(&self.id)||self.total==0||self.total>1_000_000||slots==0||completed>slots||
            offset.checked_add(slots).is_none_or(|end|end>self.total){bail!("invalid plan slot range");}
        Ok(json!({"plan_id":self.id,"total":self.total,"offset":offset,"slots":slots,"completed":completed}))
    }
}
fn title(s:&str)->Result<&str>{
    let s=s.trim();if s.is_empty()||s.len()>256{bail!("session/group title must contain 1–256 UTF-8 bytes");}Ok(s)
}
fn path(root:&Path,id:&str)->Result<PathBuf>{
    if !mv_protocol::valid_id(id)||!id.starts_with("session-"){bail!("invalid session ID");}
    Ok(root.join("work/sessions").join(format!("{id}.json")))
}
fn create(root:&Path,name:&str,catalog:Vec<u8>,planned_trials:Option<u32>)->Result<String>{
    if planned_trials.is_some_and(|n|!(1..=1_000_000).contains(&n)){bail!("planned trials must be in [1, 1000000]");}
    let id=format!("session-{}",telemetry::id());
    let identity=Identity{id:id.clone(),title:title(name)?.to_owned(),catalog:Some(String::from_utf8(catalog)?),planned_trials,open:planned_trials.is_none()};
    let p=path(root,&id)?;
    if p.exists(){bail!("session already exists");}
    core::atomic_write(&p,&serde_json::to_vec_pretty(&identity)?)?;
    Ok(id)
}
fn membership(id:&str,name:&str,group:&str,planned_trials:Option<u32>)->Result<Value>{
    let name=title(name)?;let group=title(group)?;
    let mut session=json!({"id":id,"title":name,"group_id":format!("group-{}",&core::digest(group.as_bytes())[..32]),"group_title":group});
    if let Some(total)=planned_trials{
        if !(1..=1_000_000).contains(&total){bail!("invalid session planned trials");}
        session["planned_trials"]=json!(total);
    }
    Ok(session)
}
pub fn trial_count(cases:usize,policies:usize,repeats:u32)->Result<u32>{
    let total=cases.checked_mul(policies).and_then(|n|n.checked_mul(repeats as usize)).context("trial count overflow")?;
    if !(1..=1_000_000).contains(&total){bail!("trial count must be in [1, 1000000]");}
    Ok(total as u32)
}
impl RunContext{
    pub fn ensure_plan(mut self,root:&Path,name:&str,total:u32)->Result<Self>{
        if !(1..=1_000_000).contains(&total){bail!("invalid session planned trials");}
        if let Some(session)=&mut self.session{
            let id=session["id"].as_str().context("missing session ID")?;
            let p=path(root,id)?;
            let lock=fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(p.with_extension("lock"))?;
            lock.lock()?;
            let mut identity:Identity=serde_json::from_slice(&fs::read(&p)?)?;
            if identity.id!=id{bail!("session identity mismatch");}
            // A legacy session can acquire a plan before a new campaign. An
            // explicitly open session remains open for later independent work.
            if identity.planned_trials.is_none()&&!identity.open{
                identity.planned_trials=Some(total);
                core::atomic_write(&p,&serde_json::to_vec_pretty(&identity)?)?;
            }
            *session=membership(id,&identity.title,session["group_title"].as_str().context("missing group title")?,identity.planned_trials)?;
        }else{
            let catalog=self.catalog.clone().context("missing pinned catalog")?;
            let id=create(root,name,catalog,Some(total))?;
            self.session=Some(membership(&id,name,name,Some(total))?);
            println!("Research session: {id} ({total} planned trials)");
        }
        Ok(self)
    }
}
fn catalog_revision(value:&Value)->Result<&str>{
    if !value["formats"].is_object(){bail!("invalid rank catalog formats");}
    // Historical v1 snapshots sometimes omitted schema_version. Never let a
    // legacy head_commit mask a missing or malformed v2 content identifier.
    if value.get("catalog_id").is_some() || value["schema_version"]==2 {
        return value["catalog_id"].as_str().filter(|id|id.strip_prefix("sha256:").is_some_and(|s|
            s.len()==64 && s.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b))))
            .context("invalid catalog_id");
    }
    value["head_commit"].as_str().filter(|s|!s.trim().is_empty()).context("missing catalog revision")
}
fn validate_catalog(raw:Vec<u8>)->Result<Vec<u8>>{
    if raw.len()>4*1024*1024{bail!("catalog snapshot exceeds 4 MiB");}
    let value:Value=serde_json::from_slice(&raw)?;
    catalog_revision(&value)?;
    Ok(raw)
}
impl Options{
    fn snapshot(&self,root:&Path)->Result<Vec<u8>>{
        let raw=if let Some(p)=&self.catalog_snapshot{
            if fs::metadata(p)?.len()>4*1024*1024{bail!("catalog snapshot exceeds 4 MiB");}
            fs::read(p)?
        }else{crate::catalog::snapshot(root).context("fetch Machina Visualis rank catalog; use --catalog-snapshot for offline runs")?};
        validate_catalog(raw)
    }
    pub fn create(&self,root:&Path,name:&str,planned_trials:Option<u32>)->Result<String>{
        create(root,name,self.snapshot(root)?,planned_trials)
    }
    pub fn resolve(&self,root:&Path)->Result<RunContext>{
        let mut catalog=None;
        let session=match (&self.session,&self.experiment){
            (Some(id),Some(group))=>{
                let p=path(root,id)?;
                let lock=fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(p.with_extension("lock"))?;
                lock.lock()?;
                let mut identity:Identity=serde_json::from_slice(&fs::read(&p)?)?;
                if identity.id!=*id{bail!("session identity mismatch");}
                let pinned=if let Some(raw)=&identity.catalog{
                    let pinned=validate_catalog(raw.as_bytes().to_vec())?;
                    if self.catalog_snapshot.is_some() && self.snapshot(root)?!=pinned{bail!("catalog snapshot differs from the pinned session catalog");}
                    pinned
                }else{
                    let pinned=self.snapshot(root)?;
                    identity.catalog=Some(String::from_utf8(pinned.clone())?);
                    core::atomic_write(&p,&serde_json::to_vec_pretty(&identity)?)?;
                    pinned
                };
                catalog=Some(pinned);
                Some(membership(id,&identity.title,group,identity.planned_trials)?)
            },
            (None,None)=>None,
            _=>bail!("--session and --experiment must be supplied together"),
        };
        if catalog.is_none(){catalog=Some(self.snapshot(root)?);}
        Ok(RunContext{session,catalog,plan:None})
    }
}
pub fn improvement_target(format:&str,ring:core::SearchRing,naive:usize,start:usize,catalog:Option<&[u8]>)->Result<usize>{
    if start<2{bail!("target requires start rank of at least two");}
    let reference=rank_reference(format,ring,naive,catalog)?;
    let record=reference["catalog_ring_rank"].as_u64().with_context(||format!("no catalog {} rank for {format}; specify an explicit target",ring.name()))? as usize;
    Ok(record.saturating_sub(1).min(start-1).max(1))
}
/// Reference values are supplied once, not refreshed during the experiment.
pub fn rank_reference(format:&str,ring:core::SearchRing,naive:usize,catalog:Option<&[u8]>)->Result<Value>{
    let mut result=json!({"ring":ring.name(),"catalog_ring_rank":null,"naive_rank":naive,"catalog_zt":null,"catalog_overall":null,"catalog_revision":null,"catalog_sha256":null});
    if let Some(bytes)=catalog{
        let v:Value=serde_json::from_slice(bytes)?;
        result["catalog_revision"]=json!(catalog_revision(&v)?);
        result["catalog_sha256"]=json!(core::digest(bytes));
        let op=format.chars().take_while(|c|c.is_ascii_alphabetic()).collect::<String>();
        let n=format.strip_prefix(&op).unwrap_or("");
        let cell=&v["formats"][&op][n];
        if !cell.is_null(){
            if cell["naive"].as_u64()!=Some(naive as u64){bail!("catalog naive rank mismatch for {format}");}
            let rank=|key:&str|->Result<Value>{
                if cell[key].is_null(){return Ok(Value::Null);}
                let rank=cell[key]["rank"].as_u64().filter(|r|*r>0&&*r<=naive as u64).context("invalid catalog rank")?;
                Ok(json!(rank))
            };
            if ring==core::SearchRing::Zt {
                if cell["best_zt"]["ring"].as_str().is_none_or(|r|r=="Z_T"){
                    result["catalog_zt"]=rank("best_zt")?;
                }
                if !matches!(cell["best_overall"]["ring"].as_str(),Some("F2"|"F3"|"F5")){
                    result["catalog_overall"]=rank("best_overall")?;
                }
                result["catalog_ring_rank"]=result["catalog_zt"].clone();
            } else {
                // Finite-field records require explicit ring metadata.
                let key=format!("best_{}",ring.name().to_ascii_lowercase());
                if cell[&key]["ring"]==ring.name(){result["catalog_ring_rank"]=rank(&key)?;}
                if cell["best_overall"]["ring"]==ring.name(){
                    let overall=rank("best_overall")?;
                    if result["catalog_ring_rank"].is_null()||overall.as_u64()<result["catalog_ring_rank"].as_u64(){result["catalog_ring_rank"]=overall;}
                }
            }
            if let (Some(a),Some(b))=(result["catalog_overall"].as_u64(),result["catalog_zt"].as_u64()){
                if a>b{bail!("catalog overall rank exceeds ZT rank");}
            }
        }
    }
    Ok(result)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn content_revision_and_snapshot_digest_are_distinct(){
        let id=format!("sha256:{}","ab".repeat(32));
        let mut v=json!({"schema_version":2,"catalog_id":id,"formats":{"uu":{"6":{"naive":56,
            "best_zt":{"rank":49,"ring":"Z_T"}}}}});
        let bytes=serde_json::to_vec_pretty(&v).unwrap();
        assert_eq!(validate_catalog(bytes.clone()).unwrap(),bytes);
        let row=rank_reference("uu6",core::SearchRing::Zt,56,Some(&bytes)).unwrap();
        assert_eq!(row["catalog_revision"],id);
        assert_eq!(row["catalog_sha256"],core::digest(&bytes));
        assert_eq!(improvement_target("uu6",core::SearchRing::Zt,56,56,Some(&bytes)).unwrap(),48);
        v["head_commit"]=json!("legacy");
        assert_eq!(catalog_revision(&v).unwrap(),id);
        for invalid in [json!("sha256:abc"),json!("a".repeat(64)),json!(format!("sha256:{}","g".repeat(64))),Value::Null]{
            v["catalog_id"]=invalid;
            assert!(validate_catalog(serde_json::to_vec(&v).unwrap()).is_err());
        }
        v.as_object_mut().unwrap().remove("catalog_id");
        assert!(catalog_revision(&v).is_err());
    }
    #[test]fn pinned_reference(){
        let bytes=br#"{"head_commit":"abc","formats":{"ww":{"5":{"naive":125,"best_zt":{"rank":64},"best_overall":{"rank":64}}}}}"#;
        let row=rank_reference("ww5",core::SearchRing::Zt,125,Some(bytes)).unwrap();
        assert_eq!(row["catalog_zt"],64);assert_eq!(row["catalog_revision"],"abc");
        assert_eq!(improvement_target("ww5",core::SearchRing::Zt,125,125,Some(bytes)).unwrap(),63);
        assert_eq!(improvement_target("ww5",core::SearchRing::Zt,125,60,Some(bytes)).unwrap(),59);
        assert!(improvement_target("ww5",core::SearchRing::Zt,125,125,None).is_err());
        assert!(rank_reference("ww5",core::SearchRing::Zt,124,Some(bytes)).is_err());
        assert!(rank_reference("ww5",core::SearchRing::Zt,125,None).unwrap()["catalog_zt"].is_null());
    }
    #[test]fn finite_field_references_are_isolated(){
        let bytes=br#"{"head_commit":"abc","formats":{"ww":{"5":{"naive":125,"best_zt":{"rank":64,"ring":"Z_T"},"best_overall":{"rank":60,"ring":"F2"},"best_f3":{"rank":61,"ring":"F3"},"best_f5":{"rank":62,"ring":"F5"}}}}}"#;
        for (ring,rank) in [(core::SearchRing::Zt,64),(core::SearchRing::F2,60),(core::SearchRing::F3,61),(core::SearchRing::F5,62)]{
            let row=rank_reference("ww5",ring,125,Some(bytes)).unwrap();
            assert_eq!(row["catalog_ring_rank"],rank);
            assert_eq!(improvement_target("ww5",ring,125,125,Some(bytes)).unwrap(),rank-1);
            if ring!=core::SearchRing::Zt{assert!(row["catalog_zt"].is_null());}
        }
        let bytes=br#"{"head_commit":"abc","formats":{"ww":{"5":{"naive":125,"best_zt":{"rank":64},"best_overall":{"rank":63,"ring":"Q"}}}}}"#;
        for ring in [core::SearchRing::F2,core::SearchRing::F3,core::SearchRing::F5]{
            assert!(improvement_target("ww5",ring,125,125,Some(bytes)).is_err());
        }
    }
    #[test]fn plan_slots_are_bounded(){
        let p=Plan{id:"plan-1".into(),total:60,offset:12};
        assert_eq!(p.row(3,5,2).unwrap()["offset"],15);
        assert!(p.row(47,2,0).is_err());assert!(p.row(0,1,2).is_err());
    }
    #[test]fn stable_groups_and_new_sessions(){
        let root=std::env::temp_dir().join(telemetry::id());fs::create_dir(&root).unwrap();
        let bytes=br#"{"head_commit":"abc","formats":{}}"#.to_vec();
        let id=create(&root,"ML Engine Evaluation",bytes.clone(),Some(24)).unwrap();
        let opts=Options{session:Some(id.clone()),experiment:Some("Naive screening".into()),catalog_snapshot:None};
        let a=opts.resolve(&root).unwrap().session.unwrap();let b=opts.resolve(&root).unwrap().session.unwrap();
        assert_eq!(a,b);assert_eq!(a["planned_trials"],24);
        assert_ne!(id,create(&root,"ML Engine Evaluation",bytes.clone(),Some(1)).unwrap());
        assert_eq!(opts.resolve(&root).unwrap().catalog,Some(bytes.clone()));
        let file=path(&root,&id).unwrap();
        let mut legacy:Value=serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        assert_eq!(legacy["planned_trials"],24);
        legacy.as_object_mut().unwrap().remove("planned_trials");
        core::atomic_write(&file,&serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert!(opts.resolve(&root).unwrap().session.unwrap().get("planned_trials").is_none());
        let inferred=opts.resolve(&root).unwrap().ensure_plan(&root,"Benchmark",trial_count(4,3,2).unwrap()).unwrap();
        assert_eq!(inferred.session.unwrap()["planned_trials"],24);
        assert_eq!(opts.resolve(&root).unwrap().ensure_plan(&root,"Benchmark",12).unwrap().session.unwrap()["planned_trials"],24);
        let automatic=RunContext{catalog:Some(bytes.clone()),..Default::default()}.ensure_plan(&root,"Screen",trial_count(4,3,2).unwrap()).unwrap();
        assert_eq!(automatic.session.unwrap()["planned_trials"],24);
        let open=create(&root,"Open session",bytes,None).unwrap();
        let open_opts=Options{session:Some(open),experiment:Some("Screen".into()),catalog_snapshot:None};
        assert!(open_opts.resolve(&root).unwrap().ensure_plan(&root,"Screen",24).unwrap().session.unwrap().get("planned_trials").is_none());
        assert!(trial_count(usize::MAX,2,2).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
