//! Research session identity and pinned catalog references. No network or GPU.
use anyhow::{bail,Context,Result};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{fs,path::{Path,PathBuf}};
use crate::{core,telemetry};

#[derive(Clone,Debug,Default,clap::Args)]
pub struct Options{
    /// ID returned by session-new. Membership is opt-in.
    #[arg(long,global=true,requires="experiment")]
    session:Option<String>,
    /// Research experiment group within the session (reuse the same name).
    #[arg(long,global=true,requires="session")]
    experiment:Option<String>,
    /// Local immutable RaD catalog snapshot used as the historical reference.
    #[arg(long,global=true)]
    catalog_snapshot:Option<PathBuf>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
struct Identity{ id:String,title:String }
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
pub fn create(root:&Path,name:&str)->Result<String>{
    let id=format!("session-{}",telemetry::id());
    let identity=Identity{id:id.clone(),title:title(name)?.to_owned()};
    let p=path(root,&id)?;
    if p.exists(){bail!("session already exists");}
    core::atomic_write(&p,&serde_json::to_vec_pretty(&identity)?)?;
    Ok(id)
}
impl Options{
    pub fn resolve(&self,root:&Path)->Result<RunContext>{
        let session=match (&self.session,&self.experiment){
            (Some(id),Some(group))=>{
                let identity:Identity=serde_json::from_slice(&fs::read(path(root,id)?)?)?;
                if identity.id!=*id{bail!("session identity mismatch");}
                let name=title(&identity.title)?;let group=title(group)?;
                Some(json!({"id":id,"title":name,"group_id":format!("group-{}",&core::digest(group.as_bytes())[..32]),"group_title":group}))
            },
            (None,None)=>None,
            _=>bail!("--session and --experiment must be supplied together"),
        };
        let catalog=self.catalog_snapshot.as_ref().map(|p|->Result<Vec<u8>>{
            if fs::metadata(p)?.len()>4*1024*1024{bail!("catalog snapshot exceeds 4 MiB");}
            let raw=fs::read(p)?;
            let value:Value=serde_json::from_slice(&raw)?;
            if !value["formats"].is_object()||value["head_commit"].as_str().filter(|s|!s.is_empty()).is_none(){bail!("invalid RaD catalog snapshot");}
            Ok(raw)
        }).transpose()?;
        Ok(RunContext{session,catalog,plan:None})
    }
}
/// Reference values are supplied once, not refreshed during the experiment.
pub fn rank_reference(format:&str,naive:usize,catalog:Option<&[u8]>)->Result<Value>{
    let mut result=json!({"naive_rank":naive,"catalog_zt":null,"catalog_overall":null,"catalog_revision":null,"catalog_sha256":null});
    if let Some(bytes)=catalog{
        let v:Value=serde_json::from_slice(bytes)?;
        result["catalog_revision"]=json!(v["head_commit"].as_str().context("missing catalog revision")?);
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
            result["catalog_zt"]=rank("best_zt")?;result["catalog_overall"]=rank("best_overall")?;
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
    #[test]fn pinned_reference(){
        let bytes=br#"{"head_commit":"abc","formats":{"ww":{"5":{"naive":125,"best_zt":{"rank":64},"best_overall":{"rank":64}}}}}"#;
        let row=rank_reference("ww5",125,Some(bytes)).unwrap();
        assert_eq!(row["catalog_zt"],64);assert_eq!(row["catalog_revision"],"abc");
        assert!(rank_reference("ww5",124,Some(bytes)).is_err());
        assert!(rank_reference("ww5",125,None).unwrap()["catalog_zt"].is_null());
    }
    #[test]fn plan_slots_are_bounded(){
        let p=Plan{id:"plan-1".into(),total:60,offset:12};
        assert_eq!(p.row(3,5,2).unwrap()["offset"],15);
        assert!(p.row(47,2,0).is_err());assert!(p.row(0,1,2).is_err());
    }
    #[test]fn stable_groups_and_new_sessions(){
        let root=std::env::temp_dir().join(telemetry::id());fs::create_dir(&root).unwrap();
        let id=create(&root,"ML Engine Evaluation").unwrap();
        let opts=Options{session:Some(id.clone()),experiment:Some("Naive screening".into()),catalog_snapshot:None};
        let a=opts.resolve(&root).unwrap().session.unwrap();let b=opts.resolve(&root).unwrap().session.unwrap();
        assert_eq!(a,b);assert_ne!(id,create(&root,"ML Engine Evaluation").unwrap());
        fs::remove_dir_all(root).unwrap();
    }
}
