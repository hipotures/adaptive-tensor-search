//! Trial-wide time control, independent of GPU arm scheduling.
use anyhow::{bail,Context,Result};
use ats_ml::{LogisticL2Classifier,roc_auc_score};
use fmm::scheme::Format;
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::BTreeSet,fs,path::{Path,PathBuf}};
use crate::{core,paired,policy::Method,Budget};

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,clap::ValueEnum,Serialize,Deserialize)]
#[serde(rename_all="kebab-case")]
pub enum Mode{#[default] Fixed,Plateau,Adaptive}
impl Mode{pub fn name(self)->&'static str{match self{Self::Fixed=>"fixed",Self::Plateau=>"plateau",Self::Adaptive=>"adaptive"}}}
fn stagnation()->f64{300.0}
fn interval()->f64{30.0}
fn threshold()->f64{0.25}
#[derive(Clone,Debug,clap::Args,Serialize,Deserialize)]
pub struct Options{
    /// Trial stopping rule; seconds remains the guaranteed minimum in non-fixed modes.
    #[arg(long,value_enum,default_value="fixed")]
    #[serde(default)]
    pub budget_mode:Mode,
    /// Maximum seconds since the last exact global rank reduction, after the minimum.
    #[arg(long,default_value_t=300.0)]
    #[serde(default="stagnation")]
    pub stagnation_limit:f64,
    #[arg(long,default_value_t=30.0)]
    #[serde(default="interval")]
    pub budget_check_interval:f64,
    /// Optional total wall-time cap, never below the guaranteed minimum.
    #[arg(long)]
    #[serde(default)]
    pub max_seconds:Option<f64>,
    #[arg(long,default_value_t=0.25)]
    #[serde(default="threshold")]
    pub budget_min_probability:f64,
    /// Frozen trajectory dataset from prepare-budget-data (optional).
    #[arg(long)]
    #[serde(default)]
    pub budget_data:Option<PathBuf>,
    #[arg(skip)]
    #[serde(default)]
    pub budget_data_sha256:Option<String>,
}
impl Options{
    pub fn validate(&self,min:f64)->Result<()>{
        if !self.stagnation_limit.is_finite()||self.stagnation_limit<1.0||
            !self.budget_check_interval.is_finite()||!(5.0..=120.0).contains(&self.budget_check_interval)||
            !self.budget_min_probability.is_finite()||!(0.0..=1.0).contains(&self.budget_min_probability){
            bail!("invalid stagnation, check interval or probability");
        }
        if self.max_seconds.is_some_and(|x|!x.is_finite()||x<min){bail!("max-seconds must be finite and at least seconds");}
        if self.budget_mode==Mode::Fixed&&self.max_seconds.is_some(){bail!("max-seconds requires plateau/adaptive mode");}
        if self.budget_mode!=Mode::Adaptive&&self.budget_data.is_some(){bail!("budget-data requires adaptive mode");}
        Ok(())
    }
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Gain{pub wall_s:f64,pub rank:usize}
#[derive(Clone,Debug,Serialize,Deserialize)]
struct Trace{
    id:String,format:String,settings:Value,revision:String,
    start_rank:usize,best_rank:usize,followup_s:f64,gains:Vec<Gain>,
}
#[derive(Serialize,Deserialize)]
struct Dataset{schema:u32,traces:Vec<Trace>}
const MAX_BYTES:u64=32*1024*1024;
fn read_bounded(p:&Path)->Result<Vec<u8>>{
    if fs::metadata(p)?.len()>MAX_BYTES{bail!("budget dataset exceeds 32 MiB");}
    Ok(fs::read(p)?)
}
fn settings(b:&Budget,m:Method)->Value{
    let mut value=json!({"method":m,"joint":b.joint_mode,"paired":b.paired_sha256,
        "walker_state":b.walker_state,"walkers":b.walkers,"quantum":b.quantum,"launch_steps":b.launch_steps,
        "reward":b.reward,"static_flags":b.static_flags,"migration_gap":b.migration_gap,
        "dwell_mode":b.dwell_mode,"min_dwell_quanta":b.min_dwell_quanta,"max_arms":b.max_arms});
    if let Some(slack)=b.static_slack{value["static_slack"]=json!(slack);}
    if let Some(plateau)=b.static_plateau{value["static_plateau"]=json!(plateau);}
    value
}
fn valid_trace(t:&Trace)->Result<()>{
    Format::parse(&t.format).map_err(anyhow::Error::msg)?;
    if t.start_rank==0||t.best_rank==0||t.best_rank>t.start_rank||!t.followup_s.is_finite()||t.followup_s<0.0||
        t.id.is_empty()||t.revision.is_empty()||!t.settings.is_object(){bail!("invalid budget trace");}
    let mut prev=0.0;let mut rank=t.start_rank;
    for g in &t.gains{
        if !g.wall_s.is_finite()||g.wall_s<prev||g.rank==0||g.rank>=rank{bail!("invalid gain sequence");}
        prev=g.wall_s;rank=g.rank;
    }
    if rank!=t.best_rank{bail!("gain sequence does not match final rank");}
    Ok(())
}
/// Collect completed fixed-budget trials only. Verify endpoint witnesses and
/// rank event consistency. Later gains are retained for evidence but never used
/// as labels outside the nominal observation budget.
pub fn prepare(runs:&[PathBuf],out:&Path)->Result<()>{
    if out.exists(){bail!("budget dataset already exists");}
    let mut ds=Dataset{schema:1,traces:vec![]};let mut ids=BTreeSet::new();
    for run in runs{
        let manifest:Value=serde_json::from_slice(&fs::read(run.join("run.json"))?)?;
        let b:Budget=serde_json::from_value(manifest["budget"].clone())?;
        if b.ring!=core::SearchRing::Zt{bail!("budget training currently requires ZT");}
        if b.time_policy.budget_mode!=Mode::Fixed{bail!("training source must use fixed budget");}
        // Warm-history policies are not a matched cold-start reference.
        if !manifest["history"].is_null(){bail!("budget training excludes warm-history runs");}
        let revision=manifest["source_revision"].as_str().context("missing source revision")?;
        let rows:Vec<Value>=serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
        for row in rows{
            let cid=row["case"]["id"].as_str().context("missing case")?;
            let method:Method=serde_json::from_value(row["method"].clone())?;
            let repeat=row["repeat"].as_u64().context("missing repeat")?;
            let attempt=row["attempt"].as_str().context("missing attempt")?;
            if !mv_protocol::valid_id(cid)||!mv_protocol::valid_id(attempt)||!attempt.starts_with("attempt-"){bail!("invalid trial path");}
            let dir=run.join(cid).join(format!("r{repeat:03}")).join(method.name()).join(attempt);
            let format=row["case"]["format"].as_str().context("missing format")?;
            let sr=row["case"]["start_rank"].as_u64().context("missing start rank")?;
            let br=row["best_rank"].as_u64().context("missing best rank")?;
            let sh=row["start_hash"].as_str().context("missing start hash")?;
            let bh=row["best_hash"].as_str().context("missing best hash")?;
            crate::export::scheme(&dir.join("start.scheme.txt"),sr,sh,format,fmm::scheme::Ring::ZT)?;
            crate::export::scheme(&dir.join("best.scheme.txt"),br,bh,format,fmm::scheme::Ring::ZT)?;
            let bytes=read_bounded(&dir.join("improvements.jsonl"))?;
            let gains:Vec<Gain>=std::str::from_utf8(&bytes)?.lines().map(serde_json::from_str).collect::<std::result::Result<_,_>>()?;
            let wall=row["wall_s"].as_f64().context("missing wall time")?;
            if !wall.is_finite()||wall<0.0||gains.last().is_some_and(|g|g.wall_s>wall){bail!("invalid trajectory wall time");}
            let id=core::digest(&serde_json::to_vec(&json!([format,sh,bh,row["seed"],settings(&b,method),core::digest(&bytes),b.seconds,wall]))?);
            let trace=Trace{id:id.clone(),format:format.into(),settings:settings(&b,method),revision:revision.into(),
                start_rank:sr as usize,best_rank:br as usize,followup_s:wall.min(b.seconds),gains};
            valid_trace(&trace)?;
            if ids.insert(id){ds.traces.push(trace);}
        }
    }
    if ds.traces.is_empty(){bail!("no completed fixed-budget trajectories");}
    let bytes=serde_json::to_vec(&ds)?;
    if bytes.len() as u64>MAX_BYTES{bail!("budget dataset exceeds 32 MiB");}
    core::atomic_write(out,&bytes)?;
    println!("Prepared {} trajectories; sha256={}",ds.traces.len(),core::digest(&bytes));
    Ok(())
}
pub fn pin(b:&mut Budget,run:&Path)->Result<()>{
    if let Some(p)=&b.time_policy.budget_data{
        let raw=read_bounded(p)?;
        let ds:Dataset=serde_json::from_slice(&raw)?;
        validate_dataset(&ds)?;
        let pinned=run.join("inputs/budget-data.json");
        core::atomic_write(&pinned,&raw)?;
        b.time_policy.budget_data_sha256=Some(core::digest(&raw));
        b.time_policy.budget_data=Some(pinned);
    }
    Ok(())
}
fn validate_dataset(ds:&Dataset)->Result<()>{
    if ds.schema!=1||ds.traces.is_empty(){bail!("invalid budget dataset schema or empty dataset");}
    let mut ids=BTreeSet::new();
    for t in &ds.traces{valid_trace(t)?;if !ids.insert(&t.id){bail!("duplicate trajectory");}}
    Ok(())
}
fn rank_at(start:usize,gains:&[Gain],t:f64)->usize{
    let i=gains.partition_point(|g|g.wall_s<=t);if i==0{start}else{gains[i-1].rank}
}
fn last_at(gains:&[Gain],t:f64)->f64{
    let i=gains.partition_point(|g|g.wall_s<=t);if i==0{0.0}else{gains[i-1].wall_s}
}
fn features(start:usize,gains:&[Gain],now:f64)->Vec<f64>{
    let rank=rank_at(start,gains,now);
    let recent=rank_at(start,gains,(now-30.0).max(0.0)).saturating_sub(rank);
    let older=rank_at(start,gains,(now-60.0).max(0.0)).saturating_sub(rank_at(start,gains,(now-30.0).max(0.0)));
    vec![(start as f64).ln_1p(),rank as f64/start as f64,now.ln_1p(),
        (now-last_at(gains,now)).max(0.0).ln_1p(),(recent as f64).ln_1p(),(older as f64).ln_1p()]
}
struct Sample{family:String,x:Vec<f64>,y:f64}
fn samples(t:&Trace,min:f64,h:f64)->Vec<Sample>{
    let mut rows=vec![];let mut at=min;
    while at+h<=t.followup_s&&rows.len()<10000{
        let y=if rank_at(t.start_rank,&t.gains,at+h)<rank_at(t.start_rank,&t.gains,at){1.0}else{0.0};
        rows.push(Sample{family:paired::family(&t.format),x:features(t.start_rank,&t.gains,at),y});
        at+=h;
    }
    rows
}
fn diversity(rows:&[&Sample],n:usize)->bool{
    let pos=rows.iter().filter(|s|s.y==1.0).count();pos>=n&&rows.len()-pos>=n
}
fn fit(rows:&[&Sample])->LogisticL2Classifier{
    let x=rows.iter().map(|s|s.x.as_slice()).collect::<Vec<_>>();
    let y=rows.iter().map(|s|s.y).collect::<Vec<_>>();
    LogisticL2Classifier::fit(&x,&y,10.0)
}
fn train(rows:&[Sample])->(Option<LogisticL2Classifier>,Value){
    let families:BTreeSet<_>=rows.iter().map(|s|s.family.as_str()).collect();
    let mut diagnostics=json!({"families":families.len(),"samples":rows.len(),"accepted":false});
    if families.len()<3||rows.len()>100000{return (None,diagnostics);}
    let mut y=vec![];let mut p=vec![];let mut baseline=vec![];
    for family in families{
        let tx=rows.iter().filter(|s|s.family!=family).collect::<Vec<_>>();
        let vx=rows.iter().filter(|s|s.family==family).collect::<Vec<_>>();
        if !diversity(&tx,8)||vx.is_empty(){return (None,diagnostics);}
        let model=fit(&tx);let prior=tx.iter().map(|s|s.y).sum::<f64>()/tx.len() as f64;
        for s in vx{y.push(s.y);p.push(model.predict_proba_one(&s.x));baseline.push(prior);}
    }
    let brier=|pred:&[f64]|y.iter().zip(pred).map(|(a,b)|(a-b).powi(2)).sum::<f64>()/y.len() as f64;
    let auc=roc_auc_score(&y,&p);let br=brier(&p);let base=brier(&baseline);
    let accept=auc>=0.65&&br<base;
    diagnostics["auc"]=json!(auc);diagnostics["brier"]=json!(br);diagnostics["baseline_brier"]=json!(base);diagnostics["accepted"]=json!(accept);
    (accept.then(||fit(&rows.iter().collect::<Vec<_>>())),diagnostics)
}

pub struct Controller{
    opt:Options,min:f64,next:f64,model:Option<LogisticL2Classifier>,support:Option<(f64,f64)>,
    pub validation:Value,pub train_ms:f64,pub probability:Option<f64>,pub reason:&'static str,pub checks:u64,
}
impl Controller{
    pub fn new(b:&Budget,m:Method,format:&str)->Result<Self>{
        let t=std::time::Instant::now();
        let opt=b.time_policy.clone();let mut model=None;let mut support=None;
        let mut validation=json!({"accepted":false,"reason":"no training dataset"});
        if let Some(path)=&opt.budget_data{
            let bytes=read_bounded(path)?;let digest=core::digest(&bytes);
            if opt.budget_data_sha256.as_deref()!=Some(digest.as_str()){bail!("budget dataset digest mismatch");}
            let ds:Dataset=serde_json::from_slice(&bytes)?;validate_dataset(&ds)?;
            let family=paired::family(format);let key=settings(b,m);let mut rows=vec![];
            for trace in ds.traces.iter().filter(|t|paired::family(&t.format)!=family&&t.settings==key){
                rows.extend(samples(trace,b.seconds,opt.budget_check_interval));
                if rows.len()>100000{bail!("too many budget training samples");}
            }
            if !rows.is_empty(){support=Some((rows.iter().map(|s|s.x[2]).fold(0.0,f64::max),rows.iter().map(|s|s.x[3]).fold(0.0,f64::max)));}
            (model,validation)=train(&rows);
            validation["dataset_sha256"]=json!(digest);validation["excluded_family"]=json!(family);
            validation["training_trace_count"]=json!(ds.traces.iter().filter(|t|paired::family(&t.format)!=family&&t.settings==key).count());
            validation["training_revisions"]=json!(ds.traces.iter().filter(|t|paired::family(&t.format)!=family&&t.settings==key).map(|t|&t.revision).collect::<BTreeSet<_>>());
        }
        Ok(Self{opt,min:b.seconds,next:b.seconds,model,support,validation,train_ms:t.elapsed().as_secs_f64()*1000.0,
            probability:None,reason:"minimum",checks:0})
    }
    fn hard(&self,last:f64)->f64{
        if self.opt.budget_mode==Mode::Fixed{return self.min;}
        (last+self.opt.stagnation_limit).max(self.min).min(self.opt.max_seconds.unwrap_or(f64::INFINITY))
    }
    pub fn deadline(&self,last:f64)->f64{
        let hard=self.hard(last);
        if self.opt.budget_mode==Mode::Adaptive{hard.min(self.next)}else{hard}
    }
    /// Called only between non-preemptible epochs. No decision or model can reset the last verified gain.
    pub fn check(&mut self,now:f64,last:f64,start:usize,gains:&[Gain])->(bool,bool){
        if now>=self.hard(last){
            self.reason=if self.opt.budget_mode==Mode::Fixed{"fixed"}else if self.opt.max_seconds.is_some_and(|cap|now>=cap){"max-time"}else{"stagnation"};
            return (false,true);
        }
        if now<self.min{return (true,false);}
        if self.opt.budget_mode==Mode::Plateau{self.reason="plateau";return (true,false);}
        if now<self.next{return (true,false);}
        self.checks+=1;
        let x=features(start,gains,now);
        // No extrapolation far past observed elapsed/plateau support.
        self.probability=self.model.as_ref().filter(|_|self.support.is_some_and(|(t,p)|x[2]<=t+0.05&&x[3]<=p+0.05)).map(|m|m.predict_proba_one(&x));
        let recent=!gains.is_empty()&&now-last<=self.opt.budget_check_interval;
        if !recent&&self.probability.is_some_and(|p|p<self.opt.budget_min_probability){
            self.reason="model-stop";return (false,true);
        }
        self.reason=if recent{"recent-gain"}else if self.probability.is_some(){"model-extend"}else{"plateau-fallback"};
        self.next=now+self.opt.budget_check_interval;
        (true,true)
    }
    pub fn row(&self,m:Method,now:f64,last:f64,start:usize,gains:&[Gain])->Value{
        json!({"policy":m.name(),"mode":self.opt.budget_mode.name(),"minimum_s":self.min,
            "stagnation_limit_s":if self.opt.budget_mode==Mode::Fixed{None}else{Some(self.opt.stagnation_limit)},
            "maximum_s":self.opt.max_seconds,"elapsed_s":now,"stagnation_s":(now-last).max(0.0),
            "probability":self.probability,"model_active":self.model.is_some(),"reason":self.reason,
            "rank_at_minimum":if now>=self.min{Some(rank_at(start,gains,self.min))}else{None}})
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    use clap::Parser;
    fn budget(args:&[&str])->Budget{
        let mut a=vec!["ats","search","--format","ww5","--seconds","180"];a.extend(args);
        let crate::Cmd::Search{budget,..}=crate::Cli::try_parse_from(a).unwrap().cmd else{panic!()};budget
    }
    #[test]fn minimum_stagnation_and_cap(){
        let b=budget(&["--budget-mode","plateau","--stagnation-limit","300"]);
        let mut c=Controller::new(&b,Method::Static,"ww5").unwrap();
        assert_eq!(c.deadline(0.0),300.0);assert!(c.check(179.0,0.0,125,&[]).0);
        assert!(c.check(180.0,0.0,125,&[]).0);assert!(!c.check(300.0,0.0,125,&[]).0);
        assert!(c.check(300.0,299.0,125,&[]).0);assert_eq!(c.deadline(299.0),599.0);
        let b=budget(&["--budget-mode","adaptive","--max-seconds","500"]);
        let mut c=Controller::new(&b,Method::Static,"ww5").unwrap();
        assert_eq!(c.deadline(0.0),180.0);assert!(c.check(180.0,0.0,125,&[]).0);
        assert_eq!(c.reason,"plateau-fallback");assert_eq!(c.deadline(0.0),210.0);
        assert!(!c.check(300.0,0.0,125,&[]).0);
        assert!(!c.check(500.0,499.0,125,&[]).0);assert_eq!(c.reason,"max-time");
        let b=budget(&["--budget-mode","plateau","--stagnation-limit","10"]);
        let mut c=Controller::new(&b,Method::Static,"ww5").unwrap();
        assert_eq!(c.deadline(0.0),180.0);assert!(!c.check(180.0,0.0,125,&[]).0);
    }
    #[test]fn learned_decision_cannot_override_minimum_or_hard_stop(){
        let b=budget(&["--budget-mode","adaptive"]);
        let mut c=Controller::new(&b,Method::Static,"ww5").unwrap();
        c.support=Some((20.0,20.0));
        c.model=Some(LogisticL2Classifier{l2:10.0,mean:vec![0.0;6],std:vec![1.0;6],weights:vec![-20.0,0.0,0.0,0.0,0.0,0.0,0.0]});
        assert!(c.check(179.0,0.0,125,&[]).0);
        assert!(!c.check(180.0,0.0,125,&[]).0);assert_eq!(c.reason,"model-stop");
        let gains=[Gain{wall_s:170.0,rank:124}];
        assert!(c.check(180.0,170.0,125,&gains).0);assert_eq!(c.reason,"recent-gain");
        c.model.as_mut().unwrap().weights[0]=20.0;
        assert!(c.check(210.0,170.0,125,&gains).0);assert_eq!(c.reason,"model-extend");
        assert!(!c.check(470.0,170.0,125,&gains).0);assert_eq!(c.reason,"stagnation");
    }
    #[test]fn legacy_budget_defaults_to_fixed(){
        let b=budget(&[]);
        let mut v=serde_json::to_value(&b).unwrap();
        for k in ["budget_mode","stagnation_limit","budget_check_interval","max_seconds","budget_min_probability","budget_data","budget_data_sha256"]{v.as_object_mut().unwrap().remove(k);}
        let old:Budget=serde_json::from_value(v).unwrap();
        assert_eq!(old.time_policy.budget_mode,Mode::Fixed);assert_eq!(old.time_policy.stagnation_limit,300.0);
    }
    #[test]fn nominal_checkpoint_and_censoring(){
        let t=Trace{id:"x".into(),format:"ww5".into(),settings:json!({}),revision:"r".into(),start_rank:125,best_rank:98,followup_s:245.0,
            gains:vec![Gain{wall_s:179.0,rank:100},Gain{wall_s:180.1,rank:99},Gain{wall_s:240.1,rank:98}]};
        valid_trace(&t).unwrap();assert_eq!(rank_at(125,&t.gains,180.0),100);
        let rows=samples(&t,180.0,30.0);assert_eq!(rows.len(),2);assert_eq!(rows[0].y,1.0);assert_eq!(rows[1].y,0.0);
        assert_eq!(features(125,&t.gains,180.0)[1],100.0/125.0);
    }
    #[test]fn grouped_validation(){
        let rows:Vec<_>=(0..4).flat_map(|f|(0..24).map(move|i|Sample{family:f.to_string(),x:vec![(i%2) as f64],y:(i%2) as f64})).collect();
        assert!(train(&rows).0.is_some());
        assert!(train(&rows[..24]).0.is_none());
    }
}
