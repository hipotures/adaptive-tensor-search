//! Native CUDA orchestration. Budget accounting uses monotonic wall time.
use crate::core::{source_revision,binary_digest};
use crate::{Budget,WalkerState,catalog,duration,paired,core::{self,Arm,Case},policy::{Method,Observation,Policy,GlobalProgress,Dwell},telemetry::{self,Publisher}};
use anyhow::{bail,Context,Result};
use fmm::{gpu::{GpuCounters,GpuParams,GpuSearch},scheme::{Format,Ring,Scheme}};
use rand::{seq::SliceRandom,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{json,Map,Value};
use std::{collections::BTreeMap,fs,io::{BufRead,BufReader,Write},path::{Path,PathBuf},time::Instant};

#[derive(Clone,Debug,Serialize,Deserialize)]
struct Manifest{
    schema:u32,cases:Vec<Case>,methods:Vec<Method>,repeats:u32,budget:Budget,history:Option<PathBuf>,
    created_utc:String,source_revision:String,
    #[serde(default)] binary_sha256:Option<String>,
    #[serde(default)] input_hashes:BTreeMap<String,Vec<String>>,
    #[serde(default)] session:Option<Value>,
    #[serde(default)] rank_references:BTreeMap<String,Value>,
    #[serde(default)] plan:Option<crate::session::Plan>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
struct Outcome{
    case:Case,method:Method,repeat:u32,seed:u64,start_hash:String,best_hash:String,
    #[serde(default)] completion_wall_s:Option<f64>,
    best_rank:usize,time_to_target_s:Option<f64>,wall_s:f64,kernel_s:f64,verify_s:f64,train_ms:f64,
    launches:u64,flips:u64,reductions:u64,plus:u64,misses:u64,resets:u64,migrations:u64,reinitializations:u64,
    observations:usize,warm_observations:usize,attempt:PathBuf,training_sources:Vec<Value>,diagnostics:Value,
}
impl Outcome{
    fn row(&self)->Value{json!({"policy":self.method.name(),"start_rank":self.case.start_rank,"best_rank":self.best_rank,
        "target":self.case.target,"hit":self.best_rank<=self.case.target,"wall_s":self.wall_s,"kernel_s":self.kernel_s,"time_to_target_s":self.time_to_target_s})}
}
#[derive(Default)]
struct Count{flips:u64,misses:u64,plus:u64,resets:u64,reductions:u64}
impl Count{
    fn add_delta(&mut self,c:GpuCounters,prev:GpuCounters){
        self.flips+=c.flips.saturating_sub(prev.flips);self.misses+=c.misses.saturating_sub(prev.misses);
        self.plus+=c.plus.saturating_sub(prev.plus);self.resets+=c.resets.saturating_sub(prev.resets);
        self.reductions+=c.reductions.saturating_sub(prev.reductions);
    }
}
struct Pop{g:GpuSearch,arm:Arm,best:Scheme,last:GpuCounters,active_s:f64,last_gain_active_s:f64,last_rate:f64,last_reset:f64,last_active_wall:f64,rank_velocity:f64}
impl Pop{
    fn context(&self,initial:usize,target:usize)->[f64;core::CONTEXT]{
        core::context(&self.best,initial,target,(self.active_s-self.last_gain_active_s).max(0.0),self.last_rate,self.last_reset)
    }
}
// Same active walker count as the historical single-context mode. Memory is the
// experimental trade-off; no context eviction or hidden reinitialization.
fn persistent(m:Method,b:&Budget)->bool{
    b.walker_state==WalkerState::Persistent&&matches!(m,Method::FrontierMl|Method::Contextual|Method::Neural|Method::Evolution|Method::Random)
}
fn effective_state(m:Method,b:&Budget)->&'static str{
    if persistent(m,b){"persistent"}else if m==Method::Population{"population"}else if matches!(m,Method::Static|Method::StaticAdvanced){"continuous"}else{"restart"}
}
fn worst_resident_bytes(s:&Scheme,walkers:u32,arms:usize)->u64{
    let width=s.fmt.dims().into_iter().max().unwrap();
    let (slots,word)=if width>64{(32u64,32u64)}else if s.ring==Ring::F5{(((s.rank() as u64+13).div_ceil(32)).max(2),if width>32{32}else{16})}else{
        (((s.rank() as u64+13).div_ceil(32)).max(if width>32{2}else{1}),if width>32{16}else{8})
    };
    // Two term planes and the rank, RNG, plateau and counter buffers from fg_create.
    // 512 bytes/walker conservatively rounds the non-term arrays upward.
    arms as u64*(walkers as u64*(2*slots*3*32*word+512)+4096)
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
struct StateMetrics{
    state_reuses:u64,
    arm_switches:u64,
    resident_contexts:usize,
    peak_resident_contexts:usize,
    peak_resident_walkers:usize,
    reinitializations:u64,
}
impl Pop{
    fn new(s:&Scheme,a:Arm,walkers:u32,seed:u64)->Result<Self>{
        Self::new_multi(std::slice::from_ref(s),a,walkers,seed)
    }
    fn new_multi(starts:&[Scheme],a:Arm,walkers:u32,seed:u64)->Result<Self>{
        let s=starts.first().context("missing initial scheme")?;
        if !a.valid(s.ring){bail!("invalid arm {}",a.label());}
        let p=GpuParams{walks:walkers,wide:0,probes:32,slack:a.slack,target:0,plus_denom:0,flags:a.flags,ring:core::SearchRing::gpu_id(s.ring),plateau:a.plateau,seed};
        let g=GpuSearch::new_multi(starts,p).map_err(anyhow::Error::msg).context(a.label())?;
        Ok(Self{g,arm:a,best:s.clone(),last:GpuCounters::default(),active_s:0.0,last_gain_active_s:0.0,last_rate:0.0,last_reset:0.0,last_active_wall:0.0,rank_velocity:0.0})
    }
}
fn pretty<T:Serialize>(path:&Path,v:&T)->Result<()>{core::atomic_write(path,&serde_json::to_vec_pretty(v)?)}
fn log<T:Serialize>(f:&mut fs::File,v:&T)->Result<()>{serde_json::to_writer(&mut *f,v)?;f.write_all(b"\n")?;f.flush()?;Ok(())}
fn scheme_hash(s:&Scheme)->String{core::digest(s.to_text("ats","canonical serialization").as_bytes())}
fn collect_results(dir:&Path,out:&mut Vec<PathBuf>)->Result<()>{
    for item in fs::read_dir(dir)?{let item=item?;let p=item.path();let ty=item.file_type()?;
        if ty.is_dir(){collect_results(&p,out)?;}else if ty.is_file()&&p.file_name().and_then(|n|n.to_str())==Some("result.json"){out.push(p);}
    }Ok(())
}
fn warm_history(path:Option<&Path>,case:&Case,method:Method,b:&Budget)->Result<(Vec<Observation>,Vec<Value>)>{
    let Some(path)=path else{return Ok((vec![],vec![]));};
    let mut paths=Vec::new();collect_results(path,&mut paths)?;paths.sort();
    let mut observations=Vec::new();let mut sources=Vec::new();
    for p in paths{
        let r:Outcome=serde_json::from_slice(&fs::read(&p)?)?;
        if r.case.ring!=case.ring||r.method!=method||r.case.suite!="training"||paired::family(&r.case.format)==paired::family(&case.format){continue;}
        let old=r.diagnostics["walker_state"].as_str().unwrap_or(if method==Method::Population{"population"}else if matches!(method,Method::Static|Method::StaticAdvanced){"continuous"}else{"restart"});
        if old!=effective_state(method,b)||r.diagnostics["reward_mode"].as_str().unwrap_or("local")!=b.reward.name(){continue;}
        if r.diagnostics["joint_mode"].as_str().unwrap_or("off")!="off"||r.diagnostics["migration_gap"].as_u64().unwrap_or(0)!=b.migration_gap as u64{continue;}
        let effective_mode=if persistent(method,b){b.dwell_mode}else{duration::Mode::Fixed};
        if r.diagnostics["dwell_mode"].as_str().unwrap_or("fixed")!=effective_mode.name(){continue;}
        let effective_dwell=if persistent(method,b){b.min_dwell_quanta}else{1};
        let effective_limit=if method==Method::Evolution{b.max_arms}else{32};
        if r.diagnostics["min_dwell_quanta"].as_u64().unwrap_or(1)!=effective_dwell as u64||r.diagnostics["max_arms"].as_u64().unwrap_or(32)!=effective_limit as u64{continue;}
        // An attempt is a directory relative to the per-method trial directory.
        let log_path=p.parent().unwrap().join(&r.attempt).join("observations.jsonl");
        let bytes=fs::read(&log_path)?;
        let mut count=0usize;
        for line in BufReader::new(bytes.as_slice()).lines(){let o:Observation=serde_json::from_str(&line?)?;
            if !o.arm.valid(case.ring.engine())||o.context.iter().any(|x|!x.is_finite())||!o.elapsed.is_finite()||o.elapsed<=0.0||!o.horizon.is_finite()||o.horizon<=0.0||o.reward_mode!=b.reward||!o.valid_progress(){bail!("invalid training observation: {}",log_path.display());}
            observations.push(o);count+=1;
        }
        sources.push(json!({"case":r.case.id,"method":method.name(),"observations":count,"sha256":core::digest(&bytes),"training_wall_s":r.wall_s,"training_kernel_s":r.kernel_s}));
    }
    if observations.len()>512{observations.drain(..observations.len()-512);}
    Ok((observations,sources))
}
fn model_row(m:Method,p:&Policy,state:&StateMetrics)->Value{
    let d=p.diagnostics();
    let positive=p.history.iter().filter(|o|o.label()==Some(1.0)).count();
    let negative=p.history.iter().filter(|o|o.label()==Some(0.0)).count();
    let mut names=["ridge","gbdt","logistic","neural"].into_iter().filter(|n|d[format!("{n}_active")]==true).collect::<Vec<_>>();
    if d["duration"]["model_active"]==true{names.push("duration-ridge");}
    if d["joint"]["model_active"]==true{names.push("paired-ridge");}
    let active=names.join(", ");
    json!({"policy":m.name(),"observations":p.history.len(),"positive_labels":positive,"negative_labels":negative,
        "censored_labels":p.history.len()-positive-negative,"fits":p.fits,"state_reuses":state.state_reuses,"reinitializations":state.reinitializations,"resident_contexts":state.resident_contexts,"active_models":if active.is_empty(){"none".into()}else{active}})
}
fn data_row(m:Method,elapsed:f64,kernel:f64,best:usize,counts:&Count,plateau:f64,p:&Policy,interval:Option<f64>)->(String,Value){
    let d=p.diagnostics();
    (format!("progress-v2-{}",m.name()),json!({"time":telemetry::now(),"elapsed_s":elapsed,"kernel_s":kernel,"rank":best,
        "flips_per_s":if kernel>0.0{Some(counts.flips as f64/kernel)}else{None},"interval_flips_per_s":interval,"flips_exact":counts.flips.to_string(),
        "plateau_s":plateau,"training_ms":p.train_ms,"auc":d["auc"],"brier":d["brier"],"observations":p.history.len(),
        "positive_labels":p.history.iter().filter(|o|o.label()==Some(1.0)).count(),"fits":p.fits}))
}
fn rank_row(elapsed:f64,kernel:f64,rank:usize)->Value{json!({"time":telemetry::now(),"elapsed_s":elapsed,"kernel_s":kernel,"rank":rank})}
fn dynamics_row(elapsed:f64,mod_rank:usize,lifted_rank:Option<usize>,counts:&Count,harvest_queued:u64)->Value{
    json!({"time":telemetry::now(),"elapsed_s":elapsed,"mod_rank":mod_rank,"lifted_rank":lifted_rank,
        "resets":counts.resets,"reductions":counts.reductions,"harvest_queued":harvest_queued})
}
fn a2_run_id()->String{std::env::var("A2_RUN_ID").ok().filter(|s|!s.trim().is_empty()).unwrap_or_else(||"-".into())}
#[derive(Clone,Default,Serialize,Deserialize)]
struct LiftTotals{
    tested:u64,
    mod4_pass:u64,
    lifted:u64,
    best_lifted_rank:Option<usize>,
    best_maxden:Option<u64>,
    buckets:BTreeMap<usize,[u64;5]>, // tested, general_mod4, ternary_mod4, lifted_zt, lifted
    funnel:Vec<Value>,
}
impl LiftTotals{
    fn update_best(&mut self,rank:usize,maxden:Option<u64>){
        if self.best_lifted_rank.is_none_or(|best|rank<best){
            self.best_lifted_rank=Some(rank);
            self.best_maxden=maxden;
        }else if self.best_lifted_rank==Some(rank){
            match (self.best_maxden,maxden){
                (Some(cur),Some(new)) if new<cur=>{self.best_maxden=Some(new);}
                (None,Some(new))=>{self.best_maxden=Some(new);}
                _=>{}
            }
        }
    }
    fn record(&mut self,rank:usize,report:&Value){
        self.record_at(rank,report,telemetry::now(),0);
    }
    fn record_at(&mut self,rank:usize,report:&Value,time:String,harvest_queued:u64){
        self.tested+=1;
        let d=&report["diagnostics"];
        let input_ring=report["input_ring"].as_str().unwrap_or("");
        // Keep F2 general mod-4 strictly distinct from ternary mod-4.
        // For F3/F5, treat support_mod_p2 || full_mod_p2 as the general mod-9/25 pass.
        let gen4=if input_ring=="F2"{
            d["general_mod4"].as_bool().unwrap_or(false)
        }else{
            d["general_mod4"].as_bool().unwrap_or_else(||
                d["support_mod_p2"].as_bool().unwrap_or(false)
                ||d["full_mod_p2"].as_bool().unwrap_or(false))
        };
        let tern4=if input_ring=="F2"{
            d["ternary_mod4"].as_bool().unwrap_or(false)
        }else{
            d["exact_zt"].as_bool().unwrap_or(false)
                ||d["ternary_mod4"].as_bool().unwrap_or(false)
        };
        let verified=report["status"]=="verified";
        let is_zt=verified&&report["witness_ring"]=="ZT";
        if gen4{self.mod4_pass+=1;}
        if verified{
            self.lifted+=1;
            let maxden=if is_zt{Some(1)}else{d["max_den"].as_u64().or_else(||d["hensel"]["denominator"].as_u64())};
            self.update_best(rank,maxden);
        }
        let b=self.buckets.entry(rank).or_insert([0;5]);
        b[0]+=1;
        if gen4{b[1]+=1;}
        if tern4{b[2]+=1;}
        if is_zt{b[3]+=1;}
        if verified{b[4]+=1;}
        self.funnel.push(json!({"time":time,"tested":self.tested,"mod4_pass":self.mod4_pass,"lifted":self.lifted,"harvest_queued":harvest_queued}));
    }
    fn bucket_rows(&self)->Vec<Value>{
        self.buckets.iter().map(|(&r,e)|json!({"rank":r,"tested":e[0],"general_mod4":e[1],"ternary_mod4":e[2],"lifted_zt":e[3],"lifted":e[4]})).collect()
    }
}
#[derive(Default,Serialize,Deserialize)]
struct Dashboard{
    #[serde(default)] harvest_data:Map<String,Value>,
    #[serde(default)] bank_data:Map<String,Value>,
    #[serde(default)] trap_data:Map<String,Value>,
    arms:BTreeMap<String,Vec<Value>>,
    ranks:BTreeMap<String,Vec<Value>>,
    models:BTreeMap<String,Value>,
    #[serde(default)]
    importance:BTreeMap<String,Vec<Value>>,
    #[serde(default)] budget_states:BTreeMap<String,Value>,
    #[serde(default)] plan_progress:Option<Value>,
    #[serde(default)] run_kpis:Option<Value>,
    #[serde(default)] lift_by_method:BTreeMap<String,LiftTotals>,
    #[serde(default)] dynamics:BTreeMap<String,Vec<Value>>,
}
impl Dashboard{
    fn aggregate_lift(&self)->LiftTotals{
        let mut agg=LiftTotals::default();
        let mut events:Vec<(String,u64,u64,u64,u64)>=Vec::new();
        for lt in self.lift_by_method.values(){
            agg.tested+=lt.tested;
            agg.mod4_pass+=lt.mod4_pass;
            agg.lifted+=lt.lifted;
            if let Some(best)=lt.best_lifted_rank{agg.update_best(best,lt.best_maxden);}
            for (&r,e) in &lt.buckets{
                let dst=agg.buckets.entry(r).or_insert([0;5]);
                for i in 0..5{dst[i]+=e[i];}
            }
            let mut prev=(0u64,0u64,0u64);
            for row in &lt.funnel{
                let t=row["tested"].as_u64().unwrap_or(prev.0);
                let m=row["mod4_pass"].as_u64().unwrap_or(prev.1);
                let l=row["lifted"].as_u64().unwrap_or(prev.2);
                let q=row["harvest_queued"].as_u64().unwrap_or(0);
                let time=row["time"].as_str().unwrap_or("").to_owned();
                events.push((time,t.saturating_sub(prev.0),m.saturating_sub(prev.1),l.saturating_sub(prev.2),q));
                prev=(t,m,l);
            }
        }
        events.sort_by(|a,b|a.0.cmp(&b.0));
        let (mut ct,mut cm,mut cl)=(0u64,0u64,0u64);
        for (time,dt,dm,dl,q) in events{
            ct+=dt;cm+=dm;cl+=dl;
            agg.funnel.push(json!({"time":time,"tested":ct,"mod4_pass":cm,"lifted":cl,"harvest_queued":q}));
        }
        agg
    }
    fn method_lift(&self,method:&str)->(Option<usize>,Option<u64>){
        match self.lift_by_method.get(method){
            Some(lt)=>(lt.best_lifted_rank,lt.best_maxden),
            None=>(None,None),
        }
    }
    fn datasets(&self,d:&mut Map<String,Value>){
        d.extend(self.harvest_data.clone());
        d.extend(self.bank_data.clone());
        d.extend(self.trap_data.clone());
        d.insert("arms-v2".into(),json!(self.arms.values().flatten().collect::<Vec<_>>()));
        d.insert("distribution-v2".into(),json!(self.ranks.values().flatten().collect::<Vec<_>>()));
        d.insert("model-state".into(),json!(self.models.values().collect::<Vec<_>>()));
        d.insert("budget-state".into(),json!(self.budget_states.values().collect::<Vec<_>>()));
        if let Some(row)=&self.plan_progress{d.insert("plan-progress".into(),json!([row]));}
        if let Some(kpi)=&self.run_kpis{d.insert("run-kpis".into(),json!([kpi]));}
        for (m,rows) in &self.dynamics{
            d.insert(format!("dynamics-v1-{m}"),json!(rows));
        }
        let agg=self.aggregate_lift();
        d.insert("lift-funnel-v1".into(),json!(agg.funnel));
        d.insert("rank-buckets-v1".into(),json!(agg.bucket_rows()));
        for group in ["context","action"] {
            d.insert(format!("importance-{group}"),json!(self.importance.values().flatten().filter(|v|v["group"]==group).collect::<Vec<_>>()));
        }
    }
    fn restore_method(&mut self,saved:&Dashboard,method:&str){
        self.harvest_data=saved.harvest_data.clone();
        self.bank_data=saved.bank_data.clone();
        self.trap_data=saved.trap_data.clone();
        if let Some(v)=saved.arms.get(method){self.arms.insert(method.into(),v.clone());}
        if let Some(v)=saved.ranks.get(method){self.ranks.insert(method.into(),v.clone());}
        if let Some(v)=saved.models.get(method){self.models.insert(method.into(),v.clone());}
        if let Some(v)=saved.importance.get(method){self.importance.insert(method.into(),v.clone());}
        if let Some(v)=saved.budget_states.get(method){self.budget_states.insert(method.into(),v.clone());}
        if let Some(v)=saved.lift_by_method.get(method){self.lift_by_method.insert(method.into(),v.clone());}
        if let Some(v)=saved.dynamics.get(method){self.dynamics.insert(method.into(),v.clone());}
        if let Some(kpi)=&saved.run_kpis{self.run_kpis=Some(kpi.clone());}
    }
    fn apply_post_lift(&mut self,method:&str,rank:usize,report:&Value,wall_s:f64,resets:u64,reductions:u64,harvest_queued:u64){
        self.lift_by_method.entry(method.into()).or_default().record(rank,report);
        let (method_lifted_rank,_)=self.method_lift(method);
        if method_lifted_rank.is_some(){
            let dyn_rows=self.dynamics.entry(method.into()).or_default();
            dyn_rows.push(json!({"time":telemetry::now(),"elapsed_s":wall_s,"mod_rank":rank,
                "lifted_rank":method_lifted_rank,"resets":resets,"reductions":reductions,"harvest_queued":harvest_queued}));
        }
        let agg=self.aggregate_lift();
        if let Some(kpi)=self.run_kpis.as_mut(){
            kpi["best_lifted_rank"]=json!(agg.best_lifted_rank);
            kpi["best_maxden"]=json!(agg.best_maxden);
            kpi["tested"]=json!(agg.tested);
            kpi["mod4_pass"]=json!(agg.mod4_pass);
            kpi["lifted"]=json!(agg.lifted);
            kpi["harvest_queued"]=json!(harvest_queued);
        }
    }
    fn sync_harvester(&mut self,method:&str,snap:&crate::harvester::HarvestSnapshot){
        let lt=self.lift_by_method.entry(method.into()).or_default();
        let changed=lt.tested!=snap.tested||lt.mod4_pass!=snap.mod4_pass||lt.lifted!=snap.lifted||lt.funnel.last().and_then(|r|r["harvest_queued"].as_u64())!=Some(snap.queued);
        lt.tested=snap.tested;
        lt.mod4_pass=snap.mod4_pass;
        lt.lifted=snap.lifted;
        lt.best_lifted_rank=snap.best_lifted_rank;
        lt.best_maxden=snap.best_maxden;
        lt.buckets=snap.buckets.clone();
        if changed{
            lt.funnel.push(json!({"time":telemetry::now(),"tested":snap.tested,"mod4_pass":snap.mod4_pass,"lifted":snap.lifted,"harvest_queued":snap.queued}));
            if lt.funnel.len()>1000{
                let n=lt.funnel.len();
                lt.funnel=lt.funnel.drain(..).enumerate().filter_map(|(i,r)|(i%2==0||i==n-1).then_some(r)).collect();
            }
        }
    }
}
fn target_rows(prior:&[Outcome],current:Option<(&str,Option<f64>)>)->Value{
    let mut rows:Vec<Value>=prior.iter().map(|r|json!({"policy":r.method.name(),"hit_s":r.time_to_target_s,"censored_s":if r.time_to_target_s.is_none(){Some(r.wall_s)}else{None}})).collect();
    if let Some((m,hit))=current{rows.push(json!({"policy":m,"hit_s":hit,"censored_s":null}));}
    json!(rows)
}
fn publish(publisher:Option<&Publisher>,m:Method,elapsed:f64,kernel:f64,best:usize,counts:&Count,plateau:f64,
    policy:&Policy,selected:usize,ranks:&[i32],prior:&[Outcome],c:&Case,hit:Option<f64>,progress:&mut Vec<Value>,dynamics:&mut Vec<Value>,arm_kernel:&[f64],
    rank_events:&[Value],dashboard:&mut Dashboard,previous_sample:&mut (u64,f64),state:&StateMetrics,harvest_queued:u64){
    let Some(publi)=publisher else{return};
    let mut d=Map::new();
    let interval_kernel=kernel-previous_sample.1;
    let interval=(interval_kernel>0.0).then(||counts.flips.saturating_sub(previous_sample.0) as f64/interval_kernel);
    *previous_sample=(counts.flips,kernel);
    let (k,v)=data_row(m,elapsed,kernel,best,counts,plateau,policy,interval);
    progress.push(v);
    if progress.len()>1000{let n=progress.len();*progress=progress.drain(..).enumerate().filter_map(|(i,r)|(i%2==0||i==n-1).then_some(r)).collect();}
    d.insert(k,json!(progress));
    let (method_lifted,_method_maxden)=dashboard.method_lift(m.name());
    let lifted_rank=if c.ring==core::SearchRing::Zt{Some(best)}else{method_lifted};
    dynamics.push(dynamics_row(elapsed,best,lifted_rank,counts,harvest_queued));
    if dynamics.len()>1000{let n=dynamics.len();*dynamics=dynamics.drain(..).enumerate().filter_map(|(i,r)|(i%2==0||i==n-1).then_some(r)).collect();}
    dashboard.dynamics.insert(m.name().into(),dynamics.clone());
    let agg_lift=dashboard.aggregate_lift();
    let kpi_lifted=if c.ring==core::SearchRing::Zt{Some(best)}else{agg_lift.best_lifted_rank};
    let kpi_maxden=if c.ring==core::SearchRing::Zt{Some(1)}else{agg_lift.best_maxden};
    dashboard.run_kpis=Some(json!({
        "best_rank":best,
        "best_lifted_rank":kpi_lifted,
        "best_maxden":kpi_maxden,
        "flips_per_s":if kernel>0.0{Some(counts.flips as f64/kernel)}else{None},
        "flips_exact":counts.flips.to_string(),
        "resets":counts.resets,
        "reductions":counts.reductions,
        "tested":agg_lift.tested,
        "mod4_pass":agg_lift.mod4_pass,
        "lifted":agg_lift.lifted,
        "harvest_queued":harvest_queued,
        "a2_run_id":a2_run_id()
    }));
    let mut events=rank_events.to_vec();
    events.push(rank_row(elapsed,kernel,best));
    d.insert(format!("rank-events-{}",m.name()),json!(events));
    let means=policy.means();
    let total_kernel=arm_kernel.iter().sum::<f64>();
    dashboard.arms.insert(m.name().into(),policy.arms.iter().enumerate().map(|(i,a)|{
        let seconds=arm_kernel.get(i).copied().unwrap_or(0.0);
        json!({"policy":m.name(),"arm":a.label(),"samples":means[i].0,"discounted_reward":means[i].1,"kernel_s":seconds,
            "share_pct":if total_kernel>0.0{(seconds/total_kernel*100.0).clamp(0.0,100.0)}else{0.0},"selected":i==selected})
    }).collect());
    let mut hist=BTreeMap::new();for &r in ranks{*hist.entry(r).or_insert(0usize)+=1;}
    dashboard.ranks.insert(m.name().into(),hist.into_iter().map(|(r,n)|json!({"policy":m.name(),"rank":r,"count":n,"share_pct":n as f64/ranks.len().max(1) as f64*100.0})).collect());
    dashboard.models.insert(m.name().into(),model_row(m,policy,state));
    dashboard.importance.insert(m.name().into(),serde_json::to_value(policy.feature_importance()).expect("serializable feature importance").as_array().expect("importance array").clone());
    dashboard.datasets(&mut d);
    let mut summary:Vec<Value>=prior.iter().map(Outcome::row).collect();
    summary.push(json!({"policy":m.name(),"start_rank":c.start_rank,"best_rank":best,"target":c.target,"hit":best<=c.target,"wall_s":elapsed,"kernel_s":kernel,"time_to_target_s":hit}));
    d.insert("summary".into(),json!(summary));
    d.insert("target-cost".into(),target_rows(prior,Some((m.name(),hit))));
    publi.emit(d,"running");
}
fn trial(root:&Path,campaign:&Path,trial_dir:&Path,c:&Case,m:Method,repeat:u32,b:&Budget,
    history:Option<&Path>,publi:Option<&Publisher>,prior:&[Outcome],dashboard:&mut Dashboard,manifest:&Manifest,lift_reference:Option<u64>)->Result<Outcome>{
    if b.ss4.ss4_escape {
        let prior_summary: Vec<Value> = prior.iter().map(Outcome::row).collect();
        let prior_tc: Vec<Value> = prior
            .iter()
            .map(|r| json!({"policy":r.method.name(),"hit_s":r.time_to_target_s,"censored_s":if r.time_to_target_s.is_none(){Some(r.wall_s)}else{None}}))
            .collect();
        let out = crate::ss4_runner::run_ss4_escape_trial(
            root,
            campaign,
            trial_dir,
            c,
            m,
            repeat,
            b,
            publi,
            &prior_summary,
            &prior_tc,
            dashboard.plan_progress.as_ref(),
        )?;
        dashboard.trap_data = out.final_trap_datasets;
        dashboard.run_kpis = Some(out.final_run_kpis);
        dashboard.arms.insert(m.name().into(), out.final_arms);
        dashboard.ranks.insert(m.name().into(), out.final_ranks);
        dashboard.models.insert(m.name().into(), out.final_model);
        dashboard.budget_states.insert(m.name().into(), out.final_budget);
        dashboard.dynamics.insert(m.name().into(), out.final_dynamics);
        if publi.is_some() {
            pretty(&trial_dir.join("dashboard.json"), dashboard)?;
        }
        let outcome = Outcome {
            completion_wall_s: Some(out.wall_s),
            case: c.clone(),
            method: m,
            repeat,
            seed: b.seed.wrapping_add(repeat as u64),
            start_hash: out.start_hash,
            best_hash: out.best_hash,
            best_rank: out.best_rank,
            time_to_target_s: out.time_to_target_s,
            wall_s: out.wall_s,
            kernel_s: out.kernel_s,
            verify_s: out.verify_s,
            train_ms: 0.0,
            launches: out.launches,
            flips: out.flips,
            reductions: out.reductions,
            plus: out.plus,
            misses: out.misses,
            resets: out.resets,
            migrations: 0,
            reinitializations: 1,
            observations: 0,
            warm_observations: 0,
            attempt: out.attempt,
            training_sources: Vec::new(),
            diagnostics: out.diagnostics,
        };
        pretty(&trial_dir.join("result.json"), &outcome)?;
        return Ok(outcome);
    }
    let seed=b.seed.wrapping_add(repeat as u64);
    let source_revision=&manifest.source_revision;
    let initial=c.load(root)?;
    let mut starts=vec![initial.clone()];
    for path in &b.extra_start{
        let mut extra=c.clone();
        extra.seed=Some(path.clone());
        starts.push(extra.load(root)?);
    }
    let seed_hashes=starts.iter().map(scheme_hash).collect::<Vec<_>>();
    check_inputs(manifest,c,&seed_hashes)?;
    let start_hash=seed_hashes[0].clone();
    let mut reseed_rank=lift_reference.map_or(initial.rank(),|r| initial.rank().min(r as usize));
    fs::create_dir_all(trial_dir)?;
    let attempt=PathBuf::from(format!("attempt-{}",telemetry::id()));let dir=trial_dir.join(&attempt);fs::create_dir(&dir)?;
    let mut epochs=fs::File::create(dir.join("epochs.jsonl"))?;
    let mut obs_log=fs::File::create(dir.join("observations.jsonl"))?;
    let mut events=fs::File::create(dir.join("improvements.jsonl"))?;
    core::atomic_write(&dir.join("start.scheme.txt"),initial.to_text("start","benchmark input").as_bytes())?;
    let t0=Instant::now();
    let mut bank=if b.bank_mode!="off"{
        let mut pool=crate::bank_run::Bank::new(b,campaign,std::mem::take(&mut starts),seed)?;
        let metrics=pool.update(&b.bank_mode,Vec::new(),&dir)?;
        dashboard.bank_data=telemetry::start_bank_data(&b.bank_mode,&metrics);
        let cost=t0.elapsed().as_secs_f64();
        pool.record(&dir,metrics,cost,cost)?;
        Some(pool)
    }else{None};
    let mut bank_refreshes=0u64;
    let mut time_control=crate::time_budget::Controller::new(b,m,&c.format)?;
    let mut budget_log=fs::File::create(dir.join("budget-decisions.jsonl"))?;
    let mut gains=Vec::<crate::time_budget::Gain>::new();
    let (warm,sources)=warm_history(history,c,m,b)?;
    let warm_n=warm.len();
    let mut policy=Policy::new(m,seed,Some(b.static_arm()),b.quantum);
    policy.ring=c.ring.engine();
    let mut joint=paired::Controller::new(b.joint_mode,seed,b.min_mode_overlap);
    joint.arms=paired::extended_portfolio(b.min_mode_overlap,&b.extra_arm)?;
    let mut joint_log=if b.joint_mode!=paired::Mode::Off{Some(fs::File::create(dir.join("joint-decisions.jsonl"))?)}else{None};
    if b.joint_mode==paired::Mode::Learned{
        joint.load(b.paired_data.as_deref().context("missing paired data")?,b.paired_sha256.as_deref().context("missing paired digest")?,&c.format,b.quantum,b.walkers,b.launch_steps)?;
        println!("[paired] {}",joint.diagnostics());
    }
    if b.joint_mode!=paired::Mode::Off{policy.update_joint(joint.diagnostics(),joint.importance(m),joint.train_ms);}
    if b.min_mode_overlap || !b.extra_arm.is_empty() {policy.restore(joint.arms.clone(),Vec::new());}
    let keep=persistent(m,b);
    if m==Method::Evolution{policy.set_arm_limit(b.max_arms);}
    let max_arms=if m==Method::Evolution{b.max_arms}else{policy.arms.len()};
    let mut dwell=Dwell::new(if keep{b.min_dwell_quanta}else{1});
    let dwell_mode=if keep{b.dwell_mode}else{duration::Mode::Fixed};
    let mut duration=duration::Controller::new(dwell_mode,seed);
    let mut duration_block:Option<duration::Block>=None;
    let mut duration_log=if dwell_mode!=duration::Mode::Fixed{Some(fs::File::create(dir.join("duration-blocks.jsonl"))?)}else{None};
    let estimated_bytes=if keep{worst_resident_bytes(&initial,b.walkers,max_arms)}else{0};
    if keep&&estimated_bytes>b.resident_limit_mib*1024*1024{
        bail!("persistent allocation upper estimate {} MiB exceeds --resident-limit-mib {}; reduce --walkers or explicitly raise the limit",estimated_bytes.div_ceil(1024*1024),b.resident_limit_mib);
    }
    if keep{println!("persistent: up to {max_arms} arms, {} active walkers, estimated upper allocation {} MiB",b.walkers,estimated_bytes.div_ceil(1024*1024));}
    let mut state=StateMetrics::default();let mut previous_arm=None;
    if !warm.is_empty(){policy.restore(policy.arms.clone(),warm);}
    let mut best=bank.as_ref().map_or_else(||initial.clone(),|pool|pool.starts[0].clone());
    core::atomic_write(&dir.join("best.scheme.txt"),best.to_text("best","initial verified").as_bytes())?;
    let mut last_improvement=0.0f64;let mut last_publish=-30.0f64;let mut kernel=0.0f64;let mut verify=0.0f64;
    let mut counters=Count::default();let mut last_rate=0.0f64;let mut last_reset=0.0f64;
    let mut time_to_target=None;let mut launches=0u64;let mut migrations=0u64;let mut reinit=0u64;
    let mut epoch=0usize;let mut single:Option<Pop>=None;
    let mut pops:Vec<Option<Pop>>=(0..policy.arms.len()).map(|_|None).collect();
    let mut last_ranks=vec![];let mut selected=0usize;
    let mut harvester=if let (Some(_hr),true)=(b.harvest_rank,c.ring!=core::SearchRing::Zt){
        let prov=json!({"source_revision":source_revision,"campaign":campaign.file_name().and_then(|n|n.to_str()),
            "case":c.id,"format":c.format,"policy":m.name(),"repeat":repeat,"seed":seed,
            "start_rank":initial.rank(),"start_hash":start_hash,
            "seed_hashes":seed_hashes,"binary_sha256":manifest.binary_sha256,
            "walker_state":effective_state(m,b),"budget":catalog::public_budget(json!(b))});
        Some(crate::harvester::Harvester::start_at(crate::harvester::Config{
            root:root.to_path_buf(),
            out_dir:dir.join("harvest"),
            threads:b.lift_threads,
            f3_quad:b.f3_quad,
            ternary_only:b.ternary_only,
            publish_catalog:b.publish_catalog,
            catalog_bound:lift_reference,
            provenance:prov,
            per_rank:crate::harvester::DEFAULT_PER_RANK,
            mod4_watermark:if b.worker_mod4{usize::MAX}else{crate::harvester::DEFAULT_MOD4_WATERMARK},
            ternary_budget:crate::harvester::DEFAULT_TERNARY_BUDGET,
            hensel_attempts:b.hensel_attempts,
        },t0)?)
    }else{None};
    let mut lift_view=publi.filter(|p|p.harvest_view).map(|_|crate::harvest_view::View::default());
    if let (Some(h),Some(view))=(&harvester,&mut lift_view){
        h.enable_view();
        dashboard.harvest_data=view.sample(&h.snapshot(),t0,t0,initial.rank(),0.0,lift_reference,seed,0,false);
    }
    let mut progress=Vec::new();let mut dynamics=Vec::new();let mut arm_kernel=vec![0.0;policy.arms.len()];
    let mut rank_events=vec![rank_row(0.0,0.0,initial.rank())];let mut previous_sample=(0u64,0.0f64);
    println!("[{} / {} / {}] start={} target={} seed={} budget={}s warm={}",c.id,repeat,m.name(),initial.rank(),c.target,seed,b.seconds,warm_n);
    dashboard.budget_states.insert(m.name().into(),time_control.row(m,t0.elapsed().as_secs_f64(),0.0,initial.rank(),&gains));
    publish(publi,m,t0.elapsed().as_secs_f64(),0.0,best.rank(),&counters,0.0,&policy,0,&[],prior,c,None,&mut progress,&mut dynamics,&arm_kernel,&rank_events,dashboard,&mut previous_sample,&state,0);
    loop{
        if campaign.join("STOP").exists()||Path::new(".a2/stop").exists(){bail!("STOP requested; incomplete trial retained at {}",dir.display());}
        if let Some(h)=&harvester{h.check()?;}
        let now=t0.elapsed().as_secs_f64();
        let (keep_search,decision)=time_control.check(now,last_improvement,initial.rank(),&gains);
        if decision{
            let row=time_control.row(m,now,last_improvement,initial.rank(),&gains);
            log(&mut budget_log,&row)?;
            println!("[budget] {} {} rank={} wall={:.2}s plateau={:.2}s p={:?}",m.name(),time_control.reason,best.rank(),now,now-last_improvement,time_control.probability);
        }
        if !keep_search{break;}
        let remaining=(time_control.deadline(last_improvement)-now).max(0.0);
        let x=core::context(&best,initial.rank(),c.target,(now-last_improvement).max(0.0),last_rate,last_reset);
        let forced_continuation=dwell.locked_arm().is_some();
        selected=if let Some(i)=dwell.locked_arm(){i}else if b.joint_mode!=paired::Mode::Off{
            let (i,q,mut record)=joint.choose(&best,b.quantum,remaining);
            dwell.set_next_quanta(q);record["epoch"]=json!(epoch);record["wall_s"]=json!(now);
            record["local_rank"]=json!(pops.get(i).and_then(|p|p.as_ref()).map(|p|p.best.rank()));
            log(joint_log.as_mut().unwrap(),&record)?;
            policy.update_joint(joint.diagnostics(),joint.importance(m),0.0);i
        }else if keep{
            let fresh=core::context(&best,initial.rank(),c.target,0.0,0.0,0.0);
            let contexts:Vec<_>=pops.iter().map(|p|p.as_ref().map_or(fresh,|p|p.context(initial.rank(),c.target))).collect();
            policy.choose_contexts(&fresh,&contexts,epoch)
        }else{policy.choose(&x,epoch)};
        if !forced_continuation&&dwell_mode!=duration::Mode::Fixed{
            let arm=policy.arms[selected];
            let base=if let Some(pop)=pops.get(selected).and_then(|p|p.as_ref()){
                duration::state(&pop.context(initial.rank(),c.target),arm,pop.best.rank().saturating_sub(best.rank()),initial.rank(),
                    pop.active_s,(now-pop.last_active_wall).max(0.0),pop.rank_velocity,state.arm_switches as f64/now.max(b.quantum))
            }else{
                duration::state(&core::context(&best,initial.rank(),c.target,0.0,0.0,0.0),arm,0,initial.rank(),0.0,0.0,0.0,state.arm_switches as f64/now.max(b.quantum))
            };
            let block=duration.choose(&base,arm,b.quantum,remaining,now);
            dwell.set_next_quanta(block.quanta);duration_block=Some(block);
        }
        dwell.record(selected);
        let switched=previous_arm.is_some_and(|i|i!=selected);
        if switched{state.arm_switches+=1;}
        previous_arm=Some(selected);
        pops.resize_with(policy.arms.len(),||None);
        let arm=policy.arms[selected];
        arm_kernel.resize(policy.arms.len(),0.0);
        // Keep the sign bank and selection history local to this trial.
        // After any strict binary improvement the ordinary ATS search and
        // verified lift reseeds take precedence over equal-length refreshes.
        let mut refresh_seed=None;
        if let (Some(pool),Some(active))=(&mut bank,&single){
            if now>=pool.next_s && best.rank()==initial.rank() && remaining>=b.quantum.max(5.0){
                let begin=Instant::now();
                let update_seed=pool.generation_seed();
                let mut ids:Vec<_>=(0..b.walkers as i32).collect();
                ids.shuffle(&mut StdRng::seed_from_u64(update_seed));
                let returns=ids.into_iter().take(crate::bank_run::RETURN_SAMPLE)
                    .map(|w|active.g.best_scheme(w).map_err(anyhow::Error::msg))
                    .collect::<Result<Vec<_>>>()?;
                let metrics=pool.update(&b.bank_mode,returns,&dir)?;
                dashboard.bank_data=telemetry::start_bank_data(&b.bank_mode,&metrics);
                pool.record(&dir,metrics,t0.elapsed().as_secs_f64(),begin.elapsed().as_secs_f64())?;
                pool.next_s+=f64::from(b.bank_refresh_s);
                refresh_seed=Some(update_seed);
            }
        }
        if refresh_seed.is_some() && t0.elapsed().as_secs_f64()>=time_control.deadline(last_improvement){break;}
        let epoch_start=Instant::now();
        let budget=b.quantum.min(remaining);
        let derived_seed=seed.wrapping_add((epoch as u64).wrapping_mul(0x9e3779b97f4a7c15));
        let global_before=best.rank();
        let pop=if keep{
            let slot=&mut pops[selected];
            if slot.is_none(){
                *slot=Some(Pop::new(&best,arm,b.walkers,derived_seed)?);
                reinit+=1;state.resident_contexts+=1;
            }else if !forced_continuation&&b.migration_gap>0&&slot.as_ref().unwrap().best.rank().saturating_sub(best.rank())>=b.migration_gap{
                let from=slot.as_ref().unwrap().best.rank();
                *slot=None;*slot=Some(Pop::new(&best,arm,b.walkers,derived_seed)?);
                migrations+=1;reinit+=1;
                println!("[migration] {} rank {} -> {}",arm.label(),from,best.rank());
            }else if switched{state.state_reuses+=1;}
            slot.as_mut().unwrap()
        }else if m==Method::Population{
            let slot=&mut pops[selected];
            // Retain independent device states. Only re-seed the selected group on a bounded migration.
            let migrate=slot.as_ref().is_some_and(|p|epoch%4==0&&p.best.rank()>best.rank()+1);
            if slot.is_none()||migrate{if migrate{migrations+=1;}else{state.resident_contexts+=1;}
                *slot=Some(Pop::new(if migrate{&best}else{&initial},arm,b.walkers/4,derived_seed)?);reinit+=1;}
            else if switched{state.state_reuses+=1;}
            slot.as_mut().unwrap()
        }else{
            let next=if b.reseed_zt{harvester.as_ref().and_then(|h|h.better_zt_seed(reseed_rank))}else{None};
            if let Some(s)=next{
                s.verify().map_err(anyhow::Error::msg)?;
                reseed_rank=s.rank();
                let name=format!("reseed-{epoch}-r{reseed_rank}");
                core::atomic_write(&dir.join(format!("{name}.scheme.txt")),s.to_text(&name,"verified ternary lift reduced mod 2").as_bytes())?;
                println!("[reseed] epoch={epoch} rank={reseed_rank} seed={derived_seed} fingerprint={:016x}",s.fingerprint());
                single=Some(Pop::new(&s,arm,b.walkers,derived_seed)?);
                reinit+=1;
            }else if refresh_seed.is_some() || single.as_ref().is_none_or(|p|p.arm!=arm)||m==Method::Restart{
                single=Some(if epoch==0||refresh_seed.is_some(){
                    let inputs=bank.as_ref().map_or(starts.as_slice(),|pool|pool.starts.as_slice());
                    if refresh_seed.is_some(){bank_refreshes+=1;}
                    Pop::new_multi(inputs,arm,b.walkers,refresh_seed.unwrap_or(derived_seed))?
                }else{Pop::new(&best,arm,b.walkers,derived_seed)?});
                reinit+=1;state.resident_contexts=1;
            }
            single.as_mut().unwrap()
        };
        state.reinitializations=reinit;
        state.peak_resident_contexts=state.peak_resident_contexts.max(state.resident_contexts);
        let per_context=if m==Method::Population{b.walkers/4}else{b.walkers};
        state.peak_resident_walkers=state.peak_resident_walkers.max(state.resident_contexts*per_context as usize);
        let before=pop.best.rank();
        let context=if keep{pop.context(initial.rank(),c.target)}else{core::context(&pop.best,initial.rank(),c.target,(now-last_improvement).max(0.0),last_rate,last_reset)};
        let mut epoch_kernel=0.0;let mut epoch_count=Count::default();let mut first_gain_s=None;let mut first_global_gain_s=None;let mut first_near_gain_s=None;
        let mut steps=b.launch_steps;
        // Limit normal launch duration to about 200 ms; a single launch is the non-preemptible unit.
        while epoch_start.elapsed().as_secs_f64()<budget && t0.elapsed().as_secs_f64()<time_control.deadline(last_improvement){
            if campaign.join("STOP").exists()||Path::new(".a2/stop").exists(){bail!("STOP requested; incomplete trial retained at {}",dir.display());}
            let r=pop.g.step(steps).map_err(anyhow::Error::msg)?;
            launches+=1;let ks=f64::from(r.kernel_ms)/1000.0;kernel+=ks;epoch_kernel+=ks;
            counters.add_delta(r.counters,pop.last);epoch_count.add_delta(r.counters,pop.last);pop.last=r.counters;
            if ks>0.25{steps=((steps as f64*0.15/ks) as u64).max(1);}
            else if ks<0.05{steps=steps.saturating_mul(2).min(b.launch_steps);}
            let mut improved_pop=false;
            if r.best_rank<pop.best.rank(){
                improved_pop=true;
                let v0=Instant::now();let s=pop.g.best_scheme(r.best_walk).map_err(anyhow::Error::msg)?;
                if s.rank()!=r.best_rank{bail!("GPU reported rank inconsistent with returned scheme");}
                s.verify().map_err(anyhow::Error::msg).context("GPU candidate verification")?;verify+=v0.elapsed().as_secs_f64();
                pop.best=s;
                pop.last_gain_active_s=pop.active_s+epoch_start.elapsed().as_secs_f64();
                let gain_time=epoch_start.elapsed().as_secs_f64();
                if first_gain_s.is_none(){first_gain_s=Some(gain_time);}
                if pop.best.rank()<=global_before.saturating_add(1)&&first_near_gain_s.is_none(){first_near_gain_s=Some(gain_time);}
                if pop.best.rank()<best.rank(){
                    if first_global_gain_s.is_none(){first_global_gain_s=Some(gain_time);}
                    best=pop.best.clone();last_improvement=t0.elapsed().as_secs_f64();
                    gains.push(crate::time_budget::Gain{wall_s:last_improvement,rank:best.rank()});
                    if publi.is_some(){rank_events.push(rank_row(last_improvement,kernel,best.rank()));}
                    if best.rank()<=c.target&&time_to_target.is_none(){time_to_target=Some(last_improvement);}
                    core::atomic_write(&dir.join("best.scheme.txt"),best.to_text("best","exact Rust verification").as_bytes())?;
                    log(&mut events,&json!({"rank":best.rank(),"wall_s":last_improvement,"kernel_s":kernel,"arm":arm,"sha256":scheme_hash(&best)}))?;
                    if b.publish_catalog&&best.ring==Ring::ZT&&lift_reference.is_none_or(|rank|(best.rank() as u64)<rank){
                        let provenance=json!({"source_revision":source_revision,"campaign":campaign.file_name().and_then(|n|n.to_str()),
                            "case":c.id,"format":c.format,"policy":m.name(),"repeat":repeat,"seed":seed,"arm_seed":derived_seed,
                            "epoch":epoch,"arm":arm,"start_rank":initial.rank(),"start_hash":start_hash,
                            "wall_s":last_improvement,"kernel_s":kernel,"walker_state":effective_state(m,b),"budget":catalog::public_budget(json!(b))});
                        if let Err(e)=catalog::enqueue(root,&best,provenance){eprintln!("[catalog] could not queue rank {}; local witness retained: {e:#}",best.rank());}
                    }
                    println!("[{} / {}] verified rank {} at {:.3}s",c.id,m.name(),best.rank(),last_improvement);
                }
            }
            if let (Some(hv),Some(hr))=(harvester.as_ref(),b.harvest_rank){
                if launches%b.harvest_every==0 || improved_pop{
                    if r.best_rank<=hr {
                        let batch=pop.g.all_schemes_ranked(true,b.harvest_min,hr)
                            .map_err(anyhow::Error::msg).context("read best schemes for harvesting")?;
                        if !batch.is_empty(){hv.submit_batch(&batch,t0.elapsed().as_secs_f64());}
                    }
                    if improved_pop && r.best_rank<=hr {
                        let cur=pop.g.all_schemes_ranked(false,b.harvest_min,hr)
                            .map_err(anyhow::Error::msg).context("read current schemes for harvesting")?;
                        if !cur.is_empty(){hv.submit_batch(&cur,t0.elapsed().as_secs_f64());}
                    }
                }
            }
        }
        let elapsed=epoch_start.elapsed().as_secs_f64();
        arm_kernel[selected]+=epoch_kernel;
        pop.active_s+=elapsed;
        pop.last_active_wall=t0.elapsed().as_secs_f64();
        let mut block_reward=None;
        if epoch_kernel>0.0{
            last_rate=epoch_count.reductions as f64/(epoch_count.flips.max(1) as f64)*1000.0;
            last_reset=epoch_count.resets as f64/(epoch_count.plus.max(1) as f64);
            pop.last_rate=last_rate;pop.last_reset=last_reset;
            let o=Observation{arm,context,before,after:pop.best.rank(),elapsed,horizon:b.quantum,terminal:false,first_gain_s,reward_mode:b.reward,global:Some(GlobalProgress{before:global_before,after:best.rank(),first_gain_s:first_global_gain_s,first_near_gain_s})};
            if !o.valid_progress(){bail!("inconsistent verified reward events");}
            let reward=o.reward();let reward_label=o.label();
            pop.rank_velocity=before.saturating_sub(pop.best.rank()) as f64/elapsed.max(1e-9);
            block_reward=Some(reward*elapsed.max(b.quantum)/b.quantum);
            log(&mut obs_log,&o)?;policy.observe(selected,o);
            log(&mut epochs,&json!({"epoch":epoch,"arm":arm,"forced_continuation":forced_continuation,"selection_decisions":dwell.decisions,"wall_s":t0.elapsed().as_secs_f64(),"epoch_wall_s":elapsed,"epoch_kernel_s":epoch_kernel,
                "reward_mode":b.reward.name(),"reward":reward,"reward_label":reward_label,"global_before":global_before,"global_best":best.rank(),"local_best":pop.best.rank(),"walker_state":effective_state(m,b),"state":state,"flips":epoch_count.flips,"misses":epoch_count.misses,
                "reductions":epoch_count.reductions,"plus":epoch_count.plus,"resets":epoch_count.resets,
                "migrations":migrations,"reinitializations":reinit,"learning":policy.diagnostics(),"arm_kernel_s":arm_kernel}))?;
        }
        if let Some(block)=duration_block.as_mut(){block.observe(block_reward,epoch_kernel,budget>=b.quantum&&elapsed>=b.quantum);}
        if dwell.locked_arm().is_none(){
            if let Some(block)=duration_block.take(){
                let prev_ms=duration.train_ms;
                let record=duration.finish(block,t0.elapsed().as_secs_f64());
                log(duration_log.as_mut().unwrap(),&record)?;
                policy.update_duration(duration.diagnostics(b.quantum),duration.importance(m),duration.train_ms-prev_ms);
            }
        }
        let t=t0.elapsed().as_secs_f64();
        let cadence=if lift_view.is_some() && b.seconds<=60.0{5.0}else{30.0};
        if t-last_publish>=cadence||epoch==0{
            last_ranks=if keep||m==Method::Population{pops.iter().flatten().map(|p|p.g.best_ranks().map_err(anyhow::Error::msg)).collect::<Result<Vec<_>>>()?.into_iter().flatten().collect()}else{pop.g.best_ranks().map_err(anyhow::Error::msg)?};
            let hq=if let Some(hv)=harvester.as_ref(){
                let snap=hv.snapshot();
                if let Some(view)=&mut lift_view{
                    dashboard.harvest_data=view.sample(&snap,t0,Instant::now(),best.rank(),last_improvement,lift_reference,seed,
                        reinit.saturating_sub(state.resident_contexts as u64 + bank_refreshes),false);
                }
                dashboard.sync_harvester(m.name(),&snap);
                snap.queued
            }else{0};
            dashboard.budget_states.insert(m.name().into(),time_control.row(m,t,last_improvement,initial.rank(),&gains));
            publish(publi,m,t,kernel,best.rank(),&counters,(t-last_improvement).max(0.0),&policy,selected,&last_ranks,prior,c,time_to_target,&mut progress,&mut dynamics,&arm_kernel,&rank_events,dashboard,&mut previous_sample,&state,hq);
            last_publish=t;
        }
        epoch+=1;
    }
    if let Some(block)=duration_block.take(){
        let prev_ms=duration.train_ms;let record=duration.finish(block,t0.elapsed().as_secs_f64());
        log(duration_log.as_mut().unwrap(),&record)?;
        policy.update_duration(duration.diagnostics(b.quantum),duration.importance(m),duration.train_ms-prev_ms);
    }
    if keep||m==Method::Population{last_ranks=pops.iter().flatten().map(|p|p.g.best_ranks().map_err(anyhow::Error::msg)).collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();}
    else if let Some(p)=single.as_ref(){last_ranks=p.g.best_ranks().map_err(anyhow::Error::msg)?;}
    if launches==0{bail!("trial exhausted budget before any GPU launch");}
    let v0=Instant::now();best.verify().map_err(anyhow::Error::msg)?;verify+=v0.elapsed().as_secs_f64();
    let wall=t0.elapsed().as_secs_f64();
    let mut completion_wall_s=wall;
    let harvest_summary=if let (Some(mut hv),Some(hr))=(harvester.take(),b.harvest_rank){
        if (b.harvest_min..=hr).contains(&best.rank()){hv.submit_batch(std::slice::from_ref(&best),wall);}
        let snap=hv.finish(hr,b.harvest_drain)?;
        let finished_at=Instant::now();
        completion_wall_s=finished_at.duration_since(t0).as_secs_f64();
        if let Some(view)=&mut lift_view{
            dashboard.harvest_data=view.sample(&snap,t0,finished_at,best.rank(),last_improvement,lift_reference,seed,
                reinit.saturating_sub(state.resident_contexts as u64 + bank_refreshes),true);
        }
        dashboard.sync_harvester(m.name(),&snap);
        println!("[harvester / {}] submitted={} tested={} mod4={} lifted_zt={} lifted={} queued={} lift_cpu_s={:.3}",
            m.name(),snap.submitted,snap.tested,snap.mod4_pass,snap.lifted_zt,snap.lifted,snap.queued,snap.lift_cpu_s);
        Some(snap)
    }else{None};
    let mut final_diagnostics=policy.diagnostics();
    if let Some(pool)=&bank{
        final_diagnostics["bank"]=json!({"mode":b.bank_mode,"refreshes":bank_refreshes,"generations":pool.records});
    }
    if let Some(snap)=&harvest_summary{
        final_diagnostics["harvester"]=json!(snap);
        final_diagnostics["harvester"]["verified_zt_per_min"]=json!(60.0*snap.lifted_zt as f64/completion_wall_s);
        final_diagnostics["harvester"]["tests_per_s"]=json!(snap.tested as f64/completion_wall_s);
        final_diagnostics["harvester"]["best_zt_rank"]=json!(snap.buckets.iter().find(|(_,b)|b[3]>0).map(|(&r,_)|r));
    }
    let budget_row=time_control.row(m,wall,last_improvement,initial.rank(),&gains);
    final_diagnostics["time_budget"]=budget_row.clone();
    final_diagnostics["budget_validation"]=time_control.validation.clone();
    final_diagnostics["budget_train_ms"]=json!(time_control.train_ms);
    final_diagnostics["budget_checks"]=json!(time_control.checks);
    dashboard.budget_states.insert(m.name().into(),budget_row);
    final_diagnostics["feature_importance"]=json!(policy.feature_importance());
    final_diagnostics["walker_state"]=json!(effective_state(m,b));
    final_diagnostics["reward_mode"]=json!(b.reward.name());
    final_diagnostics["min_dwell_quanta"]=json!(if keep{b.min_dwell_quanta}else{1});
    final_diagnostics["dwell_mode"]=json!(dwell_mode.name());
    final_diagnostics["joint_mode"]=json!(b.joint_mode.name());
    final_diagnostics["migration_gap"]=json!(b.migration_gap);
    final_diagnostics["max_arms"]=json!(if m==Method::Evolution{b.max_arms}else{32});
    final_diagnostics["selection_decisions"]=json!(dwell.decisions);
    final_diagnostics["held_epochs"]=json!(dwell.held_epochs);
    let local_rows=&policy.history[warm_n..];
    final_diagnostics["reward_events"]=json!({
        "local_gain_epochs":local_rows.iter().filter(|o|o.first_gain_s.is_some()).count(),
        "global_gain_epochs":local_rows.iter().filter(|o|o.global.as_ref().is_some_and(|g|g.first_gain_s.is_some())).count(),
        "near_frontier_only_epochs":local_rows.iter().filter(|o|o.global.as_ref().is_some_and(|g|g.first_gain_s.is_none()&&g.first_near_gain_s.is_some())).count(),
        "positive_labels":local_rows.iter().filter(|o|o.label()==Some(1.0)).count(),
        "reward_sum":local_rows.iter().map(Observation::reward).sum::<f64>()
    });
    final_diagnostics["state"]=json!(state);
    final_diagnostics["estimated_resident_upper_bytes"]=json!(estimated_bytes);
    final_diagnostics["walkers_per_context"]=json!(if m==Method::Population{b.walkers/4}else{b.walkers});
    let outcome=Outcome{completion_wall_s:Some(completion_wall_s),case:c.clone(),method:m,repeat,seed,start_hash,best_hash:scheme_hash(&best),
        best_rank:best.rank(),time_to_target_s:time_to_target,wall_s:wall,kernel_s:kernel,verify_s:verify,train_ms:policy.train_ms+time_control.train_ms,
        launches,flips:counters.flips,reductions:counters.reductions,plus:counters.plus,misses:counters.misses,resets:counters.resets,migrations,reinitializations:reinit,
        observations:policy.history.len().saturating_sub(warm_n),warm_observations:warm_n,attempt,training_sources:sources,diagnostics:final_diagnostics};
    let final_hq=0; // Remaining candidates are no longer queued after the workers join.
    publish(publi,m,wall,kernel,best.rank(),&counters,(wall-last_improvement).max(0.0),&policy,selected,&last_ranks,prior,c,time_to_target,&mut progress,&mut dynamics,&arm_kernel,&rank_events,dashboard,&mut previous_sample,&state,final_hq);
    pretty(&dir.join("controller.json"),&json!({"arms":policy.arms,"observations":policy.history,"diagnostics":outcome.diagnostics,"arm_kernel_s":arm_kernel}))?;
    epochs.sync_all()?;obs_log.sync_all()?;events.sync_all()?;budget_log.sync_all()?;if let Some(f)=duration_log{f.sync_all()?;}if let Some(f)=joint_log{f.sync_all()?;}
    if publi.is_some(){pretty(&trial_dir.join("dashboard.json"),dashboard)?;}
    pretty(&trial_dir.join("result.json"),&outcome)?;
    println!("[{} / {}] completed: rank={} wall={:.2}s kernel={:.2}s target_time={:?}",c.id,m.name(),best.rank(),wall,kernel,time_to_target);
    Ok(outcome)
}
fn use_device(device:u32){std::env::set_var("CUDA_VISIBLE_DEVICES",device.to_string());}
pub fn doctor(device:u32)->Result<()>{
    use_device(device);
    let s=Scheme::naive_in(Format::parse("sw4").map_err(anyhow::Error::msg)?,Ring::ZT);
    for a in core::portfolio(){
        let mut p=Pop::new(&s,a,128,1)?;
        let r=p.g.step(64).map_err(anyhow::Error::msg)?;
        let best=p.g.best_scheme(r.best_walk).map_err(anyhow::Error::msg)?;
        best.verify().map_err(anyhow::Error::msg)?;
        println!("GPU smoke {} rank={} kernel_ms={:.3} kernel_info={:?}",a.label(),best.rank(),r.kernel_ms,p.g.kernel_info());
    }
    let arms=core::portfolio();
    let mut a=Pop::new(&s,arms[0],128,11)?;
    let mut b=Pop::new(&s,arms[1],128,22)?;
    for _ in 0..3{
        for p in [&mut a,&mut b]{
            let r=p.g.step(64).map_err(anyhow::Error::msg)?;
            let best=p.g.best_scheme(r.best_walk).map_err(anyhow::Error::msg)?;
            best.verify().map_err(anyhow::Error::msg)?;
            if best.rank()!=r.best_rank||best.rank()>p.best.rank()||r.counters.flips<p.last.flips{bail!("persistent handle state regression");}
            p.best=best;p.last=r.counters;
        }
    }
    println!("GPU persistent handle smoke: verified both alternating populations");
    Ok(())
}
pub fn start(root:&Path,mut cases:Vec<Case>,methods:Vec<Method>,repeats:u32,history:Option<PathBuf>,mut budget:Budget,context:crate::session::RunContext)->Result<()>{
    use_device(budget.device);
    let root=fs::canonicalize(root)?;
    if cases.iter().any(|c|c.ring!=budget.ring){bail!("campaign cases must share the selected ring");}
    if budget.ring==core::SearchRing::F5 && cases.iter().any(|c|Format::parse(&c.format).is_ok_and(|f|f.dims().into_iter().max().unwrap()>64)){bail!("F5 CUDA factors support at most 64 coordinates");}
    if (!budget.extra_start.is_empty()||budget.reseed_zt) && (cases.len()!=1||methods!=[Method::Static]||history.is_some()){
        bail!("extra-start and reseed-zt require a single cold static case");
    }
    let history=history.map(fs::canonicalize).transpose()?;
    let run=match &budget.run_dir{
        Some(p) if p.is_absolute()=>p.clone(),
        Some(p)=>root.join(p),
        None=>root.join("work/runs").join(format!("ats-{}",telemetry::id())),
    };
    fs::create_dir_all(&run)?;
    if let Some(path)=&budget.paired_data{
        if fs::metadata(path)?.len()>128*1024*1024{bail!("paired dataset exceeds 128 MiB");}
        let bytes=fs::read(path)?;let pinned=run.join("inputs/paired-data.json");
        core::atomic_write(&pinned,&bytes)?;budget.paired_sha256=Some(core::digest(&bytes));budget.paired_data=Some(pinned);
    }
    crate::time_budget::pin(&mut budget,&run)?;
    crate::bank_run::pin(&mut budget,&run,cases.first().and_then(|c|c.seed.as_deref()))?;
    let mut rank_references=BTreeMap::new();
    let mut input_hashes=BTreeMap::new();
    if let Some(bytes)=&context.catalog{core::atomic_write(&run.join("inputs/rank-catalog.json"),bytes)?;}
    for c in &mut cases{
        let s=c.load(&root)?;
        let mut seen=std::collections::HashSet::from([s.fingerprint()]);
        let mut hashes=vec![scheme_hash(&s)];
        for (i,path) in budget.extra_start.iter_mut().enumerate(){
            let mut extra=c.clone();
            extra.seed=Some(fs::canonicalize(&path)?);
            let scheme=extra.load(&root)?;
            if !seen.insert(scheme.fingerprint()){bail!("duplicate extra start {}",path.display());}
            hashes.push(scheme_hash(&scheme));
            *path=run.join("inputs").join(format!("extra-{i:03}.scheme.txt"));
            core::atomic_write(path,scheme.to_text("extra","pinned campaign input").as_bytes())?;
        }
        input_hashes.insert(c.id.clone(),hashes);
        let naive=Scheme::naive_in(s.fmt,s.ring).rank();
        let mut reference=crate::session::rank_reference(&c.format,c.ring,naive,context.catalog.as_deref())?;
        if budget.harvest_rank.is_some(){
            // The lift objective is independent of the finite-field target.
            reference["catalog_zt"]=crate::session::rank_reference(&c.format,core::SearchRing::Zt,naive,context.catalog.as_deref())?["catalog_zt"].clone();
        }
        rank_references.insert(c.format.clone(),reference);
        let path=run.join("inputs").join(format!("{}.scheme.txt",c.id));
        core::atomic_write(&path,s.to_text("start","pinned campaign input").as_bytes())?;
        c.seed=Some(path);
    }
    let manifest=Manifest{schema:1,cases,methods,repeats,budget,history,created_utc:telemetry::now(),source_revision:source_revision(),input_hashes,binary_sha256:Some(binary_digest()?),session:context.session,rank_references,plan:context.plan};
    pretty(&run.join("run.json"),&manifest)?;
    println!("Campaign directory: {}",run.display());
    execute(&root,&run,&manifest)
}
fn check_inputs(manifest:&Manifest,c:&Case,hashes:&[String])->Result<()> {
    match manifest.input_hashes.get(&c.id) {
        Some(expected) if expected==hashes => Ok(()),
        None if hashes.len()==1 && manifest.binary_sha256.is_none() => Ok(()),
        _ => bail!("campaign input digest mismatch for {}", c.id),
    }
}
pub fn resume(root:&Path,run:&Path)->Result<()>{
    let root=fs::canonicalize(root)?;let run=fs::canonicalize(run)?;
    let mut manifest:Manifest=serde_json::from_slice(&fs::read(run.join("run.json"))?)?;
    manifest.budget.validate()?;use_device(manifest.budget.device);
    if manifest.schema!=1||manifest.source_revision!=source_revision(){bail!("resume requires the original source revision");}
    if let Some(digest)=&manifest.binary_sha256 {
        if *digest!=binary_digest()?{bail!("resume requires the original ATS executable");}
    }else if manifest.source_revision=="unknown"{bail!("unidentified legacy build cannot be resumed safely");}
    for (i,path) in manifest.budget.extra_start.iter_mut().enumerate(){
        *path=run.join("inputs").join(format!("extra-{i:03}.scheme.txt"));
    }
    for case in &mut manifest.cases{
        if !mv_protocol::valid_id(&case.id){bail!("invalid case ID");}
        case.seed=Some(run.join("inputs").join(format!("{}.scheme.txt",case.id)));
    }
    for case in &manifest.cases{
        let mut hashes=vec![scheme_hash(&case.load(&root)?)];
        for path in &manifest.budget.extra_start{
            let mut extra=case.clone();
            extra.seed=Some(path.clone());
            hashes.push(scheme_hash(&extra.load(&root)?));
        }
        check_inputs(&manifest,case,&hashes)?;
    }
    if run.join("STOP").exists(){bail!("remove STOP explicitly before resuming");}
    execute(&root,&run,&manifest)
}
fn execute(root:&Path,run:&Path,manifest:&Manifest)->Result<()>{
    if manifest.history.is_some()&&manifest.budget.time_policy.budget_data.is_some(){bail!("budget model requires cold-start policy settings; warm history is incompatible");}
    if manifest.budget.joint_mode!=paired::Mode::Off&&(manifest.methods.iter().any(|m|*m!=Method::FrontierMl)||manifest.history.is_some()){
        bail!("joint mode requires frontier-ml only and no online warm history");
    }
    // One writer per campaign. Kernel-level state is not persisted across process restarts.
    let lock=fs::OpenOptions::new().create(true).read(true).write(true).open(run.join("run.lock"))?;
    #[cfg(unix)]{use std::os::fd::AsRawFd;if unsafe{libc::flock(lock.as_raw_fd(),libc::LOCK_EX|libc::LOCK_NB)}!=0{bail!("campaign is already active");}}
    let spool=if manifest.budget.no_telemetry{None}else{match telemetry::configured_spool(){Ok(p)=>p,Err(e)=>{eprintln!("[MV] disabled: {e}");None}}};
    let _catalog=catalog::LivePublisher::enabled(root,manifest.budget.publish_catalog);
    let mut all=Vec::<Outcome>::new();
    let total=manifest.cases.len().checked_mul(manifest.repeats as usize).and_then(|n|n.checked_mul(manifest.methods.len())).context("plan size overflow")?;
    let plan=manifest.plan.clone().unwrap_or(crate::session::Plan{id:run.file_name().and_then(|n|n.to_str()).context("invalid campaign name")?.into(),total,offset:0});
    plan.row(0,total,0)?;
    for (case_index,c) in manifest.cases.iter().enumerate(){
        let seed=c.load(root)?;let seed_hash=scheme_hash(&seed);
        let lift_reference=manifest.rank_references.get(&c.format).and_then(|v|v["catalog_zt"].as_u64());
        for repeat in 0..manifest.repeats{
            let first=(case_index*manifest.repeats as usize+repeat as usize)*manifest.methods.len();
            let slots=manifest.methods.len();
            let repeat_dir=run.join(&c.id).join(format!("r{repeat:03}"));fs::create_dir_all(&repeat_dir)?;
            let mut order=manifest.methods.clone();
            order.shuffle(&mut StdRng::seed_from_u64(manifest.budget.seed.wrapping_add(repeat as u64)));
            let publisher=spool.as_ref().and_then(|s|{
                let result=(||->Result<Publisher>{
                    let identity=repeat_dir.join("mv-id.json");
                    let eid:String=if identity.is_file(){serde_json::from_slice(&fs::read(&identity)?)?}else{let id=format!("ats-{}",telemetry::id());pretty(&identity,&id)?;id};
                    let b=&manifest.budget;
                    let title=telemetry::trial_title(&c.format,c.start_rank,c.target,&manifest.methods,b.joint_mode.name(),repeat);
                    let title=if c.ring==core::SearchRing::Zt{title}else{format!("{} · {title}",c.ring.name())};
                    let title=if b.harvest_rank.is_some() && c.ring==core::SearchRing::F2{
                        format!("{title} · {} · {} seeds",if b.ternary_only{"ternary"}else{"Hensel"},1+b.extra_start.len())
                    }else{title};
                    let row=json!({"ring":c.ring.name(),"tensor":c.format,"start_rank":c.start_rank,"target_rank":c.target,
                        "policies":manifest.methods.iter().map(|m|m.name()).collect::<Vec<_>>().join(", "),
                        "joint_mode":b.joint_mode.name(),"seed":b.seed.wrapping_add(repeat as u64).to_string(),
                        "budget_s":b.seconds,"quantum_s":b.quantum,"walkers":b.walkers,
                        "walker_state":if let [method]=manifest.methods.as_slice(){effective_state(*method,b).to_string()}else{format!("requested {}",b.walker_state.name())},"reward":b.reward.name(),"repeat":repeat,
                        "migration_gap":b.migration_gap,"catalog_publication":b.publish_catalog,
                        "campaign":run.file_name().and_then(|n|n.to_str()).unwrap_or("unknown")});
                    let mut def=telemetry::trial_definition(&eid,&title,&manifest.methods,&row);
                    let mut initial=Map::new();initial.insert("trial-identity-v2".into(),json!([row]));
                    telemetry::add_search_control(&mut def);
                    if b.bank_mode!="off"{telemetry::add_start_bank(&mut def,&b.bank_mode);}
                    initial.insert("plan-progress".into(),json!([plan.row(first,slots,0)?]));
                    if let Some(session)=&manifest.session{def["session"]=session.clone();}
                    if let Some(reference)=manifest.rank_references.get(&c.format){
                        telemetry::add_rank_reference(&mut def);
                        initial.insert("rank-reference-v2".into(),json!([reference]));
                    }
                    if slots==1 && b.harvest_rank.is_some(){
                        crate::harvest_view::extend(&mut def,c.ring.name(),lift_reference);
                    }
                    if b.ss4.ss4_escape {
                        crate::trap_view::extend(&mut def);
                        if b.ss4.ss4_route_c32 {crate::trap_view::extend_routing(&mut def,b.ss4.ss4_trace_origins,b.ss4.ss4_pivot_mix,b.ss4.ss4_coupled_shift);}
                        if b.ss4.ss4_trace_guard_steps > 0 {crate::trap_view::extend_trace_guard(&mut def);}
                    }
                    if let Ok(sid)=std::env::var("A2_SESSION"){
                        if def["session"].is_object(){def["session"]["id"]=json!(sid);}
                    }
                    if let Ok(rid)=std::env::var("A2_RUN_ID"){
                        if Path::new(".a2").is_dir(){
                            core::atomic_write(Path::new(".a2/visualis-experiment"),format!("{rid} {eid}\n").as_bytes())?;
                        }
                    }
                    Publisher::open_with_initial(s,def,initial)
                })();
                match result{Ok(p)=>Some(p),Err(e)=>{eprintln!("[MV] disabled: {e:#}");None}}
            });
            let mut done=Vec::<Outcome>::new();let mut dashboard=Dashboard::default();
            dashboard.plan_progress=Some(plan.row(first,slots,0)?);
            for method in order{
                let dir=repeat_dir.join(method.name());
                let result=dir.join("result.json");
                let r=if result.is_file(){
                    let r:Outcome=serde_json::from_slice(&fs::read(&result)?)?;
                    let best=Scheme::parse(&fs::read_to_string(dir.join(&r.attempt).join("best.scheme.txt"))?).map_err(anyhow::Error::msg)?;
                    best.verify().map_err(anyhow::Error::msg)?;
                    if r.start_hash!=seed_hash||r.best_hash!=scheme_hash(&best)||best.rank()!=r.best_rank||best.fmt!=seed.fmt||best.ring!=seed.ring||r.case.ring!=c.ring||r.method!=method||r.repeat!=repeat{bail!("invalid completed result {}",result.display());}
                    if dir.join("dashboard.json").is_file(){let saved:Dashboard=serde_json::from_slice(&fs::read(dir.join("dashboard.json"))?)?;dashboard.restore_method(&saved,method.name());}
                    r
                }else{
                    match trial(root,run,&dir,c,method,repeat,&manifest.budget,manifest.history.as_deref(),publisher.as_ref(),&done,&mut dashboard,manifest,lift_reference){
                    Ok(r)=>r,
                    Err(e)=>{
                        let _=pretty(&dir.join("failure.json"),&json!({"error":format!("{e:#}"),"utc":telemetry::now()}));
                        if let Some(p)=&publisher{
                            let mut d=Map::new();d.insert("plan-progress".into(),json!([plan.row(first,slots,done.len())?]));
                            p.emit(d,if run.join("STOP").exists()||Path::new(".a2/stop").exists(){"interrupted"}else{"failed"});
                        }
                        return Err(e);
                    }
                }};
                if manifest.budget.auto_lift && c.ring!=core::SearchRing::Zt && r.diagnostics.get("harvester").is_none() {
                    let attempt_dir=dir.join(&r.attempt);
                    let lift_path=attempt_dir.join("lift.json");
                    let report=if !lift_path.is_file(){
                        let best=crate::export::scheme(&attempt_dir.join("best.scheme.txt"),r.best_rank as u64,&r.best_hash,&c.format,c.ring.engine())?;
                        let rep=crate::lifting::run(root,&best,&attempt_dir,manifest.budget.publish_catalog,manifest.budget.f3_quad,manifest.budget.hensel_attempts,
                            json!({"source_revision":manifest.source_revision,"campaign":run.file_name().and_then(|n|n.to_str()),
                                "case":c.id,"repeat":repeat,"policy":method.name(),"seed":r.seed}))?;
                        println!("[lift] {}",rep);
                        Some(rep)
                    }else{
                        serde_json::from_slice(&fs::read(&lift_path)?).ok()
                    };
                    if let Some(rep)=report{
                        if !dashboard.lift_by_method.contains_key(method.name()){
                            dashboard.apply_post_lift(method.name(),r.best_rank,&rep,r.wall_s,r.resets,r.reductions,0);
                            if publisher.is_some(){pretty(&dir.join("dashboard.json"),&dashboard)?;}
                        }
                    }
                }
                done.push(r.clone());all.push(r);
                pretty(&run.join("summary.json"),&all)?;
                dashboard.plan_progress=Some(plan.row(first,slots,done.len())?);
                if let Some(p)=&publisher{
                    let mut d=Map::new();
                    d.insert("summary".into(),json!(done.iter().map(Outcome::row).collect::<Vec<_>>()));
                    d.insert("target-cost".into(),target_rows(&done,None));dashboard.datasets(&mut d);
                    // Durable trial result exists; count it even if the next trial fails.
                    p.emit(d,if done.len()==slots{"completed"}else{"running"});
                }
            }
        }
    }
    let mut report=String::from("# Adaptive Tensor Search results\n\nBest and target time refer to the search ring. Completion includes final harvest processing.\n\n| Case | Ring | Repeat | Policy | Start | Best | Target | Search s | Completion s | Kernel s | Target s | Best harvested Z_T |\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &all {
        let completion=r.completion_wall_s.map(|t|format!("{t:.3}")).unwrap_or_else(||"—".into());
        let target=r.time_to_target_s.map(|t|format!("{t:.3}")).unwrap_or_else(||"censored".into());
        let zt=r.diagnostics["harvester"]["best_zt_rank"].as_u64().map(|rank|rank.to_string()).unwrap_or_else(||"—".into());
        report.push_str(&format!("| {} | {} | {} | {} | {} | {} | {} | {:.3} | {completion} | {:.3} | {target} | {zt} |\n",
            r.case.id,r.case.ring.name(),r.repeat,r.method.name(),r.case.start_rank,r.best_rank,r.case.target,r.wall_s,r.kernel_s));
    }
    core::atomic_write(&run.join("summary.md"),report.as_bytes())?;
    println!("Completed {} trials. Results: {}",all.len(),run.join("summary.md").display());Ok(())
}

/// Collect matched episodes using identical verified input and RNG seed for every arm.
/// Horizon snapshots are nested within a single four-second (at q=0.5) trajectory.
pub fn collect_paired(root:&Path,config:paired::Collection,formats:Vec<Format>)->Result<()>{
    use_device(config.device);
    let root=fs::canonicalize(root)?;
    let out=if config.out.is_absolute(){config.out.clone()}else{root.join(&config.out)};
    let partial=out.with_extension("partial.json");
    if out==partial||out.exists()||partial.exists(){bail!("paired output or partial file already exists");}
    let _catalog=catalog::LivePublisher::enabled(&root,!config.no_publish_catalog);
    let collection_id=format!("ats-paired-{}",telemetry::id());
    let start=Instant::now();
    let mut ds=paired::Dataset{schema:1,complete:false,source_revision:source_revision(),created_utc:telemetry::now(),
        config:config.clone(),groups:vec![],wall_s:0.0,kernel_s:0.0};
    let publisher=if config.no_telemetry{None}else{match telemetry::configured_spool(){
        Ok(Some(spool))=>match {let mut d=telemetry::paired_definition(&collection_id);if let Some(session)=&config.session{d["session"]=session.clone();}Publisher::open_definition(&spool,d)}{Ok(p)=>Some(p),Err(e)=>{eprintln!("[MV] disabled: {e:#}");None}},
        Ok(None)=>None,Err(e)=>{eprintln!("[MV] disabled: {e:#}");None}
    }};
    let lineage=core::portfolio();
    let mut progress=vec![];let mut last=-30.0;let mut rollouts=0usize;let mut positive=0usize;
    let result=(||->Result<()>{
        for fmt in formats{
            let naive=Scheme::naive_in(fmt,Ring::ZT);naive.verify().map_err(anyhow::Error::msg)?;
            let mut input=naive.clone();let mut catalog_rank=naive.rank();
            for index in 0..config.groups_per_format{
                if index%3==0{input=naive.clone();}
                let seed=config.seed.wrapping_add(ds.groups.len() as u64);
                let mut arms=paired::extended_portfolio(config.min_mode_overlap,&config.extra_arm)?;arms.shuffle(&mut StdRng::seed_from_u64(seed^0x504149524544));
                let mut group=paired::Group{format:fmt.to_string(),index,seed,input:input.to_text("ats","paired input"),input_hash:paired::hash(&input),rollouts:vec![]};
                for arm in arms{
                    let t=Instant::now();let mut pop=Pop::new(&input,arm,config.walkers,seed)?;
                    let mut kernel=0.0;let mut count=Count::default();let mut snapshots=vec![];
                    for q in 1..=8{
                        let epoch=if q==1{t}else{Instant::now()};let mut launched=false;let mut steps=config.launch_steps;
                        while !launched||epoch.elapsed().as_secs_f64()<config.quantum{
                            let r=pop.g.step(steps).map_err(anyhow::Error::msg)?;
                            launched=true;let ks=f64::from(r.kernel_ms)/1000.0;kernel+=ks;
                            count.add_delta(r.counters,pop.last);pop.last=r.counters;
                            if ks>0.25{steps=((steps as f64*0.15/ks) as u64).max(1);}
                            else if ks<0.05{steps=steps.saturating_mul(2).min(config.launch_steps);}
                            if r.best_rank<pop.best.rank(){
                                let best=pop.g.best_scheme(r.best_walk).map_err(anyhow::Error::msg)?;
                                best.verify().map_err(anyhow::Error::msg)?;
                                if best.rank()!=r.best_rank{bail!("paired GPU rank mismatch");}
                                if !config.no_publish_catalog&&best.rank()<catalog_rank{
                                    let provenance=json!({"source_revision":ds.source_revision,"campaign":collection_id,"format":fmt.to_string(),
                                        "policy":"collect-paired","group":index,"seed":seed,"arm":arm,"start_rank":input.rank(),"start_hash":group.input_hash,
                                        "rollout_wall_s":t.elapsed().as_secs_f64(),"rollout_kernel_s":kernel,"budget":catalog::public_budget(json!(config))});
                                    match catalog::enqueue(&root,&best,provenance){Ok(_)=>catalog_rank=best.rank(),Err(e)=>eprintln!("[catalog] could not queue paired rank {}: {e:#}",best.rank())}
                                }
                                pop.best=best;
                            }
                        }
                        if paired::QUANTA.contains(&q){
                            snapshots.push(paired::Snapshot{quanta:q,wall_s:t.elapsed().as_secs_f64(),kernel_s:kernel,flips:count.flips,
                                rank:pop.best.rank(),scheme:pop.best.to_text("ats","paired verified horizon")});
                        }
                    }
                    positive+=snapshots.iter().filter(|r|r.rank<input.rank()).count();
                    ds.kernel_s+=kernel;rollouts+=1;group.rollouts.push(paired::Rollout{arm,snapshots});
                    let wall=start.elapsed().as_secs_f64();
                    if wall-last>=30.0{
                        progress.push(json!({"wall_s":wall,"kernel_s":ds.kernel_s,"groups":ds.groups.len(),"rollouts":rollouts,"positive_horizons":positive}));
                        if let Some(p)=&publisher{let mut map=Map::new();map.insert("paired-progress".into(),json!(progress));p.emit(map,"running");}last=wall;
                    }
                }
                // Resolve equal-rank winners by actual rollout order, matching the loader.
                let best=group.rollouts.iter().filter(|r|lineage.contains(&r.arm)).filter_map(|r|r.snapshots.last()).min_by_key(|r|r.rank).context("empty paired group")?;
                let winner=paired::checked(&best.scheme,fmt)?;
                println!("[paired] {} group {} rank {} -> {}",fmt,index,input.rank(),winner.rank());
                input=winner;ds.groups.push(group);ds.wall_s=start.elapsed().as_secs_f64();
                core::atomic_write(&partial,&serde_json::to_vec(&ds)?)?;
            }
        }
        ds.complete=true;ds.wall_s=start.elapsed().as_secs_f64();
        core::atomic_write(&out,&serde_json::to_vec(&ds)?)?;fs::remove_file(&partial)?;
        println!("Paired dataset: {} groups, {} rollouts, wall {:.3}s, kernel {:.3}s: {}",ds.groups.len(),rollouts,ds.wall_s,ds.kernel_s,out.display());
        Ok(())
    })();
    if let Some(p)=&publisher{progress.push(json!({"wall_s":start.elapsed().as_secs_f64(),"kernel_s":ds.kernel_s,"groups":ds.groups.len(),"rollouts":rollouts,"positive_horizons":positive}));let mut map=Map::new();map.insert("paired-progress".into(),json!(progress));p.emit(map,if result.is_ok(){"completed"}else{"failed"});}
    result
}

#[cfg(test)]
mod telemetry_tests{
    use super::*;
    #[test]fn lift_stats_isolated_per_method_and_final_point_appended(){
        let mut dash=Dashboard::default();
        dash.run_kpis=Some(json!({"best_rank":47,"best_lifted_rank":null,"best_maxden":null,"flips_per_s":10.0,"flips_exact":"100","resets":2,"reductions":3,"tested":0,"mod4_pass":0,"lifted":0,"harvest_queued":0,"a2_run_id":"-"}));
        let static_rep=json!({"input_ring":"F3","status":"verified","witness_ring":"Q","diagnostics":{"support_mod_p2":true,"full_mod_p2":false,"exact_zt":false,"max_den":4}});
        let ctx_rep=json!({"input_ring":"F3","status":"no_lift","diagnostics":{"support_mod_p2":false,"full_mod_p2":false,"exact_zt":false}});
        let neural_rep=json!({"input_ring":"F3","status":"verified","witness_ring":"ZT","diagnostics":{"support_mod_p2":true,"full_mod_p2":false,"exact_zt":true,"max_den":1}});
        dash.apply_post_lift("static",47,&static_rep,5.0,2,3,0);
        assert_eq!(dash.method_lift("static"),(Some(47),Some(4)));
        assert_eq!(dash.method_lift("contextual"),(None,None));
        dash.apply_post_lift("contextual",48,&ctx_rep,6.0,4,1,0);
        assert_eq!(dash.method_lift("contextual"),(None,None));
        assert!(dash.dynamics.get("contextual").is_none());
        dash.apply_post_lift("neural",49,&neural_rep,7.0,1,5,0);
        assert_eq!(dash.method_lift("neural"),(Some(49),Some(1)));
        // Final lifted points exist only for methods that actually lifted, with their own ranks.
        assert_eq!(dash.dynamics["static"].last().unwrap()["lifted_rank"],47);
        assert_eq!(dash.dynamics["neural"].last().unwrap()["lifted_rank"],49);
        let mut ds=Map::new();
        dash.datasets(&mut ds);
        assert_eq!(ds["dynamics-v1-static"][0]["lifted_rank"],47);
        assert_eq!(ds["dynamics-v1-neural"][0]["lifted_rank"],49);
        assert!(!ds.contains_key("dynamics-v1-contextual"));
        let agg=dash.aggregate_lift();
        assert_eq!((agg.tested,agg.mod4_pass,agg.lifted,agg.best_lifted_rank,agg.best_maxden),(3,2,2,Some(47),Some(4)));
    }
    #[test]fn f2_general_mod4_distinct_from_ternary_and_f5_mod25_tracked(){
        let mut lt=LiftTotals::default();
        // F2 where general mod-4 passes but ternary mod-4 fails.
        let f2_gen_only=json!({"input_ring":"F2","status":"no_lift","diagnostics":{"general_mod4":true,"ternary_mod4":false}});
        lt.record_at(51,&f2_gen_only,"2026-12-20T19:00:00.000Z".into(),0);
        // F2 where legacy report omits general_mod4: must NOT fall back to ternary_mod4.
        let f2_missing_gen=json!({"input_ring":"F2","status":"no_lift","diagnostics":{"ternary_mod4":true}});
        lt.record_at(52,&f2_missing_gen,"2026-12-20T19:00:01.000Z".into(),0);
        // F5 mod-25 pass lifting to Q.
        let f5_ok=json!({"input_ring":"F5","status":"verified","witness_ring":"Q","diagnostics":{"support_mod_p2":true,"full_mod_p2":false,"exact_zt":false,"max_den":5}});
        lt.record_at(26,&f5_ok,"2026-12-20T19:00:02.000Z".into(),3);
        assert_eq!((lt.tested,lt.mod4_pass,lt.lifted),(3,2,1));
        assert_eq!(lt.buckets[&51],[1,1,0,0,0]);
        assert_eq!(lt.buckets[&52],[1,0,1,0,0]);
        assert_eq!(lt.buckets[&26],[1,1,0,0,1]);
        assert_eq!(lt.funnel.last().unwrap()["harvest_queued"],3);
    }
    #[test]fn resume_restores_kpis_lift_and_dynamics_without_double_count(){
        let mut original=Dashboard::default();
        original.run_kpis=Some(json!({"best_rank":26,"best_lifted_rank":null,"best_maxden":null,"flips_per_s":50.0,"flips_exact":"500","resets":1,"reductions":9,"tested":0,"mod4_pass":0,"lifted":0,"harvest_queued":0,"a2_run_id":"run-1"}));
        let rep=json!({"input_ring":"F5","status":"verified","witness_ring":"Q","diagnostics":{"support_mod_p2":true,"full_mod_p2":false,"exact_zt":false,"max_den":4}});
        original.apply_post_lift("static",26,&rep,2.0,1,9,0);
        let serialized=serde_json::to_vec(&original).unwrap();
        let saved:Dashboard=serde_json::from_slice(&serialized).unwrap();
        let mut resumed=Dashboard::default();
        resumed.restore_method(&saved,"static");
        assert_eq!(resumed.run_kpis.as_ref().unwrap()["best_lifted_rank"],26);
        assert_eq!(resumed.run_kpis.as_ref().unwrap()["a2_run_id"],"run-1");
        assert_eq!(resumed.dynamics["static"].len(),1);
        assert_eq!(resumed.dynamics["static"][0]["lifted_rank"],26);
        assert!(resumed.lift_by_method.contains_key("static"));
        // Simulate resume guard: do not re-record already restored method.
        if !resumed.lift_by_method.contains_key("static"){
            resumed.apply_post_lift("static",26,&rep,2.0,1,9,0);
        }
        assert_eq!(resumed.aggregate_lift().tested,1);
        assert_eq!(resumed.aggregate_lift().lifted,1);
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn isolated_gpu_harvest_round_trip() -> Result<()> {
    use clap::Parser;
    let root=std::env::temp_dir().join(format!("ats-roundtrip-{}",telemetry::id()));
    fs::create_dir(&root)?;
    let args=crate::Cli::try_parse_from(["ats","search","--ring","f2","--format","2x2x2",
        "--seconds","1","--quantum","0.25","--walkers","128","--no-telemetry",
        "--harvest-rank","8","--harvest-every","20","--worker-mod4","--ternary-only",
        "--lift-threads","1","--harvest-drain","1","--no-publish-catalog"])?;
    let crate::Cmd::Search{mut budget,..}=args.cmd else{unreachable!()};
    budget.publish_catalog=false;
    budget.validate()?;
    let case=Case{id:"custom".into(),suite:"test".into(),ring:core::SearchRing::F2,
        format:"2x2x2".into(),start_rank:8,target:7,seed:None};
    let context=crate::session::RunContext{session:None,catalog:None,plan:None};
    start(&root,vec![case],vec![Method::Static],1,None,budget,context)?;
    let run=fs::read_dir(root.join("work/runs"))?.next().unwrap()?.path();
    let result:Vec<Outcome>=serde_json::from_slice(&fs::read(run.join("summary.json"))?)?;
    let r=&result[0];
    let completion=r.completion_wall_s.unwrap();
    assert!(completion>=r.wall_s);
    let snap=&r.diagnostics["harvester"];
    assert_eq!(snap["persistence"]["failures"],0);
    assert!(snap["lifted_zt"].as_u64().unwrap()>0);
    let per_min=60.0*snap["lifted_zt"].as_f64().unwrap()/completion;
    assert!((snap["verified_zt_per_min"].as_f64().unwrap()-per_min).abs()<1e-8);
    assert_eq!(r.diagnostics["walker_state"],"continuous");
    crate::export::export(&run,&root.join("compact"),false)?;
    assert!(root.join("compact/trials/custom/r000/static/best-zt.scheme.txt").is_file());
    resume(&root,&run)?;
    let mut m:Manifest=serde_json::from_slice(&fs::read(run.join("run.json"))?)?;
    m.binary_sha256=Some("incorrect".into());
    pretty(&run.join("run.json"),&m)?;
    assert!(resume(&root,&run).unwrap_err().to_string().contains("executable"));
    fs::remove_dir_all(&root)?;
    Ok(())
}
