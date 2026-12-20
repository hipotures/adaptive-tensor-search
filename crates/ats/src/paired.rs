//! Matched fresh-start experiments and frozen cross-family action selection.
use crate::{core::{self,Arm,CONTEXT},policy::{FeatureImportance,Method,FEATURE_NAMES}};
use anyhow::{bail,Context,Result};
use ats_ml::RidgeRegressor;
use fmm::scheme::{Format,Ring,Scheme};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::{collections::BTreeSet,path::Path};

pub const QUANTA:[usize;4]=[1,2,4,8];
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize,clap::ValueEnum)]
#[serde(rename_all="kebab-case")]
pub enum Mode{#[default] Off,Random,Learned}
impl Mode{pub fn name(self)->&'static str{match self{Self::Off=>"off",Self::Random=>"random",Self::Learned=>"learned"}}}
#[derive(Clone,Debug,Serialize,Deserialize,clap::Args)]
pub struct Collection{
    #[arg(long,default_value="kk5,sw4,ul5,ug5")]
    pub formats:String,
    #[arg(long,default_value_t=6)]
    pub groups_per_format:usize,
    #[arg(long,default_value_t=0.5)]
    pub quantum:f64,
    #[arg(long,default_value_t=4096)]
    pub walkers:u32,
    #[arg(long,default_value_t=2000)]
    pub launch_steps:u64,
    #[arg(long,default_value_t=1000)]
    pub seed:u64,
    #[arg(long,default_value_t=0)]
    pub device:u32,
    #[arg(long)]
    pub no_telemetry:bool,
    /// Include the Static Advanced configuration with Min Mode Overlap enabled.
    #[arg(long)]
    #[serde(default)]
    pub min_mode_overlap: bool,
    /// Append explicitly specified ZT arms (flags:slack:plateau).
    #[arg(long, value_parser=parse_arm)]
    #[serde(default)]
    pub extra_arm: Vec<Arm>,
    /// Explicitly disable live record publication during collection.
    #[arg(long)]
    #[serde(default)]
    pub no_publish_catalog:bool,
    #[arg(skip)]
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub session:Option<Value>,
    #[arg(long)]
    pub out:std::path::PathBuf,
}
pub fn portfolio(min_mode_overlap: bool) -> Vec<Arm> {
    let mut arms = core::portfolio();
    if min_mode_overlap {
        let base = arms[1];
        arms.push(Arm { flags: base.flags | 8192, ..base });
    }
    arms
}

pub fn parse_arm(value: &str) -> Result<Arm> {
    let parts: Vec<_> = value.split(':').collect();
    if parts.len() != 3 { bail!("arm must use flags:slack:plateau"); }
    let arm = Arm { flags: parts[0].parse()?, slack: parts[1].parse()?, plateau: parts[2].parse()? };
    if !arm.valid(Ring::ZT) { bail!("invalid ZT arm: {value}"); }
    Ok(arm)
}

pub fn extended_portfolio(min_mode_overlap: bool, extra: &[Arm]) -> Result<Vec<Arm>> {
    let mut arms = portfolio(min_mode_overlap);
    for &arm in extra {
        if !arm.valid(Ring::ZT) || arms.contains(&arm) { bail!("invalid or duplicate extra arm: {}", arm.label()); }
        arms.push(arm);
    }
    if arms.len() > 32 { bail!("joint portfolio cannot exceed 32 arms"); }
    Ok(arms)
}

impl Collection{
    pub fn validate(&self)->Result<Vec<Format>>{
        if !(3..=100).contains(&self.groups_per_format)||!self.quantum.is_finite()||!(0.25..=5.0).contains(&self.quantum)
            ||!(128..=65536).contains(&self.walkers)||self.walkers%4!=0||!(1..=200000).contains(&self.launch_steps){bail!("invalid paired collection budget");}
        extended_portfolio(self.min_mode_overlap, &self.extra_arm)?;
        let mut families=BTreeSet::new();let mut formats=vec![];
        for name in self.formats.split(','){
            let f=Format::parse(name).map_err(anyhow::Error::msg)?;
            if !matches!(f,Format::Struct(..)|Format::UpperTri(_)){bail!("paired collection currently requires square structured tensors");}
            if !families.insert(family(&f.to_string())){bail!("one format per tensor family in collection");}
            formats.push(f);
        }
        if !(3..=16).contains(&formats.len()){bail!("collect 3–16 distinct tensor families");}
        Ok(formats)
    }
}
pub fn family(s:&str)->String{
    let f:String=s.chars().take_while(|c|!c.is_ascii_digit()).collect();
    match f.as_str(){"ut"=>"uu".into(),"gt"=>"ug".into(),_=>f}
}
pub fn hash(s:&Scheme)->String{core::digest(s.to_text("ats","canonical serialization").as_bytes())}
pub fn checked(text:&str,fmt:Format)->Result<Scheme>{
    let s=Scheme::parse(text).map_err(anyhow::Error::msg)?;
    if s.fmt!=fmt||s.ring!=Ring::ZT{bail!("paired scheme format/ring mismatch");}
    s.verify().map_err(anyhow::Error::msg)?;Ok(s)
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Snapshot{pub quanta:usize,pub wall_s:f64,pub kernel_s:f64,pub flips:u64,pub rank:usize,pub scheme:String}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Rollout{pub arm:Arm,pub snapshots:Vec<Snapshot>}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Group{pub format:String,pub index:usize,pub seed:u64,pub input:String,pub input_hash:String,pub rollouts:Vec<Rollout>}
#[derive(Debug,Serialize,Deserialize)]
pub struct Dataset{
    pub schema:u32,pub complete:bool,pub source_revision:String,pub created_utc:String,
    pub config:Collection,pub groups:Vec<Group>,pub wall_s:f64,pub kernel_s:f64,
}
const ACTION_DIMS:usize=core::FLAG_BITS+2;
const BASE_ACTION:usize=ACTION_DIMS+1;
const INTERACTIONS:usize=5;
fn action_features(s:&Scheme,arm:Arm,seconds:f64)->Vec<f64>{
    let initial=Scheme::naive_in(s.fmt,Ring::ZT).rank();
    let x=core::context(s,initial,0,0.0,0.0,0.0);
    let mut a=core::features(&x,arm)[CONTEXT..].to_vec();
    let z=seconds.ln_1p();a.push(z);
    let context=[x[3],(x[5]+x[6]+x[7])/3.0,(x[8]+x[9]+x[10])/3.0,x[11],(x[0]+x[1]+x[2])/3.0];
    let mut v=a.clone();
    for c in context{v.extend(a.iter().map(|x|x*c));}
    v.extend(a[..ACTION_DIMS].iter().map(|x|x*z));
    v
}
struct Matched{family:String,x:Vec<Vec<f64>>,rates:Vec<f64>,scores:Vec<f64>}
fn matched(g:&Group,quantum:f64,collected:&[Arm],selected:usize)->Result<Matched>{
    let fmt=Format::parse(&g.format).map_err(anyhow::Error::msg)?;
    let input=checked(&g.input,fmt)?;
    if hash(&input)!=g.input_hash||g.rollouts.len()!=collected.len(){bail!("invalid paired input hash or incomplete arm group");}
    let mut rates=vec![0.0;collected.len()*QUANTA.len()];let mut xs=vec![vec![];rates.len()];let mut seen=BTreeSet::new();
    for rollout in &g.rollouts{
        let arm=collected.iter().position(|a|*a==rollout.arm).context("unknown paired arm")?;
        if !seen.insert(arm)||rollout.snapshots.len()!=4{bail!("duplicate or incomplete rollout");}
        let (mut rank,mut wall,mut kernel,mut flips)=(input.rank(),0.0,0.0,0);
        for (i,snap) in rollout.snapshots.iter().enumerate(){
            let q=QUANTA[i];
            if snap.quanta!=q||!snap.wall_s.is_finite()||snap.wall_s+1e-8<q as f64*quantum||snap.wall_s<=wall
                ||!snap.kernel_s.is_finite()||snap.kernel_s<=kernel||snap.kernel_s>snap.wall_s+0.01||snap.flips<flips||snap.rank>rank{bail!("invalid paired horizon accounting");}
            let witness=checked(&snap.scheme,fmt)?;
            if witness.rank()!=snap.rank{bail!("paired rank mismatch");}
            let j=arm*4+i;
            xs[j]=action_features(&input,rollout.arm,q as f64*quantum);
            rates[j]=input.rank().saturating_sub(snap.rank) as f64/snap.wall_s;
            (rank,wall,kernel,flips)=(snap.rank,snap.wall_s,snap.kernel_s,snap.flips);
        }
    }
    rates.truncate(selected * QUANTA.len());
    xs.truncate(rates.len());
    let peak=rates.iter().copied().fold(0.0,f64::max);
    let scores=rates.iter().map(|v|if peak>0.0{v/peak}else{0.0}).collect();
    Ok(Matched{family:family(&g.format),x:xs,rates,scores})
}
fn fit(groups:&[&Matched])->RidgeRegressor{
    let mut x=vec![];let mut y=vec![];
    for g in groups{
        let actions=g.x.len() as f64;
        let mut mean=vec![0.0;g.x[0].len()];
        for row in &g.x{for (m,v) in mean.iter_mut().zip(row){*m+=v/actions;}}
        let avg=g.scores.iter().sum::<f64>()/actions;
        for (row,&score) in g.x.iter().zip(&g.scores){
            x.push(row.iter().zip(&mean).map(|(a,b)|a-b).collect::<Vec<_>>());y.push(score-avg);
        }
    }
    RidgeRegressor::fit(&x.iter().map(Vec::as_slice).collect::<Vec<_>>(),&y,30.0)
}
fn argmax(values:impl Iterator<Item=(usize,f64)>)->usize{
    values.max_by(|a,b|a.1.total_cmp(&b.1).then_with(||b.0.cmp(&a.0))).unwrap().0
}
fn validate_fit(groups:&[Matched],arms:&[Arm])->(Option<RidgeRegressor>,Value){
    let families:BTreeSet<_>=groups.iter().map(|g|g.family.as_str()).collect();
    if families.len()<3{return (None,json!({"accepted":false,"reason":"fewer than three eligible training families"}));}
    let actions=arms.len()*QUANTA.len();
    let mut folds=vec![];let mut ml=0.0;let mut fixed=0.0;let mut random=0.0;let mut n=0usize;
    for family in families{
        let train:Vec<_>=groups.iter().filter(|g|g.family!=family).collect();
        let val:Vec<_>=groups.iter().filter(|g|g.family==family).collect();
        let model=fit(&train);
        let best_fixed=argmax((0..actions).map(|j|(j,train.iter().map(|g|g.scores[j]).sum())));
        let mut a=0.0;let mut b=0.0;let mut c=0.0;let mut ar=0.0;let mut br=0.0;let mut cr=0.0;
        for g in &val{
            let j=argmax(g.x.iter().enumerate().map(|(i,x)|(i,model.predict_one(x))));
            a+=g.scores[j];b+=g.scores[best_fixed];c+=g.scores.iter().sum::<f64>()/actions as f64;
            ar+=g.rates[j];br+=g.rates[best_fixed];cr+=g.rates.iter().sum::<f64>()/actions as f64;
        }
        let count=val.len() as f64;
        folds.push(json!({"held_out_family":family,"groups":val.len(),"model_score":a/count,"fixed_score":b/count,"random_score":c/count,
            "model_rank_gain_per_s":ar/count,"fixed_rank_gain_per_s":br/count,"random_rank_gain_per_s":cr/count,
            "fixed_arm":arms[best_fixed/4],"fixed_quanta":QUANTA[best_fixed%4]}));
        ml+=a;fixed+=b;random+=c;n+=val.len();
    }
    let count=n.max(1) as f64;
    let accepted=ml>fixed+1e-9&&ml>random+1e-9;
    let model=accepted.then(||fit(&groups.iter().collect::<Vec<_>>()));
    (model,json!({"accepted":accepted,"groups":n,"model_score":ml/count,"fixed_score":fixed/count,"random_score":random/count,"folds":folds,
        "metric":"mean within-group fraction of best observed rank-gain rate"}))
}
pub struct Controller{
    pub mode:Mode,pub arms:Vec<Arm>,rng:StdRng,model:Option<RidgeRegressor>,validation:Value,
    pub train_ms:f64,pub load_s:f64,choices:[u64;4],model_choices:u64,random_choices:u64,
}
impl Controller{
    pub fn new(mode:Mode,seed:u64,min_mode_overlap:bool)->Self{
        Self{mode,arms:portfolio(min_mode_overlap),rng:StdRng::seed_from_u64(seed^0x5041495245444d4c),model:None,validation:Value::Null,
            train_ms:0.0,load_s:0.0,choices:[0;4],model_choices:0,random_choices:0}
    }
    pub fn load(&mut self,path:&Path,expected:&str,target:&str,quantum:f64,walkers:u32,steps:u64)->Result<()>{
        let t=std::time::Instant::now();
        if std::fs::metadata(path)?.len()>128*1024*1024{bail!("paired dataset exceeds 128 MiB");}
        let bytes=std::fs::read(path)?;
        if core::digest(&bytes)!=expected{bail!("paired dataset digest mismatch");}
        let ds:Dataset=serde_json::from_slice(&bytes)?;
        let formats=ds.config.validate()?;
        let collected=extended_portfolio(ds.config.min_mode_overlap, &ds.config.extra_arm)?;
        if !collected.starts_with(&self.arms){bail!("paired dataset lacks the requested portfolio");}
        if ds.schema!=1||!ds.complete||ds.groups.len()!=formats.len()*ds.config.groups_per_format||!ds.wall_s.is_finite()||ds.wall_s<=0.0
            ||!ds.kernel_s.is_finite()||ds.kernel_s<=0.0||ds.kernel_s>ds.wall_s+0.01
            ||(ds.config.quantum-quantum).abs()>1e-9||ds.config.walkers!=walkers||ds.config.launch_steps!=steps{bail!("paired dataset incomplete or budget incompatible");}
        let lineage=core::portfolio();
        let mut groups=vec![];let mut excluded=0;let mut seen=BTreeSet::new();let mut kernel=0.0;
        for (i,g) in ds.groups.iter().enumerate(){
            let fmt=formats[i/ds.config.groups_per_format];
            if g.format!=fmt.to_string()||g.index!=i%ds.config.groups_per_format
                ||g.seed!=ds.config.seed.wrapping_add(i as u64)||!seen.insert((g.format.clone(),g.index)){bail!("paired group lineage mismatch");}
            let expected_input=if g.index%3==0{Scheme::naive_in(fmt,Ring::ZT)}else{
                let prev=&ds.groups[i-1];
                let best=prev.rollouts.iter().filter(|r|lineage.contains(&r.arm)).filter_map(|r|r.snapshots.last()).min_by_key(|r|r.rank).context("empty previous group")?;
                checked(&best.scheme,fmt)?
            };
            if hash(&expected_input)!=g.input_hash{bail!("paired checkpoint not derived from declared naive lineage");}
            let row=matched(g,quantum,&collected,self.arms.len())?;
            kernel+=g.rollouts.iter().map(|r|r.snapshots.last().unwrap().kernel_s).sum::<f64>();
            if row.family==family(target){excluded+=1;}else{groups.push(row);}
        }
        if (kernel-ds.kernel_s).abs()>1e-5*kernel.max(1.0){bail!("paired collection kernel accounting mismatch");}
        if groups.iter().map(|g|&g.family).collect::<BTreeSet<_>>().len()<3{bail!("need three eligible families after excluding target and isomorphic twins");}
        self.load_s=t.elapsed().as_secs_f64();
        let t=std::time::Instant::now();
        let (model,mut validation)=validate_fit(&groups,&self.arms);self.model=model;
        self.train_ms=t.elapsed().as_secs_f64()*1000.0;
        validation["dataset_sha256"]=json!(expected);
        validation["collection_wall_s"]=json!(ds.wall_s);validation["collection_kernel_s"]=json!(ds.kernel_s);
        validation["collection_revision"]=json!(ds.source_revision);validation["excluded_target_groups"]=json!(excluded);
        validation["excluded_family"]=json!(family(target));self.validation=validation;
        Ok(())
    }
    pub fn choose(&mut self,s:&Scheme,quantum:f64,remaining:f64)->(usize,usize,Value){
        assert_ne!(self.mode,Mode::Off);
        let allowed:Vec<_>=(0..self.arms.len()*QUANTA.len()).filter(|j|QUANTA[j%4]==1||QUANTA[j%4] as f64*quantum<=remaining).collect();
        let (j,reason)=if self.model.is_some()&&!self.rng.gen_bool(0.2){
            let model=self.model.as_ref().unwrap();
            (argmax(allowed.iter().map(|&j|(j,model.predict_one(&action_features(s,self.arms[j/4],QUANTA[j%4] as f64*quantum))))),"model")
        }else{(allowed[self.rng.gen_range(0..allowed.len())],if self.mode==Mode::Random{"random-control"}else if self.model.is_some(){"exploration"}else{"rejected-fallback"})};
        self.choices[j%4]+=1;
        if reason=="model"{self.model_choices+=1;}else{self.random_choices+=1;}
        (j/4,QUANTA[j%4],json!({"arm":self.arms[j/4],"quanta":QUANTA[j%4],"reason":reason,"incumbent_rank":s.rank(),"incumbent_hash":hash(s)}))
    }
    pub fn diagnostics(&self)->Value{
        json!({"mode":self.mode.name(),"actions":self.arms.len()*QUANTA.len(),"model_active":self.model.is_some(),"validation":self.validation,"load_verify_s":self.load_s,"train_ms":self.train_ms,
            "model_choices":self.model_choices,"random_choices":self.random_choices,"duration_choices":self.choices})
    }
    pub fn importance(&self,m:Method)->Vec<FeatureImportance>{
        let Some(model)=&self.model else{return vec![]};
        let mut weights=[0.0;BASE_ACTION];
        for (i,w) in model.weights.iter().enumerate(){
            let j=if i<BASE_ACTION*(1+INTERACTIONS){i%BASE_ACTION}else{i-BASE_ACTION*(1+INTERACTIONS)};
            weights[j]+=w.abs();
        }
        let total=weights.iter().sum::<f64>();
        FEATURE_NAMES[CONTEXT..].iter().copied().chain(["dwell_duration"]).zip(weights).map(|(name,v)|FeatureImportance{
            policy:m.name().into(),model:format!("{} / Paired Ridge",m.name()),feature:name.into(),share_pct:if total>0.0{100.0*v/total}else{0.0},
            raw_score:v,metric:"grouped absolute standardized action and interaction coefficients".into(),group:"action".into()
        }).collect()
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn rejects_isomorphic_family_leakage(){assert_eq!(family("ut6"),family("uu5"));assert_eq!(family("gt7"),family("ug5"));assert_ne!(family("ww5"),family("kk5"));}
    #[test]fn centered_group_training_and_family_holdout(){
        // No actual tensor witness is fabricated: synthetic numeric groups test only the fitting gate.
        let arms=portfolio(false);
        let actions=arms.len()*QUANTA.len();
        let mut rows=vec![];
        for family in ["a","b","c"]{
            for i in 0..6{
                let sign=if i%2==0{1.0}else{-1.0};
                let x=(0..actions).map(|j|vec![sign*(j%2) as f64]).collect::<Vec<_>>();
                let scores=(0..actions).map(|j|if (j%2==1)==(sign>0.0){1.0}else{0.0}).collect::<Vec<_>>();
                rows.push(Matched{family:family.into(),x,rates:scores.clone(),scores});
            }
        }
        let (model,v)=validate_fit(&rows,&arms);assert!(model.is_some());assert_eq!(v["accepted"],true);assert_eq!(v["folds"].as_array().unwrap().len(),3);
        for row in &mut rows{row.scores.fill(0.0);row.rates.fill(0.0);}
        assert!(validate_fit(&rows,&arms).0.is_none());
    }
    #[test]fn exact_dataset_lineage_and_target_exclusion(){
        let path=std::env::temp_dir().join(format!("ats-paired-test-{}.json",crate::telemetry::id()));
        let config=Collection{formats:"kk4,sw4,ul4,ug4".into(),groups_per_format:3,quantum:0.5,walkers:128,launch_steps:64,
            seed:1000,device:0,no_telemetry:true,min_mode_overlap:true,extra_arm:vec![parse_arm("9789:6:50000").unwrap()],no_publish_catalog:true,session:None,out:path.clone()};
        let mut ds=Dataset{schema:1,complete:true,source_revision:"test".into(),created_utc:"test".into(),config:config.clone(),groups:vec![],wall_s:400.0,kernel_s:0.0};
        for f in config.validate().unwrap(){
            let input=Scheme::naive_in(f,Ring::ZT);
            for index in 0..3{
                let seed=config.seed+ds.groups.len() as u64;
                let rollouts=extended_portfolio(true,&config.extra_arm).unwrap().into_iter().map(|arm|Rollout{arm,snapshots:QUANTA.iter().map(|&q|Snapshot{
                    quanta:q,wall_s:q as f64*0.5,kernel_s:q as f64*0.4,flips:q as u64,rank:input.rank(),scheme:input.to_text("ats","test no gain")
                }).collect()}).collect::<Vec<_>>();
                ds.kernel_s+=rollouts.iter().map(|r|r.snapshots.last().unwrap().kernel_s).sum::<f64>();
                ds.groups.push(Group{format:f.to_string(),index,seed,input:input.to_text("ats","test"),input_hash:hash(&input),rollouts});
            }
        }
        let bytes=serde_json::to_vec(&ds).unwrap();core::atomic_write(&path,&bytes).unwrap();
        let mut c=Controller::new(Mode::Learned,0,false);
        c.load(&path,&core::digest(&bytes),"gt7",0.5,128,64).unwrap();
        assert_eq!(c.diagnostics()["validation"]["excluded_target_groups"],3);
        assert_eq!(c.diagnostics()["validation"]["groups"],9);
        assert_eq!(c.diagnostics()["model_active"],false);
        assert_eq!(c.diagnostics()["actions"],32);
        let mut expanded=Controller::new(Mode::Learned,0,true);
        expanded.load(&path,&core::digest(&bytes),"gt7",0.5,128,64).unwrap();
        assert_eq!(expanded.diagnostics()["actions"],36);
        assert_eq!(expanded.arms.last().unwrap().flags,9789);
        let mut custom=Controller::new(Mode::Learned,0,true);
        custom.arms=extended_portfolio(true,&config.extra_arm).unwrap();
        custom.load(&path,&core::digest(&bytes),"gt7",0.5,128,64).unwrap();
        assert_eq!(custom.diagnostics()["actions"],40);
        assert!(extended_portfolio(true,&[portfolio(true)[8]]).is_err());
        assert!(c.load(&path,"wrong","ww5",0.5,128,64).is_err());
        ds.groups[0].rollouts[0].snapshots[0].rank+=1;
        let bytes=serde_json::to_vec(&ds).unwrap();core::atomic_write(&path,&bytes).unwrap();
        assert!(c.load(&path,&core::digest(&bytes),"ww5",0.5,128,64).is_err());
        std::fs::remove_file(path).unwrap();
    }
    #[test]fn random_joint_obeys_budget(){
        let s=Scheme::naive_in(Format::parse("sw4").unwrap(),Ring::ZT);
        let mut c=Controller::new(Mode::Random,9,false);
        for _ in 0..30{let (a,q,_)=c.choose(&s,0.5,0.9);assert!(a<8);assert_eq!(q,1);}
        assert_eq!(action_features(&s,core::portfolio()[0],0.5).len(),BASE_ACTION*(1+INTERACTIONS)+ACTION_DIMS);
    }
}
