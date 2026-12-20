//! Independent policy implementations. The search engine and exact verifier are shared.
use crate::core::{Arm, CONTEXT, FEATURES, features, portfolio};
use ats_ml::{FastGbdt, GbdtParams, RidgeRegressor, LogisticL2Classifier, roc_auc_score};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize,clap::ValueEnum)]
#[serde(rename_all="kebab-case")]
pub enum Method { Static, StaticAdvanced, Restart, Random, FrontierMl, Contextual, Neural, Evolution, Population }
impl Method {
    pub fn all()->Vec<Self>{vec![Self::Static,Self::StaticAdvanced,Self::Restart,Self::Random,Self::FrontierMl,Self::Contextual,Self::Neural,Self::Evolution,Self::Population]}
    pub fn name(self)->&'static str{match self{Self::Static=>"static",Self::StaticAdvanced=>"static-advanced",Self::Restart=>"restart",Self::Random=>"random",Self::FrontierMl=>"frontier-ml",Self::Contextual=>"contextual",Self::Neural=>"neural",Self::Evolution=>"evolution",Self::Population=>"population"}}
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize,clap::ValueEnum)]
#[serde(rename_all="kebab-case")]
pub enum RewardMode{#[default] Local,Global,Hybrid}
impl RewardMode{
    pub fn name(self)->&'static str{match self{Self::Local=>"local",Self::Global=>"global",Self::Hybrid=>"hybrid"}}
}
/// Global and near-frontier events are measured after exact verification.
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct GlobalProgress{
    pub before:usize,pub after:usize,
    pub first_gain_s:Option<f64>,
    pub first_near_gain_s:Option<f64>,
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct Observation {
    pub arm: Arm,
    pub context: [f64;CONTEXT],
    pub before: usize,
    pub after: usize,
    pub elapsed: f64,
    pub horizon: f64,
    pub terminal: bool,
    pub first_gain_s: Option<f64>,
    #[serde(default)]
    pub reward_mode:RewardMode,
    #[serde(default)]
    pub global:Option<GlobalProgress>,
}
impl Observation {
    pub fn reward(&self)->f64{
        let local=self.before.saturating_sub(self.after) as f64;
        let global=self.global.as_ref().map_or(0.0,|g|g.before.saturating_sub(g.after) as f64);
        // Hybrid gives a quarter-weight local bonus only when a verified local gain
        // reaches within one rank of the incumbent at epoch entry, and no global gain occurs.
        let gain=match self.reward_mode{
            RewardMode::Local=>local.min(4.0),
            RewardMode::Global=>global.min(4.0),
            RewardMode::Hybrid=>if global>0.0{global.min(4.0)}
                else if self.global.as_ref().is_some_and(|g|g.first_near_gain_s.is_some()){0.25*local.min(4.0)}else{0.0}
        };
        gain/4.0 * (self.horizon/self.elapsed.max(self.horizon)).min(1.0)
    }
    pub fn label_at(&self,h:f64)->Option<f64>{
        let first=match self.reward_mode{
            RewardMode::Local=>self.first_gain_s,
            RewardMode::Global=>self.global.as_ref().and_then(|g|g.first_gain_s),
            RewardMode::Hybrid=>self.global.as_ref().and_then(|g|match (g.first_gain_s,g.first_near_gain_s){
                (Some(a),Some(b))=>Some(a.min(b)),(a,b)=>a.or(b)
            })
        };
        if first.is_some_and(|t|t<=h){Some(1.0)}
        else if self.elapsed>=h{Some(0.0)}
        else{None}
    }
    pub fn label(&self)->Option<f64>{self.label_at(self.horizon)}
    pub fn valid_progress(&self)->bool{
        let valid_time=|t:Option<f64>|t.is_none_or(|t|t.is_finite()&&t>=0.0&&t<=self.elapsed);
        if self.after>self.before||!valid_time(self.first_gain_s)||((self.after<self.before)!=self.first_gain_s.is_some()){return false;}
        match &self.global{
            None=>self.reward_mode==RewardMode::Local,
            Some(g)=>g.after<=g.before&&g.before<=self.before&&g.after<=self.after&&valid_time(g.first_gain_s)&&valid_time(g.first_near_gain_s)
                &&((g.after<g.before)==g.first_gain_s.is_some())
                &&((self.after<self.before&&self.after<=g.before.saturating_add(1))==g.first_near_gain_s.is_some())
        }
    }
}
#[derive(Clone,Default)]
struct Stats { n:f64, sum:f64, sq:f64, seen:usize }
impl Stats {
    fn add(&mut self,r:f64){self.n=0.995*self.n+1.0;self.sum=0.995*self.sum+r;self.sq=0.995*self.sq+r*r;self.seen+=1;}
    fn mean(&self)->f64{self.sum/(self.n+1e-9)}
    fn sample(&self,rng:&mut StdRng)->f64{
        let n=self.n+1.5;
        let m=self.sum/n;
        let v=if self.n>2.0 {(self.sq/self.n-self.mean().powi(2)).max(0.01)}else{0.0625};
        let u=rng.gen::<f64>().max(1e-12);
        let z=(-2.0*u.ln()).sqrt()*(std::f64::consts::TAU*rng.gen::<f64>()).cos();
        m+(v/n).sqrt()*z
    }
}
// Disjoint LinUCB: separate context coefficients and inverse covariance per arm.
#[derive(Clone)]
struct Lin { inv:Vec<Vec<f64>>, b:Vec<f64> }
impl Default for Lin{
    fn default()->Self{
        let n=CONTEXT+1;
        let mut inv=vec![vec![0.0;n];n];for i in 0..n{inv[i][i]=1.0;}
        Self{inv,b:vec![0.0;n]}
    }
}
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn extended(x:&[f64;CONTEXT])->Vec<f64>{let mut a=vec![1.0];a.extend(x);a}
impl Lin{
    fn score(&self,x:&[f64;CONTEXT])->f64{
        let x=extended(x);let z:Vec<f64>=self.inv.iter().map(|r|dot(r,&x)).collect();
        dot(&self.b,&z)+0.2*dot(&x,&z).max(0.0).sqrt()
    }
    fn update(&mut self,x:&[f64;CONTEXT],r:f64){
        let x=extended(x);let z:Vec<f64>=self.inv.iter().map(|r|dot(r,&x)).collect();
        let d=1.0+dot(&x,&z);
        for i in 0..x.len(){self.b[i]+=r*x[i];for j in 0..x.len(){self.inv[i][j]-=z[i]*z[j]/d;}}
    }
}
#[derive(Clone)]
struct Mlp{w:Vec<Vec<f64>>, b:Vec<f64>,out:Vec<f64>,bias:f64}
fn sigmoid(z:f64)->f64{1.0/(1.0+(-z.clamp(-20.0,20.0)).exp())}
impl Mlp{
    fn new(seed:u64)->Self{
        let mut rng=StdRng::seed_from_u64(seed);
        Self{w:(0..16).map(|_|(0..FEATURES).map(|_|rng.gen_range(-0.15.. 0.15)).collect()).collect(),b:vec![0.0;16],out:(0..16).map(|_|rng.gen_range(-0.15.. 0.15)).collect(),bias:0.0}
    }
    fn hidden(&self,x:&[f64])->Vec<f64>{self.w.iter().zip(&self.b).map(|(w,b)|(dot(w,x)+b).tanh()).collect()}
    fn predict(&self,x:&[f64])->f64{sigmoid(dot(&self.hidden(x),&self.out)+self.bias)}
    fn update(&mut self,x:&[f64],y:f64,lr:f64){
        let h=self.hidden(x);let e=sigmoid(dot(&h,&self.out)+self.bias)-y;
        for i in 0..h.len(){
            let d=e*self.out[i]*(1.0-h[i]*h[i]);
            for (j,&v) in x.iter().enumerate(){self.w[i][j]-=lr*(d*v+0.001*self.w[i][j]);}
            self.b[i]-=lr*d;self.out[i]-=lr*(e*h[i]+0.001*self.out[i]);
        }
        self.bias-=lr*e;
    }
}
fn brier(y:&[f64],p:&[f64])->f64{y.iter().zip(p).map(|(a,b)|(a-b).powi(2)).sum::<f64>()/y.len().max(1) as f64}
fn diverse(y:&[f64],n:usize)->bool{let k=y.iter().filter(|&&v|v>0.5).count(); k>=n && y.len()-k>=n}

// Ordered exactly as core::context and core::features. Keep the two feature blocks separate in telemetry.
pub(crate) const FEATURE_NAMES: [&str; FEATURES] = [
    "dim_a", "dim_b", "dim_c", "rank_ratio", "target_gap",
    "density_a", "density_b", "density_c", "shared_a", "shared_b", "shared_c",
    "max_shared_group", "plateau_age", "last_reduction_rate", "last_reset_rate",
    "Settle", "GroupReduce", "Cyclic", "Smem", "Shuffle", "BurstPlus", "AutoProbe",
    "SparseLam", "AnnealLam", "SparsePlus", "OverlapPlus", "AdaptiveOverlap",
    "SplitPlus", "MinModeOverlap", "DualOrient", "TrueSplit", "BigBurst", "AnchorDrift", "Tabu",
    "slack", "plateau_limit",
];

#[derive(Clone, Debug, Serialize)]
pub struct FeatureImportance {
    pub policy: String,
    pub model: String,
    pub feature: String,
    pub share_pct: f64,
    pub raw_score: f64,
    pub metric: String,
    pub group: String,
}
fn importance_rows(policy: Method, model: &str, metric: &str, raw: &[f64]) -> Vec<FeatureImportance> {
    let magnitude = |x: f64| if x.is_finite() { x.abs() } else { 0.0 };
    let total: f64 = raw.iter().map(|&x| magnitude(x)).sum();
    raw.iter().zip(FEATURE_NAMES).enumerate().map(|(i, (&x, name))| {
        let v = magnitude(x);
        FeatureImportance {
            policy: policy.name().into(), model: format!("{} / {}", policy.name(), model),
            feature: name.into(), share_pct: if total > 0.0 { 100.0*v/total } else { 0.0 },
            raw_score: v, metric: metric.into(),
            group: if i < CONTEXT { "context".into() } else { "action".into() },
        }
    }).collect()
}
// Reproducible, one-feature-at-a-time permutation on the chronological holdout.
// Keep positive Brier loss increases only; the raw score is not a causal effect.
fn permutation_brier(net: &Mlp, x: &[&[f64]], y: &[f64], seed: u64) -> Vec<f64> {
    let base = brier(y, &x.iter().map(|r| net.predict(r)).collect::<Vec<_>>());
    let mut scores = vec![0.0; FEATURES];
    let mut rows: Vec<Vec<f64>> = x.iter().map(|r| r.to_vec()).collect();
    let mut rng = StdRng::seed_from_u64(seed ^ 0x4645415455524553);
    for j in 0..FEATURES {
        let mut column: Vec<f64> = x.iter().map(|r| r[j]).collect();
        if column.iter().all(|v| *v == column[0]) { continue; }
        let mut delta = 0.0;
        for _ in 0..3 {
            column.shuffle(&mut rng);
            for (r, &v) in rows.iter_mut().zip(&column) { r[j] = v; }
            let pred: Vec<f64> = rows.iter().map(|r| net.predict(r)).collect();
            delta += brier(y, &pred) - base;
        }
        scores[j] = (delta / 3.0).max(0.0);
        for (r, original) in rows.iter_mut().zip(x) { r[j] = original[j]; }
    }
    scores
}

#[derive(Default)]
struct Models{
    ridge:Option<RidgeRegressor>, tree:Option<FastGbdt>, horizons:Vec<(f64,LogisticL2Classifier,f64,f64,f64)>, neural:Option<Mlp>,
    auc:Option<f64>, brier:Option<f64>, baseline_brier:Option<f64>, neural_importance:Vec<f64>,
}
impl Models{
    fn fit(rows:&[Observation],method:Method,seed:u64,horizon:f64)->Self{
        let mut m=Self::default();
        if rows.len()<48{return m;}
        let rows=&rows[rows.len().saturating_sub(512)..];
        let split=rows.len()*4/5;
        let x:Vec<Vec<f64>>=rows.iter().map(|o|features(&o.context,o.arm)).collect();
        let mut a=Vec::new();let mut b=Vec::new();let mut ya=Vec::new();let mut yb=Vec::new();
        for (i,o) in rows.iter().enumerate(){
            // Rank gain is a fixed-quantum surrogate, not a label for incomplete no-gain epochs.
            if (o.horizon-horizon).abs()>1e-9||o.label().is_none(){continue;}
            if i<split{a.push(x[i].as_slice());ya.push(o.reward());}else{b.push(x[i].as_slice());yb.push(o.reward());}
        }
        if a.len()>=32&&b.len()>=8&&matches!(method,Method::FrontierMl|Method::Evolution){
            let mean=ya.iter().sum::<f64>()/ya.len() as f64;
            let baseline=ats_ml::mae_score(&yb,&vec![mean;b.len()]);
            let ridge=RidgeRegressor::fit(&a,&ya,10.0);
            if ats_ml::mae_score(&yb,&ridge.predict_batch(&b))<baseline{m.ridge=Some(ridge);}
            let params=GbdtParams{n_estimators:32,min_samples_leaf:8,..Default::default()};
            let tree=FastGbdt::fit(&a,&ya,params);
            if ats_ml::mae_score(&yb,&tree.predict_batch(&b))<baseline{m.tree=Some(tree);}
        }
        let mut hs=if method==Method::Neural{vec![horizon]}else{vec![1.0,2.0,3.0,5.0,10.0,30.0,horizon]};
        hs.sort_by(f64::total_cmp);hs.dedup();
        for h in hs{
            let mut tx=Vec::new();let mut ty=Vec::new();let mut vx=Vec::new();let mut vy=Vec::new();
            for (i,o) in rows.iter().enumerate(){
                if let Some(y)=o.label_at(h){if i<split{tx.push(x[i].as_slice());ty.push(y);}else{vx.push(x[i].as_slice());vy.push(y);}}
            }
            if !diverse(&ty,8)||!diverse(&vy,3){continue;}
            let prior=ty.iter().sum::<f64>()/ty.len() as f64;
            let base=brier(&vy,&vec![prior;vy.len()]);
            let (auc,br);
            if method==Method::Neural{
                let mut net=Mlp::new(seed);
                let mut rng=StdRng::seed_from_u64(seed^0x7265736561726368);
                for _ in 0..20{for _ in 0..tx.len(){let i=rng.gen_range(0..tx.len());net.update(tx[i],ty[i],0.025);}}
                let p=vx.iter().map(|x|net.predict(x)).collect::<Vec<_>>();
                auc=roc_auc_score(&vy,&p);br=brier(&vy,&p);
                if auc>=0.65 && br<base{m.neural_importance=permutation_brier(&net,&vx,&vy,seed);m.neural=Some(net);}
            }else{
                let model=LogisticL2Classifier::fit(&tx,&ty,10.0);
                let mut p=model.predict_proba_batch(&vx);
                // Evaluate the same monotone projection as inference.
                for (_,shorter,_,_,_) in &m.horizons{
                    for (p,x) in p.iter_mut().zip(&vx){*p=p.max(shorter.predict_proba_one(x));}
                }
                auc=roc_auc_score(&vy,&p);br=brier(&vy,&p);
                if auc>=0.65&&br<base{m.horizons.push((h,model,auc,br,base));}
            }
            if (h-horizon).abs()<1e-9{m.auc=Some(auc);m.brier=Some(br);m.baseline_brier=Some(base);}
        }
        m
    }
    fn value(&self,x:&[f64],horizon:f64)->Option<f64>{
        let mut p=Vec::new();
        if let Some(m)=&self.ridge{p.push(m.predict_one(x).clamp(0.0,1.0));}
        if let Some(m)=&self.tree{p.push(m.predict_one(x).clamp(0.0,1.0));}
        if self.horizons.iter().any(|(h,_,_,_,_)|(*h-horizon).abs()<1e-9){
            let prob=self.horizons.iter().filter(|(h,_,_,_,_)|*h<=horizon).map(|(_,m,_,_,_)|m.predict_proba_one(x)).fold(0.0_f64,f64::max);
            p.push(prob*0.25);
        }
        if let Some(m)=&self.neural{p.push(m.predict(x)*0.25);}
        (!p.is_empty()).then(||p.iter().sum::<f64>()/p.len() as f64)
    }
}
/// Schedule a block of consecutive observation epochs without changing the model horizon.
/// At the block boundary the policy may select the same arm again.
pub struct Dwell {
    minimum: usize,
    arm: Option<usize>,
    remaining: usize,
    pub decisions: u64,
    pub held_epochs: u64,
}
impl Dwell {
    pub fn new(minimum: usize) -> Self {
        assert!(minimum>=1);
        Self{minimum,arm:None,remaining:0,decisions:0,held_epochs:0}
    }
    pub fn locked_arm(&self)->Option<usize>{
        if self.remaining>0{self.arm}else{None}
    }
    pub fn set_next_quanta(&mut self,n:usize){assert!(n>=1&&self.locked_arm().is_none());self.minimum=n;}
    pub fn record(&mut self,arm:usize){
        if let Some(locked)=self.locked_arm(){
            assert_eq!(arm,locked);
            self.remaining-=1;self.held_epochs+=1;
        }else{
            self.arm=Some(arm);self.remaining=self.minimum-1;self.decisions+=1;
        }
    }
}

pub struct Policy{
    pub ring:fmm::scheme::Ring,
    pub method:Method,pub arms:Vec<Arm>,pub history:Vec<Observation>,
    duration_importance:Vec<FeatureImportance>,duration_diagnostics:serde_json::Value,
    joint:bool,joint_importance:Vec<FeatureImportance>,joint_diagnostics:serde_json::Value,
    arm_limit:usize, stats:Vec<Stats>, lin:Vec<Lin>, models:Models, seed:u64, horizon:f64, pub fits:usize,pub train_ms:f64,
}
impl Policy{
    pub fn new(method:Method,seed:u64,static_arm:Option<Arm>,horizon:f64)->Self{
        let mut arms=portfolio();
        if method==Method::StaticAdvanced {arms.swap(0,1);}
        if method==Method::Population{arms=[0,1,2,4].into_iter().map(|i|arms[i]).collect();}
        if let Some(arm)=static_arm{if matches!(method,Method::Static|Method::Restart){arms[0]=arm;}}
        let n=arms.len();
        Self{ring:fmm::scheme::Ring::ZT,method,arms,history:Vec::new(),duration_importance:vec![],duration_diagnostics:serde_json::Value::Null,joint:false,joint_importance:vec![],joint_diagnostics:serde_json::Value::Null,arm_limit:32,stats:vec![Stats::default();n],lin:vec![Lin::default();n],models:Models::default(),seed,horizon,fits:0,train_ms:0.0}
    }
    pub fn set_arm_limit(&mut self,limit:usize){assert!((8..=32).contains(&limit));assert!(self.arms.len()<=limit);self.arm_limit=limit;}
    pub fn restore(&mut self,arms:Vec<Arm>,history:Vec<Observation>){
        self.arms=arms;self.stats=vec![Stats::default();self.arms.len()];self.lin=vec![Lin::default();self.arms.len()];
        for o in &history{if o.label().is_none()||(o.horizon-self.horizon).abs()>1e-9{continue;}if let Some(i)=self.arms.iter().position(|a|*a==o.arm){self.stats[i].add(o.reward());self.lin[i].update(&o.context,o.reward());}}
        self.history=history;self.refit();
    }
    fn refit(&mut self){
        if self.joint||!matches!(self.method,Method::FrontierMl|Method::Neural|Method::Evolution){return;}
        let t=std::time::Instant::now();
        self.models=Models::fit(&self.history,self.method,self.seed,self.horizon);
        self.train_ms+=t.elapsed().as_secs_f64()*1000.0;self.fits+=1;
    }
    pub fn update_joint(&mut self,diagnostics:serde_json::Value,importance:Vec<FeatureImportance>,fit_ms:f64){
        self.joint=true;self.joint_diagnostics=diagnostics;self.joint_importance=importance;self.train_ms+=fit_ms;
    }
    pub fn update_duration(&mut self,diagnostics:serde_json::Value,importance:Vec<FeatureImportance>,fit_ms:f64){
        self.duration_diagnostics=diagnostics;self.duration_importance=importance;self.train_ms+=fit_ms;
    }
    pub fn diagnostics(&self)->serde_json::Value{
        serde_json::json!({"fits":self.fits,"training_ms":self.train_ms,"duration":self.duration_diagnostics,"joint":self.joint_diagnostics,"auc":self.models.auc,"brier":self.models.brier,"baseline_brier":self.models.baseline_brier,
            "ridge_active":self.models.ridge.is_some(),"gbdt_active":self.models.tree.is_some(),"logistic_active":!self.models.horizons.is_empty(),"horizon_models":self.models.horizons.iter().map(|(h,_,a,b,p)|serde_json::json!({"seconds":h,"auc":a,"brier":b,"baseline_brier":p})).collect::<Vec<_>>(),"neural_active":self.models.neural.is_some()})
    }
    pub fn feature_importance(&self)->Vec<FeatureImportance>{
        let mut rows=self.duration_importance.clone();rows.extend(self.joint_importance.clone());
        if let Some(m)=&self.models.tree{
            rows.extend(importance_rows(self.method,"GBDT","normalized split gain",&m.feature_gain));
        }
        if let Some(m)=&self.models.ridge{
            rows.extend(importance_rows(self.method,"Ridge","absolute standardized coefficient",&m.weights));
        }
        // Only the requested horizon and shorter accepted models used in its monotone projection.
        if self.models.horizons.iter().any(|(h,_,_,_,_)|(*h-self.horizon).abs()<1e-9){
            for (h,m,_,_,_) in self.models.horizons.iter().filter(|(h,_,_,_,_)|*h<=self.horizon){
                rows.extend(importance_rows(self.method,&format!("Logistic {h}s"),"absolute standardized logit coefficient",&m.weights[1..]));
            }
        }
        if self.models.neural.is_some(){
            rows.extend(importance_rows(self.method,"MLP","positive holdout permutation Brier increase",&self.models.neural_importance));
        }
        if self.method==Method::Contextual{
            // Diagnostic for the expected-reward part of LinUCB, not the exploration bonus.
            // Weight each arm's absolute coefficient by its observed context SD and sample count.
            let mut raw=vec![0.0;CONTEXT];let mut total=0usize;
            for (i,a) in self.arms.iter().enumerate(){
                let obs:Vec<_>=self.history.iter().filter(|o|o.arm==*a&&o.label().is_some()&&(o.horizon-self.horizon).abs()<1e-9).collect();
                if obs.len()<2{continue;}
                let n=obs.len() as f64;let l=&self.lin[i];
                for j in 0..CONTEXT{
                    let mean=obs.iter().map(|o|o.context[j]).sum::<f64>()/n;
                    let sd=(obs.iter().map(|o|(o.context[j]-mean).powi(2)).sum::<f64>()/n).sqrt();
                    raw[j]+=n*dot(&l.inv[j+1],&l.b).abs()*sd;
                }
                total+=obs.len();
            }
            if total>0{
                for x in &mut raw{*x/=total as f64;}
                rows.extend(importance_rows(self.method,"LinUCB","sample-weighted absolute standardized reward coefficient",&raw));
            }
        }
        rows
    }
    pub fn means(&self)->Vec<(usize,f64)>{self.stats.iter().map(|s|(s.seen,s.mean())).collect()}
    pub fn choose(&mut self,x:&[f64;CONTEXT],epoch:usize)->usize{
        self.choose_contexts(x,&[],epoch)
    }
    /// The fallback describes a newly initialized arm. Existing arms can supply their own context.
    pub fn choose_contexts(&mut self,x:&[f64;CONTEXT],contexts:&[[f64;CONTEXT]],epoch:usize)->usize{
        let mut rng=StdRng::seed_from_u64(self.seed.wrapping_add((epoch as u64).wrapping_mul(0x9e3779b97f4a7c15)));
        if matches!(self.method,Method::Static|Method::StaticAdvanced|Method::Restart){return 0;}
        if self.method==Method::Random{return rng.gen_range(0..self.arms.len());}
        if let Some(i)=self.stats.iter().position(|s|s.seen==0){return i;}
        if self.method==Method::Evolution && epoch%5==0 && self.arms.len()<self.arm_limit{
            let i=(0..self.stats.len()).max_by(|&a,&b|self.stats[a].mean().total_cmp(&self.stats[b].mean())).unwrap();
            let parent=self.arms[i];
            let mut candidates=Vec::new();
            for _ in 0..24{
                let mut a=parent;
                match rng.gen_range(0..4){
                    0=>{let bits=[2,4,16,32,64,512,1024,2048,4096,8192,16384,32768,65536,131072,262144];a.flags^=bits[rng.gen_range(0..bits.len())];}
                    1=>a.slack=rng.gen_range(2..=12),
                    2=>a.plateau=[5000,10000,20000,50000,100000][rng.gen_range(0..5)],
                    _=>{let other=self.arms[rng.gen_range(0..self.arms.len())];let mask=rng.gen::<u32>()&((1<<19)-1);a.flags=(parent.flags&mask)|(other.flags&!mask);}
                }
                if a.valid(self.ring)&&!self.arms.contains(&a)&&!candidates.contains(&a){candidates.push(a);}
            }
            if !candidates.is_empty(){
                let a=if rng.gen_bool(0.25){candidates[rng.gen_range(0..candidates.len())]}else{
                    candidates.into_iter().max_by(|a,b|self.models.value(&features(x,*a),self.horizon).unwrap_or(0.0).total_cmp(&self.models.value(&features(x,*b),self.horizon).unwrap_or(0.0))).unwrap()
                };
                self.arms.push(a);self.stats.push(Stats::default());self.lin.push(Lin::default());return self.arms.len()-1;
            }
        }
        // Permanent random exploration prevents policy collapse.
        if rng.gen_bool(0.15){return rng.gen_range(0..self.arms.len());}
        let mut best=(0,f64::NEG_INFINITY);
        for i in 0..self.arms.len(){
            let s=&self.stats[i];
            let x=contexts.get(i).unwrap_or(x);
            let mut score=if self.method==Method::Contextual {self.lin[i].score(x)}else{s.sample(&mut rng)};
            if let Some(p)=self.models.value(&features(x,self.arms[i]),self.horizon){score=0.5*score+0.5*p;}
            if score>best.1{best=(i,score);}
        }
        best.0
    }
    pub fn observe(&mut self,i:usize,o:Observation){
        if o.label().is_some(){self.stats[i].add(o.reward());self.lin[i].update(&o.context,o.reward());}self.history.push(o);
        if self.history.len()%8==0 && self.history.len()>=48{self.refit();}
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn dwell_preserves_observation_epochs(){
        let mut d=Dwell::new(4);
        for i in 0..10{
            assert_eq!(d.locked_arm(),if i%4==0{None}else{Some(i/4)});
            d.record(i/4);
        }
        assert_eq!(d.decisions,3);assert_eq!(d.held_epochs,7);
        let mut old=Dwell::new(1);
        for i in 0..10{assert_eq!(old.locked_arm(),None);old.record(i);}
        assert_eq!(old.decisions,10);assert_eq!(old.held_epochs,0);
        old.set_next_quanta(3);old.record(7);assert_eq!(old.locked_arm(),Some(7));old.record(7);old.record(7);assert_eq!(old.locked_arm(),None);
    }
    #[test]fn evolution_portfolio_is_bounded(){
        for limit in [8,12]{
            let mut p=Policy::new(Method::Evolution,5,None,0.5);p.set_arm_limit(limit);
            let x=[0.2;CONTEXT];
            for e in 0..100{
                let i=p.choose(&x,e);let a=p.arms[i];assert!(a.valid(p.ring));assert!(p.arms.len()<=limit);
                p.observe(i,Observation{arm:a,context:x,before:80,after:79,elapsed:0.5,horizon:0.5,terminal:false,first_gain_s:Some(0.1),reward_mode:RewardMode::Local,global:None});
            }
            assert_eq!(p.arms.len(),limit);
        }
    }
    #[test]fn all_policies_choose_legal_arms(){
        for m in Method::all(){let mut p=Policy::new(m,5,None,5.0);let x=[0.2;CONTEXT];
            for e in 0..100{let i=p.choose(&x,e);let a=p.arms[i];assert!(a.valid(p.ring));p.observe(i,Observation{arm:a,context:x,before:80,after:80-(e%3==0) as usize,elapsed:5.0,horizon:5.0,terminal:false,first_gain_s:if e%3==0{Some(2.0)}else{None},reward_mode:RewardMode::Local,global:None});}
        }
    }
    #[test]fn importance_mapping_and_normalization(){
        let mut scores=vec![0.0;FEATURES];scores[0]=1.0;scores[CONTEXT+17]=3.0;
        let rows=importance_rows(Method::FrontierMl,"GBDT","test",&scores);
        assert_eq!(rows.len(),FEATURES);assert_eq!(rows[0].feature,"dim_a");
        assert_eq!(rows[CONTEXT+17].feature,"AnchorDrift");
        assert_eq!(rows[CONTEXT+17].group,"action");
        assert_eq!(rows[CONTEXT+18].feature,"Tabu");
        assert_eq!(rows[CONTEXT+18].group,"action");
        assert!((rows.iter().map(|r|r.share_pct).sum::<f64>()-100.0).abs()<1e-9);
        assert_eq!(rows[0].share_pct,25.0);
        assert!(importance_rows(Method::Neural,"MLP","test",&vec![0.0;FEATURES]).iter().all(|r|r.share_pct==0.0));
        assert!(Policy::new(Method::Neural,1,None,0.5).feature_importance().is_empty());
    }
    #[test]fn permutation_constant_features(){
        let net=Mlp::new(1);let a=vec![0.0;FEATURES];let b=vec![0.0;FEATURES];
        let scores=permutation_brier(&net,&[a.as_slice(),b.as_slice()],&[0.0,1.0],1);
        assert_eq!(scores,vec![0.0;FEATURES]);
    }
    #[test]fn censoring(){let mut o=Observation{arm:portfolio()[0],context:[0.0;CONTEXT],before:10,after:10,elapsed:1.0,horizon:5.0,terminal:false,first_gain_s:None,reward_mode:RewardMode::Local,global:None};assert_eq!(o.label(),None);o.after=9;o.first_gain_s=Some(0.5);assert_eq!(o.label(),Some(1.0));}
    #[test]fn reward_modes_and_censoring(){
        let mut o=Observation{arm:portfolio()[0],context:[0.0;CONTEXT],before:80,after:70,elapsed:0.5,horizon:0.5,terminal:false,first_gain_s:Some(0.1),reward_mode:RewardMode::Local,
            global:Some(GlobalProgress{before:65,after:65,first_gain_s:None,first_near_gain_s:None})};
        assert!(o.valid_progress());assert_eq!(o.reward(),1.0);assert_eq!(o.label(),Some(1.0));
        o.reward_mode=RewardMode::Global;assert_eq!(o.reward(),0.0);assert_eq!(o.label(),Some(0.0));
        o.reward_mode=RewardMode::Hybrid;assert_eq!(o.reward(),0.0);assert_eq!(o.label(),Some(0.0));
        o.before=67;o.after=66;o.global.as_mut().unwrap().first_near_gain_s=Some(0.2);
        assert!(o.valid_progress());assert_eq!(o.reward(),0.0625);assert_eq!(o.label_at(0.1),Some(0.0));assert_eq!(o.label(),Some(1.0));
        o.reward_mode=RewardMode::Global;assert_eq!(o.reward(),0.0);
        o.after=64;let g=o.global.as_mut().unwrap();g.after=64;g.first_gain_s=Some(0.3);
        assert!(o.valid_progress());assert_eq!(o.reward(),0.25);assert_eq!(o.label_at(0.2),Some(0.0));assert_eq!(o.label(),Some(1.0));
        o.reward_mode=RewardMode::Hybrid;assert_eq!(o.reward(),0.25);
        let mut incomplete=o.clone();incomplete.after=67;incomplete.first_gain_s=None;incomplete.elapsed=0.1;incomplete.global=Some(GlobalProgress{before:65,after:65,first_gain_s:None,first_near_gain_s:None});
        assert!(incomplete.valid_progress());assert_eq!(incomplete.label(),None);
        o.global.as_mut().unwrap().first_gain_s=None;assert!(!o.valid_progress());
        o.global=None;assert!(!o.valid_progress());
        o.reward_mode=RewardMode::Local;assert!(o.valid_progress());
        let mut v=serde_json::to_value(&o).unwrap();v.as_object_mut().unwrap().remove("reward_mode");v.as_object_mut().unwrap().remove("global");
        let old:Observation=serde_json::from_value(v).unwrap();assert_eq!(old.reward_mode,RewardMode::Local);assert!(old.valid_progress());
    }
    #[test]fn lin_learns(){let mut l=Lin::default();let x=[0.2;CONTEXT];let before=l.score(&x);for _ in 0..100{l.update(&x,1.0);}assert!(l.score(&x)>before);}
}
