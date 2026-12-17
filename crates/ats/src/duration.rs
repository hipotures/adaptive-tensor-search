//! Contextual duration selection at arm-selection boundaries.
//! The existing fixed-horizon arm policy and observations remain unchanged.
use crate::{core::{self,Arm,CONTEXT,FEATURES},policy::{FeatureImportance,Method,FEATURE_NAMES}};
use ats_ml::{RidgeRegressor,mae_score};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize,clap::ValueEnum)]
#[serde(rename_all="kebab-case")]
pub enum Mode{#[default] Fixed,Random,Learned}
impl Mode{
    pub fn name(self)->&'static str{match self{Self::Fixed=>"fixed",Self::Random=>"random",Self::Learned=>"learned"}}
}
const QUANTA:[usize;4]=[1,2,4,8];
const STATE_NAMES:[&str;5]=["global_rank_gap","active_time","inactive_time","recent_rank_velocity","switch_frequency"];
const ACTION_NAMES:[&str;6]=["dwell_duration","duration_x_gap","duration_x_active","duration_x_inactive","duration_x_velocity","duration_x_plateau"];
const BASE:usize=FEATURES+STATE_NAMES.len();

/// All values are determined before choosing the length of the block.
pub fn state(x:&[f64;CONTEXT],arm:Arm,gap:usize,initial:usize,active:f64,inactive:f64,velocity:f64,switch_frequency:f64)->Vec<f64>{
    let mut v=core::features(x,arm);
    v.extend([gap as f64/initial.max(1) as f64,active.max(0.0).ln_1p(),inactive.max(0.0).ln_1p(),
        velocity.max(0.0).ln_1p(),switch_frequency.max(0.0).ln_1p()]);
    v
}
fn features(base:&[f64],seconds:f64)->Vec<f64>{
    assert_eq!(base.len(),BASE);
    let z=seconds.ln_1p();
    let mut v=base.to_vec();
    v.extend([z,z*base[FEATURES],z*base[FEATURES+1],z*base[FEATURES+2],z*base[FEATURES+3],z*base[12]]);
    v
}
#[derive(Debug,Serialize)]
pub struct Block{
    pub arm:Arm,pub quanta:usize,pub planned_s:f64,pub start_s:f64,
    pub features:Vec<f64>,pub reason:&'static str,pub predicted_rate:Option<f64>,
    pub epochs:usize,pub reward_sum:f64,pub kernel_s:f64,pub full_epochs:bool,
}
impl Block{
    pub fn observe(&mut self,raw_reward:Option<f64>,kernel:f64,full:bool){
        self.epochs+=1;self.kernel_s+=kernel;
        self.full_epochs &= full && raw_reward.is_some();
        self.reward_sum+=raw_reward.unwrap_or(0.0);
    }
}
struct Sample{features:Vec<f64>,rate:f64,quanta:usize}
pub struct Controller{
    mode:Mode,rng:StdRng,rows:Vec<Sample>,model:Option<RidgeRegressor>,
    choices:[u64;4],completed:[u64;4],censored:u64,
    model_choices:u64,exploration_choices:u64,fallback_choices:u64,
    fits:u64,accepted_fits:u64,pub train_ms:f64,
    mae:Option<f64>,baseline_mae:Option<f64>,context_only_mae:Option<f64>,
}
impl Controller{
    pub fn new(mode:Mode,seed:u64)->Self{
        Self{mode,rng:StdRng::seed_from_u64(seed^0x4457454c4c5f4d4c),rows:vec![],model:None,choices:[0;4],completed:[0;4],
            censored:0,model_choices:0,exploration_choices:0,fallback_choices:0,fits:0,accepted_fits:0,train_ms:0.0,
            mae:None,baseline_mae:None,context_only_mae:None}
    }
    pub fn choose(&mut self,base:&[f64],arm:Arm,quantum:f64,remaining:f64,start_s:f64)->Block{
        assert_ne!(self.mode,Mode::Fixed);
        let allowed=QUANTA.iter().take_while(|&&n|n==1||n as f64*quantum<=remaining).count();
        let (i,reason,predicted)=if self.mode==Mode::Random{
            (self.rng.gen_range(0..allowed),"random-control",None)
        }else if let Some(model)=&self.model{
            if self.rng.gen_bool(0.2){
                self.exploration_choices+=1;
                (self.rng.gen_range(0..allowed),"exploration",None)
            }else{
                self.model_choices+=1;
                let (i,p)=(0..allowed).map(|i|(i,model.predict_one(&features(base,QUANTA[i] as f64*quantum)).max(0.0)))
                    .max_by(|a,b|a.1.total_cmp(&b.1).then_with(||b.0.cmp(&a.0))).unwrap();
                (i,"model",Some(p))
            }
        }else{
            self.fallback_choices+=1;
            (self.rng.gen_range(0..allowed),"cold-or-rejected",None)
        };
        let quanta=QUANTA[i];let planned_s=quanta as f64*quantum;
        self.choices[i]+=1;
        Block{arm,quanta,planned_s,start_s,features:features(base,planned_s),reason,predicted_rate:predicted,
            epochs:0,reward_sum:0.0,kernel_s:0.0,full_epochs:true}
    }
    /// Incomplete blocks remain in evidence, never in the regression training set.
    pub fn finish(&mut self,b:Block,end_s:f64)->Value{
        let wall_s=end_s-b.start_s;
        let complete=b.full_epochs&&b.epochs==b.quanta&&wall_s.is_finite()&&wall_s>0.0;
        let rate=complete.then(||b.reward_sum/wall_s);
        if let Some(rate)=rate{
            let i=QUANTA.iter().position(|&n|n==b.quanta).unwrap();
            self.completed[i]+=1;
            if self.mode==Mode::Learned{
                self.rows.push(Sample{features:b.features.clone(),rate,quanta:b.quanta});
                if self.rows.len()>=24&&self.rows.len()%4==0{self.refit();}
            }
        }else{self.censored+=1;}
        json!({"block":b,"wall_s":wall_s,"complete":complete,"reward_rate":rate})
    }
    fn refit(&mut self){
        let t=std::time::Instant::now();self.fits+=1;self.model=None;
        self.mae=None;self.baseline_mae=None;self.context_only_mae=None;
        let rows=&self.rows[self.rows.len().saturating_sub(512)..];
        let split=rows.len()*4/5;
        let (train,val)=rows.split_at(split);
        if train.len()>=16&&val.len()>=5&&train.iter().any(|r|r.quanta!=train[0].quanta)
            &&val.iter().any(|r|r.quanta!=val[0].quanta){
            let x:Vec<_>=train.iter().map(|r|r.features.as_slice()).collect();
            let y:Vec<_>=train.iter().map(|r|r.rate).collect();
            let vx:Vec<_>=val.iter().map(|r|r.features.as_slice()).collect();
            let vy:Vec<_>=val.iter().map(|r|r.rate).collect();
            let mean=y.iter().sum::<f64>()/y.len() as f64;
            let base=mae_score(&vy,&vec![mean;vy.len()]);
            let cx:Vec<_>=x.iter().map(|v|&v[..BASE]).collect();
            let cv:Vec<_>=vx.iter().map(|v|&v[..BASE]).collect();
            let neutral=RidgeRegressor::fit(&cx,&y,10.0);
            let neutral_err=mae_score(&vy,&neutral.predict_batch(&cv).into_iter().map(|v|v.max(0.0)).collect::<Vec<_>>());
            let model=RidgeRegressor::fit(&x,&y,10.0);
            let err=mae_score(&vy,&model.predict_batch(&vx).into_iter().map(|v|v.max(0.0)).collect::<Vec<_>>());
            self.mae=Some(err);self.baseline_mae=Some(base);self.context_only_mae=Some(neutral_err);
            // Duration must add validation value beyond the same context without duration.
            if err.is_finite()&&err<base.min(neutral_err){self.model=Some(model);self.accepted_fits+=1;}
        }
        self.train_ms+=t.elapsed().as_secs_f64()*1000.0;
    }
    pub fn diagnostics(&self,quantum:f64)->Value{
        json!({"mode":self.mode.name(),"model_active":self.model.is_some(),"training_blocks":self.rows.len(),
            "choices":QUANTA.iter().enumerate().map(|(i,&n)|json!({"quanta":n,"nominal_s":n as f64*quantum,"selected":self.choices[i],"completed":self.completed[i]})).collect::<Vec<_>>(),
            "complete_blocks":self.completed.iter().sum::<u64>(),"censored_blocks":self.censored,"model_choices":self.model_choices,
            "exploration_choices":self.exploration_choices,"fallback_choices":self.fallback_choices,"fits":self.fits,
            "accepted_fits":self.accepted_fits,"training_ms":self.train_ms,"mae":self.mae,
            "baseline_mae":self.baseline_mae,"context_only_mae":self.context_only_mae})
    }
    pub fn importance(&self,method:Method)->Vec<FeatureImportance>{
        let Some(m)=&self.model else{return vec![]};
        let names=FEATURE_NAMES.into_iter().chain(STATE_NAMES).chain(ACTION_NAMES);
        let total=m.weights.iter().map(|v|v.abs()).sum::<f64>();
        m.weights.iter().zip(names).enumerate().map(|(i,(&v,name))|FeatureImportance{
            policy:method.name().into(),model:format!("{} / Duration Ridge",method.name()),feature:name.into(),
            share_pct:if total>0.0{100.0*v.abs()/total}else{0.0},raw_score:v.abs(),
            metric:"absolute standardized block reward-rate coefficient".into(),
            group:if i<CONTEXT||(FEATURES..BASE).contains(&i){"context".into()}else{"action".into()},
        }).collect()
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn durations_respect_remaining_budget_and_censoring(){
        let arm=core::portfolio()[0];let base=state(&[0.0;CONTEXT],arm,0,125,0.0,0.0,0.0,0.0);
        let mut c=Controller::new(Mode::Learned,42);
        let mut b=c.choose(&base,arm,0.5,0.9,0.0);
        assert_eq!(b.quanta,1);b.observe(Some(1.0),0.2,false);
        assert_eq!(c.finish(b,0.3)["complete"],false);assert_eq!(c.rows.len(),0);
        let mut b=c.choose(&base,arm,0.5,0.9,1.0);
        b.observe(Some(0.5),0.45,true);
        assert_eq!(c.finish(b,1.5)["reward_rate"],1.0);assert_eq!(c.rows.len(),1);
    }
    #[test]fn learned_duration_requires_incremental_validation_value(){
        let arm=core::portfolio()[0];let base=state(&[0.0;CONTEXT],arm,0,125,0.0,0.0,0.0,0.0);
        let mut c=Controller::new(Mode::Learned,42);
        for i in 0..80{
            let q=QUANTA[i%4];let seconds=q as f64*0.5;
            c.rows.push(Sample{features:features(&base,seconds),rate:seconds.ln_1p(),quanta:q});
        }
        c.refit();assert!(c.model.is_some());assert!(c.mae.unwrap()<c.context_only_mae.unwrap());
        let rows=c.importance(Method::Evolution);
        assert!(rows.iter().any(|r|r.feature=="dwell_duration"&&r.share_pct>0.0&&r.group=="action"));
        assert!((rows.iter().map(|r|r.share_pct).sum::<f64>()-100.0).abs()<1e-8);
        for row in &mut c.rows{row.rate=0.0;}
        c.refit();assert!(c.model.is_none());
    }
}
