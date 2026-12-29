//! Machina Visualis protocol v1 producer. No network, hardware sampling or ACK.
use anyhow::{bail,Context,Result};
use chrono::{SecondsFormat,Utc};
use serde_json::{json,Value,Map};
use std::{fs,io::{Read,Write},path::{Path,PathBuf},sync::mpsc::{self,SyncSender},thread};
use crate::policy::Method;
pub fn now()->String{Utc::now().to_rfc3339_opts(SecondsFormat::Millis,true)}
pub fn id()->String{use rand::RngCore;let mut b=[0u8;16];rand::rngs::OsRng.fill_bytes(&mut b);b[6]=(b[6]&15)|64;b[8]=(b[8]&63)|128;b.iter().map(|b|format!("{b:02x}")).collect()}
pub fn configured_spool()->Result<Option<PathBuf>>{
    if let Some(p)=std::env::var_os("VISUALIS_SPOOL"){return Ok((!p.is_empty()).then(||PathBuf::from(p)));}
    if let Some(p)=std::env::var_os("MV_SPOOL"){return Ok((!p.is_empty()).then(||PathBuf::from(p)));}
    let Some(home)=std::env::var_os("HOME") else{return Ok(None)};
    let p=PathBuf::from(home).join(".config/machina-visualis/source.env");
    let mut text=String::new();
    match fs::File::open(p){Ok(mut f)=>{f.read_to_string(&mut text)?;},Err(e) if e.kind()==std::io::ErrorKind::NotFound=>return Ok(None),Err(e)=>return Err(e.into())};
    let mut root=None;
    for line in text.lines(){if let Some(v)=line.strip_prefix("MV_SPOOL="){if root.is_some(){bail!("duplicate MV_SPOOL");}root=Some(PathBuf::from(v));}}
    Ok(root)
}
fn immutable(path:&Path,v:&Value)->Result<()>{
    let bytes=serde_json::to_vec(v)?;
    if bytes.len()>mv_protocol::MAX_FILE_BYTES{bail!("MV document exceeds 1 MiB");}
    let dir=path.parent().context("missing spool directory")?;
    let tmp=dir.join(format!(".{}.tmp",id()));
    let mut f=fs::OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    let result=(||->Result<()>{
        f.write_all(&bytes)?;f.sync_all()?;
        #[cfg(target_os="linux")]
        {
            use std::{ffi::CString,os::unix::ffi::OsStrExt};
            let from=CString::new(tmp.as_os_str().as_bytes())?;
            let to=CString::new(path.as_os_str().as_bytes())?;
            let rc=unsafe{libc::renameat2(libc::AT_FDCWD,from.as_ptr(),libc::AT_FDCWD,to.as_ptr(),libc::RENAME_NOREPLACE)};
            if rc!=0{return Err(std::io::Error::last_os_error().into());}
        }
        #[cfg(not(target_os="linux"))]
        {fs::hard_link(&tmp,path)?;fs::remove_file(&tmp)?;}
        fs::File::open(dir)?.sync_all()?;Ok(())
    })();
    if result.is_err(){let _=fs::remove_file(&tmp);}
    result
}
fn dim(id:&str,t:&str)->Value{json!({"id":id,"type":t})}
fn number(id:&str,unit:&str,nullable:bool)->Value{json!({"id":id,"type":"number","unit":unit,"nullable":nullable,"precision":3})}
fn chart(id:&str,title:&str,sets:&[String],x:&str,y:&str,axis:&str,step:bool,methods:&[Method])->Value{
    let series:Vec<Value>=sets.iter().enumerate().map(|(i,_)|{
        let mut s=json!({"name":methods[i].name(),"type":"line","datasetIndex":i,"showSymbol":false,"encode":{"x":x,"y":y}});
        if step{s["step"]=json!("end");}s
    }).collect();
    json!({"id":id,"title":title,"kind":"chart","datasets":sets,"option":{"xAxis":{"type":"value","name":axis},"yAxis":{"type":"value","scale":true,"minInterval":if step{1.0}else{0.0}},"series":series}})
}
pub fn definition(id:&str,title:&str,methods:&[Method])->Value{
    let sets:Vec<String>=methods.iter().map(|m|format!("progress-v2-{}",m.name())).collect();
    let ranks:Vec<String>=methods.iter().map(|m|format!("rank-events-{}",m.name())).collect();
    let dynamics:Vec<String>=methods.iter().map(|m|format!("dynamics-v1-{}",m.name())).collect();
    let mut datasets:Vec<Value>=sets.iter().map(|s|json!({"id":s,"mode":"snapshot","dimensions":[
        {"id":"time","type":"time","domain":"temporal"},number("elapsed_s","s",false),number("kernel_s","s",false),
        {"id":"rank","type":"integer","domain":"discrete","min":1,"quantization":1},
        number("flips_per_s","flips/s",true),number("interval_flips_per_s","flips/s",true),dim("flips_exact","string"),
        number("plateau_s","s",false),number("training_ms","ms",false),number("auc","",true),number("brier","",true),dim("observations","integer"),dim("positive_labels","integer"),dim("fits","integer")
    ]})).collect();
    datasets.extend(ranks.iter().map(|s|json!({"id":s,"mode":"snapshot","dimensions":[dim("time","time"),number("elapsed_s","s",false),number("kernel_s","s",false),dim("rank","integer")]})));
    datasets.extend(dynamics.iter().map(|s|json!({"id":s,"mode":"snapshot","dimensions":[
        {"id":"time","type":"time","domain":"temporal"},number("elapsed_s","s",false),
        {"id":"mod_rank","type":"integer","domain":"discrete","min":1,"quantization":1},
        {"id":"lifted_rank","type":"integer","domain":"discrete","min":1,"quantization":1,"nullable":true},
        {"id":"resets","type":"integer","domain":"discrete","min":0,"quantization":1},
        {"id":"reductions","type":"integer","domain":"discrete","min":0,"quantization":1},
        {"id":"harvest_queued","type":"integer","domain":"discrete","min":0,"quantization":1}
    ]})));
    datasets.push(json!({"id":"run-kpis","mode":"snapshot","dimensions":[
        {"id":"best_rank","type":"integer","domain":"discrete","min":1,"quantization":1,"label":"Best rank"},
        {"id":"best_lifted_rank","type":"integer","domain":"discrete","min":1,"quantization":1,"nullable":true,"label":"Best lifted rank"},
        {"id":"best_maxden","type":"integer","domain":"discrete","min":1,"quantization":1,"nullable":true,"label":"Best lift denominator"},
        {"id":"flips_per_s","type":"number","domain":"continuous","min":0,"nullable":true,"unit":"flips/s","notation":"scientific","precision":2,"label":"Throughput (flips/s)"},
        {"id":"flips_exact","type":"string","label":"Flips (exact)"},
        {"id":"resets","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Walk resets"},
        {"id":"reductions","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Rank reductions"},
        {"id":"tested","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Lift tested"},
        {"id":"mod4_pass","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Mod-4/9/25 pass"},
        {"id":"lifted","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Verified lifts (ZT/Q)"},
        {"id":"harvest_queued","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Harvester queue"},
        {"id":"a2_run_id","type":"string","label":"A2 run"}
    ]}));
    datasets.push(json!({"id":"lift-funnel-v1","mode":"snapshot","dimensions":[
        {"id":"time","type":"time","domain":"temporal"},
        {"id":"tested","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Lift tested"},
        {"id":"mod4_pass","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Mod-4/9/25 pass"},
        {"id":"lifted","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Verified lifts (ZT/Q)"},
        {"id":"harvest_queued","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Harvester queue"}
    ]}));
    datasets.push(json!({"id":"rank-buckets-v1","mode":"snapshot","dimensions":[
        {"id":"rank","type":"integer","domain":"discrete","min":1,"quantization":1,"label":"Rank"},
        {"id":"tested","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Tested"},
        {"id":"general_mod4","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"General mod-4/9/25"},
        {"id":"ternary_mod4","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Ternary mod-4 / exact"},
        {"id":"lifted_zt","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Ternary ZT lifts"},
        {"id":"lifted","type":"integer","domain":"discrete","min":0,"quantization":1,"label":"Verified lifts (ZT/Q)"}
    ]}));
    datasets.push(json!({"id":"arms-v2","mode":"snapshot","dimensions":[dim("policy","string"),dim("arm","string"),dim("samples","integer"),number("discounted_reward","",false),number("kernel_s","s",false),dim("selected","boolean"),number("share_pct","%",false)]}));
    datasets.push(json!({"id":"summary","mode":"snapshot","dimensions":[dim("policy","string"),dim("start_rank","integer"),dim("best_rank","integer"),dim("target","integer"),dim("hit","boolean"),number("wall_s","s",false),number("kernel_s","s",false),number("time_to_target_s","s",true)]}));
    datasets.push(json!({"id":"distribution-v2","mode":"snapshot","dimensions":[dim("policy","string"),dim("rank","integer"),dim("count","integer"),number("share_pct","%",false)]}));
    datasets.push(json!({"id":"target-cost","mode":"snapshot","dimensions":[dim("policy","string"),number("hit_s","s",true),number("censored_s","s",true)]}));
    datasets.push(json!({"id":"model-state","mode":"snapshot","dimensions":[dim("policy","string"),dim("observations","integer"),dim("positive_labels","integer"),dim("negative_labels","integer"),dim("censored_labels","integer"),dim("fits","integer"),dim("state_reuses","integer"),dim("reinitializations","integer"),dim("resident_contexts","integer"),dim("active_models","string")]}));
    for dataset in ["importance-context","importance-action"] {
        datasets.push(json!({"id":dataset,"mode":"snapshot","dimensions":[dim("policy","string"),dim("model","string"),dim("feature","string"),number("share_pct","%",false),number("raw_score","",false),dim("metric","string"),dim("group","string")]}));
    }
    let rank_time_series:Vec<Value>=methods.iter().enumerate().flat_map(|(i,m)|{
        let mod_name=if methods.len()==1{"Best mod rank".to_owned()}else{format!("{} mod rank",m.name())};
        let lift_name=if methods.len()==1{"Best lifted rank".to_owned()}else{format!("{} lifted rank",m.name())};
        [
            json!({"name":mod_name,"type":"line","step":"end","datasetIndex":i,"showSymbol":false,"encode":{"x":"time","y":"mod_rank"}}),
            json!({"name":lift_name,"type":"line","step":"end","datasetIndex":i,"showSymbol":true,"encode":{"x":"time","y":"lifted_rank"}}),
        ]
    }).collect();
    let dynamics_series:Vec<Value>=methods.iter().enumerate().flat_map(|(i,m)|{
        let reset_name=if methods.len()==1{"Walk resets".to_owned()}else{format!("{} resets",m.name())};
        let queue_name=if methods.len()==1{"Harvester queue".to_owned()}else{format!("{} queue",m.name())};
        [
            json!({"name":reset_name,"type":"line","datasetIndex":i,"showSymbol":false,"yAxisIndex":0,"encode":{"x":"time","y":"resets"}}),
            json!({"name":queue_name,"type":"line","datasetIndex":i,"showSymbol":false,"yAxisIndex":1,"encode":{"x":"time","y":"harvest_queued"}}),
        ]
    }).collect();
    let mut widgets=vec![
        json!({"id":"kpi-best-rank","title":"Best rank","kind":"kpi","datasets":["run-kpis"],"field":"best_rank","reduce":"min"}),
        json!({"id":"kpi-lifted-rank","title":"Best lifted rank","kind":"kpi","datasets":["run-kpis"],"field":"best_lifted_rank","reduce":"min"}),
        json!({"id":"kpi-throughput","title":"Throughput (flips/s)","kind":"kpi","datasets":["run-kpis"],"field":"flips_per_s","reduce":"last"}),
        json!({"id":"kpi-verified-lifts","title":"Verified lifts","kind":"kpi","datasets":["run-kpis"],"field":"lifted","reduce":"last"}),
        chart("rank-wall","Verified rank vs wall time",&ranks,"elapsed_s","rank","Wall time (s)",true,methods),
        chart("rank-kernel","Verified rank vs kernel time",&ranks,"kernel_s","rank","Kernel time (s)",true,methods),
        json!({"id":"rank-time","title":"Rank trajectory (UTC)","kind":"chart","datasets":dynamics,"option":{
            "xAxis":{"type":"time"},
            "yAxis":[{"name":"Rank","type":"value","scale":true,"minInterval":1}],
            "series":rank_time_series
        }}),
        json!({"id":"target-time","title":"Time to target (lower is better)","kind":"chart","datasets":["target-cost"],"description":"Censored bars are elapsed budgets of unsuccessful completed trials, not observed hit times.","option":{"xAxis":{"type":"value","name":"Wall time (s)"},"yAxis":{"type":"category","inverse":true},"series":[{"type":"bar","name":"Target reached","stack":"target","encode":{"x":"hit_s","y":"policy"}},{"type":"bar","name":"Censored","stack":"target","encode":{"x":"censored_s","y":"policy"}}]}}),
        chart("interval-throughput","Interval flip throughput",&sets,"elapsed_s","interval_flips_per_s","Wall time (s)",false,methods),
        json!({"id":"dynamics-chart","title":"Walk resets & CPU queue","kind":"chart","datasets":dynamics,"option":{
            "xAxis":{"type":"time"},
            "yAxis":[
                {"name":"Walk resets","type":"value","min":0,"minInterval":1,"position":"left"},
                {"name":"Queued","type":"value","min":0,"minInterval":1,"position":"right"}
            ],
            "series":dynamics_series
        }}),
        json!({"id":"lift-funnel-chart","title":"Lifting funnel","kind":"chart","datasets":["lift-funnel-v1"],"option":{
            "xAxis":{"type":"time"},
            "yAxis":[
                {"name":"Tested","type":"value","min":0,"minInterval":1,"position":"left"},
                {"name":"Pass / Lifted","type":"value","min":0,"minInterval":1,"position":"right"}
            ],
            "series":[
                {"name":"Tested","type":"line","showSymbol":false,"yAxisIndex":0,"encode":{"x":"time","y":"tested"}},
                {"name":"Mod-4/9/25 pass","type":"line","showSymbol":false,"yAxisIndex":1,"encode":{"x":"time","y":"mod4_pass"}},
                {"name":"Verified lifts (ZT/Q)","type":"line","showSymbol":false,"yAxisIndex":1,"encode":{"x":"time","y":"lifted"}}
            ]
        }}),
        json!({"id":"rank-buckets-chart","title":"Lift yield by rank","kind":"chart","datasets":["rank-buckets-v1"],"option":{
            "xAxis":{"type":"category","name":"Rank"},
            "yAxis":[
                {"name":"Tested","type":"value","min":0,"minInterval":1,"position":"left"},
                {"name":"Pass / Lifted","type":"value","min":0,"minInterval":1,"position":"right"}
            ],
            "series":[
                {"name":"Tested","type":"bar","yAxisIndex":0,"encode":{"x":"rank","y":"tested"}},
                {"name":"General mod-4/9/25","type":"bar","yAxisIndex":1,"encode":{"x":"rank","y":"general_mod4"}},
                {"name":"Ternary mod-4 / exact","type":"bar","yAxisIndex":1,"encode":{"x":"rank","y":"ternary_mod4"}},
                {"name":"Ternary ZT lifts","type":"bar","yAxisIndex":1,"encode":{"x":"rank","y":"lifted_zt"}},
                {"name":"Verified lifts (ZT/Q)","type":"bar","yAxisIndex":1,"encode":{"x":"rank","y":"lifted"}}
            ]
        }}),
        json!({"id":"run-kpis-table","title":"Exact counters & lift summary","kind":"table","datasets":["run-kpis"]}),
        chart("observations","Collected observations",&sets,"elapsed_s","observations","Wall time (s)",true,methods),
        chart("positive-labels","Positive reward-event labels at horizon",&sets,"elapsed_s","positive_labels","Wall time (s)",true,methods),
        chart("fits","Model fit attempts",&sets,"elapsed_s","fits","Wall time (s)",true,methods),
        chart("throughput","Cumulative flip throughput",&sets,"elapsed_s","flips_per_s","Wall time (s)",false,methods),
        chart("plateau","Time since last verified improvement",&sets,"elapsed_s","plateau_s","Wall time (s)",false,methods),
        chart("auc","Chronological validation AUC",&sets,"elapsed_s","auc","Wall time (s)",false,methods),
        chart("brier","Chronological validation Brier score",&sets,"elapsed_s","brier","Wall time (s)",false,methods),
        chart("training","Cumulative training time",&sets,"elapsed_s","training_ms","Wall time (s)",false,methods),
        json!({"id":"arms","title":"Policy allocation and reward","kind":"table","datasets":["arms-v2"]}),
        json!({"id":"model-state","title":"Learning readiness and active models","kind":"table","datasets":["model-state"]}),
        json!({"id":"allocation","title":"GPU allocation by policy and arm (%)","kind":"chart","datasets":["arms-v2"],"option":{"xAxis":{"type":"category","axisLabel":{"rotate":45}},"yAxis":{"type":"category"},"visualMap":{"min":0,"max":100,"dimension":6,"calculable":true,"orient":"horizontal"},"series":[{"type":"heatmap","label":{"show":false},"encode":{"x":"arm","y":"policy","value":"share_pct","tooltip":["policy","arm","kernel_s","share_pct","samples","discounted_reward"]}}]}}),
        json!({"id":"summary","title":"Completed and current trials","kind":"table","datasets":["summary"]}),
        json!({"id":"distribution","title":"Sampled best ranks by policy (%)","kind":"chart","datasets":["distribution-v2"],"description":"All initialized walker groups for persistent and population policies; latest sample for each policy.","option":{"xAxis":{"type":"category"},"yAxis":{"type":"category"},"visualMap":{"min":0,"max":100,"dimension":3,"calculable":true,"orient":"horizontal"},"series":[{"type":"heatmap","label":{"show":false},"encode":{"x":"rank","y":"policy","value":"share_pct","tooltip":["policy","rank","count","share_pct"]}}]}})
    ];
    for (id,title,dataset) in [
        ("importance-context","Feature importance: tensor and search state","importance-context"),
        ("importance-action","Feature importance: flags and parameters","importance-action")
    ] {
        widgets.push(json!({"id":id,"title":title,"kind":"chart","datasets":[dataset],
            "description":"Normalized within each model across all its features. GBDT split gain; Ridge/logistic standardized coefficients; MLP holdout permutation Brier increase; LinUCB expected-reward coefficients. Different metrics are not directly comparable. Missing model rows mean no accepted model or insufficient observations.",
            "option":{"xAxis":{"type":"category","axisLabel":{"rotate":55}},"yAxis":{"type":"category"},
                "visualMap":{"min":0,"max":100,"dimension":3,"calculable":true,"orient":"horizontal"},
                "series":[{"type":"heatmap","label":{"show":false},"encode":{"x":"feature","y":"model","value":"share_pct","tooltip":["policy","model","feature","share_pct","raw_score","metric"]}}]}}));
    }
    json!({"protocol_version":1,"experiment_id":id,"version":1,"title":title,
        "description":"Equal-budget independent Rust/CUDA trials. Only verified rank in the selected ring is plotted as objective. Source daemon supplies host resource readings. Progress snapshots represent the latest attempt; interrupted attempts remain in the archive and local evidence.",
        "datasets":datasets,"widgets":widgets,"layout":[
        {"title":"Scientific objective","panels":[
            {"title":"Latest state","columns":4,"widgets":["kpi-best-rank","kpi-lifted-rank","kpi-throughput","kpi-verified-lifts"]},
            {"title":"Rank vs cost","columns":3,"widgets":["rank-wall","rank-kernel","target-time"]},
            {"title":"Trial outcomes","columns":1,"widgets":["summary"]}
        ]},
        {"title":"Search dynamics","panels":[
            {"title":"Progress","columns":3,"widgets":["rank-time","plateau","dynamics-chart"]},
            {"title":"Throughput and GPU allocation","columns":3,"widgets":["throughput","interval-throughput","allocation"]}
        ]},
        {"title":"Lifting & counters","panels":[
            {"title":"Walker ranks and lift yield","columns":3,"widgets":["distribution","lift-funnel-chart","rank-buckets-chart"]},
            {"title":"Exact counters","columns":1,"widgets":["run-kpis-table"]}
        ]},
        {"title":"Adaptive controller","panels":[{"title":"Learning data","columns":3,"widgets":["observations","positive-labels","fits"]},{"title":"Model quality and cost","columns":3,"widgets":["auc","brier","training"]},{"title":"Feature importance","columns":3,"widgets":["importance-context","importance-action"]},{"title":"Diagnostics","columns":2,"widgets":["model-state","arms"]}]}
        ]})
}
/// Keep tensor identity first, even in a narrow experiment selector.
pub fn trial_title(format:&str,start:usize,target:usize,methods:&[Method],joint:&str,repeat:u32)->String{
    let policy=if methods.len()==1{
        match (methods[0],joint){
            (Method::FrontierMl,"learned")=>"Paired Ridge",
            (Method::FrontierMl,"random")=>"Random Joint",
            (m,_)=>m.name(),
        }.to_owned()
    }else{format!("{} policies",methods.len())};
    format!("{format} · {start}→{target} · {policy} · #{}",u64::from(repeat)+1)
}
pub fn trial_definition(id:&str,title:&str,methods:&[Method],identity:&Value)->Value{
    let mut d=definition(id,title,methods);
    d["description"]=json!(format!("ATS verified ring-specific search. Policies: {}. Joint mode: {}. State: {}. Reward: {}. Seed: {}. Budget: {} s; quantum: {} s; walkers: {}. Migration gap: {}. Catalog publication: {}.",
        identity["policies"].as_str().unwrap_or("?"),identity["joint_mode"].as_str().unwrap_or("?"),identity["walker_state"].as_str().unwrap_or("?"),identity["reward"].as_str().unwrap_or("?"),identity["seed"].as_str().unwrap_or("?"),identity["budget_s"],identity["quantum_s"],identity["walkers"],identity["migration_gap"],identity["catalog_publication"]));
    d["datasets"].as_array_mut().unwrap().push(json!({"id":"trial-identity-v2","mode":"snapshot","dimensions":[
        dim("ring","string"),dim("tensor","string"),dim("start_rank","integer"),dim("target_rank","integer"),dim("policies","string"),
        dim("joint_mode","string"),dim("seed","string"),number("budget_s","s",false),number("quantum_s","s",false),
        dim("walkers","integer"),dim("walker_state","string"),dim("reward","string"),dim("repeat","integer"),
        dim("migration_gap","integer"),dim("catalog_publication","boolean"),dim("campaign","string")]}));
    d["widgets"].as_array_mut().unwrap().push(json!({"id":"trial-identity-v2","title":"Experiment configuration","kind":"table","datasets":["trial-identity-v2"]}));
    d["layout"].as_array_mut().unwrap().insert(0,json!({"title":format!("{} | r{} -> r{}",identity["tensor"].as_str().unwrap_or("?"),identity["start_rank"],identity["target_rank"]),
        "panels":[{"title":"Experiment identity","columns":1,"widgets":["trial-identity-v2"]}]}));
    d
}
pub fn add_rank_reference(d:&mut Value){
    d["datasets"].as_array_mut().unwrap().push(json!({"id":"rank-reference-v2","mode":"snapshot","dimensions":[
        dim("ring","string"),{"id":"catalog_ring_rank","type":"integer","nullable":true},dim("naive_rank","integer"),{"id":"catalog_zt","type":"integer","nullable":true},
        {"id":"catalog_overall","type":"integer","nullable":true},{"id":"catalog_revision","type":"string","nullable":true},
        {"id":"catalog_sha256","type":"string","nullable":true}]}));
    d["widgets"].as_array_mut().unwrap().push(json!({"id":"rank-reference-v2","title":"Pinned rank reference","kind":"table","datasets":["rank-reference-v2"]}));
    d["layout"][0]["panels"].as_array_mut().unwrap().push(json!({"title":"Catalog reference","columns":1,"widgets":["rank-reference-v2"]}));
}
pub fn add_search_control(d:&mut Value){
    d["datasets"].as_array_mut().unwrap().extend([
        json!({"id":"plan-progress","mode":"snapshot","dimensions":[dim("plan_id","string"),dim("total","integer"),dim("offset","integer"),dim("slots","integer"),dim("completed","integer")]}),
        json!({"id":"budget-state","mode":"snapshot","dimensions":[dim("policy","string"),dim("mode","string"),number("minimum_s","s",false),
            number("stagnation_limit_s","s",true),number("maximum_s","s",true),number("elapsed_s","s",false),number("stagnation_s","s",false),
            number("probability","",true),dim("model_active","boolean"),dim("reason","string"),{"id":"rank_at_minimum","type":"integer","nullable":true}]})
    ]);
    d["widgets"].as_array_mut().unwrap().extend([
        json!({"id":"plan-progress","title":"Planned trials","kind":"table","datasets":["plan-progress"]}),
        json!({"id":"budget-state","title":"Trial time control","kind":"table","datasets":["budget-state"]})
    ]);
    d["layout"][0]["panels"].as_array_mut().unwrap().push(json!({"title":"Search control","columns":2,"widgets":["plan-progress","budget-state"]}));
}

// Keep the GPU policy identifier unchanged for progress and timing joins.
// The selector truncates long titles, so identify the bank near the front.
const BANK_DATASET: &str = "start-bank-v1";
const BANK_COUNTS: &[(&str, &str)] = &[
    ("generation", "Generation"),
    ("bank_size", "Starts"),
    ("sampled_parents", "Parents sampled"),
    ("proposals", "Proposals"),
    ("pass", "Sign parity passed"),
    ("outside", "New AB directions"),
    ("transported", "Signs carried"),
    ("replacements", "Replaced"),
    ("selected_outside", "New AB selected"),
    ("selected_transported", "Signed selected"),
];

pub fn add_start_bank(d: &mut Value, mode: &str) {
    let title = d["title"].as_str().unwrap();
    d["title"] = json!(format!("{mode} bank · {title}"));
    let mut dimensions = vec![json!({"id":"mode","label":"Bank","type":"string"})];
    dimensions.extend(BANK_COUNTS.iter().map(|(key, label)| json!({
        "id":key,"label":label,"type":"integer","min":0,"nullable":true
    })));
    for (key, label) in [("overlap_before_pct", "AB overlap before"), ("overlap_after_pct", "AB overlap after")] {
        dimensions.push(json!({"id":key,"label":label,"type":"number","unit":"%",
            "precision":5,"min":0,"max":100,"nullable":true}));
    }
    d["datasets"].as_array_mut().unwrap().push(json!({
        "id":BANK_DATASET,"mode":"snapshot","dimensions":dimensions
    }));
    d["widgets"].as_array_mut().unwrap().push(json!({
        "id":BANK_DATASET,"kind":"table","title":"Latest starting bank","datasets":[BANK_DATASET],
        "description":"Counts cover the latest bank build. New AB counts proposals outside the parent product span. Carried signs passed exact verification. Overlap is the mean percentage of shared AB products across distinct pairs of starts."
    }));
    d["layout"][0]["panels"].as_array_mut().unwrap().push(json!({
        "title":"Starting schemes","columns":1,"widgets":[BANK_DATASET]
    }));
}

pub fn start_bank_data(mode: &str, metrics: &Value) -> Map<String, Value> {
    // Whitelist only aggregate measurements. Lineages, paths and seeds stay local.
    let mut row = Map::new();
    row.insert("mode".into(), json!(mode));
    for &(key, _) in BANK_COUNTS {
        row.insert(key.into(), metrics[key].clone());
    }
    for key in ["overlap_before", "overlap_after"] {
        row.insert(format!("{key}_pct"), json!(metrics[key].as_f64().map(|x| 100.0 * x)));
    }
    let mut datasets = Map::new();
    datasets.insert(BANK_DATASET.into(), json!([row]));
    datasets
}

pub fn paired_definition(id:&str)->Value{
    let widgets:Vec<Value>=[("groups","Completed matched groups"),("rollouts","Completed GPU rollouts"),("positive_horizons","Horizons with verified rank gains"),("kernel_s","Cumulative kernel seconds")].into_iter().map(|(field,title)|
        json!({"id":field,"title":title,"kind":"chart","datasets":["paired-progress"],"option":{"xAxis":{"type":"value","name":"Wall time (s)"},"yAxis":{"type":"value","scale":true},"series":[{"type":"line","showSymbol":false,"encode":{"x":"wall_s","y":field}}]}})).collect();
    json!({"protocol_version":1,"experiment_id":id,"version":1,"title":"ATS matched episode collection",
        "description":"Independent fresh-start arm rollouts from exact matched inputs. Nested horizon observations are not independent trials.",
        "datasets":[{"id":"paired-progress","mode":"snapshot","dimensions":[number("wall_s","s",false),number("kernel_s","s",false),dim("groups","integer"),dim("rollouts","integer"),dim("positive_horizons","integer")]}],
        "widgets":widgets,"layout":[{"title":"Collection progress","panels":[{"title":"Matched evidence and cost","columns":2,"widgets":["groups","rollouts","positive_horizons","kernel_s"]}]}]})
}
pub struct Publisher{pub harvest_view:bool,tx:Option<SyncSender<Value>>,worker:Option<thread::JoinHandle<()>>,pub experiment_id:String}
impl Publisher{
    #[cfg(test)]
    pub fn open(root:&Path,title:&str,methods:&[Method])->Result<Self>{
        Self::open_id(root,title,methods,format!("ats-{}",id()))
    }
    pub fn open_id(root:&Path,title:&str,methods:&[Method],experiment_id:String)->Result<Self>{
        if !root.is_absolute()||!root.is_dir(){bail!("MV_SPOOL must be an existing absolute directory");}
        if !mv_protocol::valid_id(&experiment_id){bail!("invalid experiment ID");}
        let d=definition(&experiment_id,title,methods);
        Self::open_definition(root,d)
    }
    pub fn open_definition(root:&Path,d:Value)->Result<Self>{Self::open_with_initial(root,d,Map::new())}
    pub fn open_with_initial(root:&Path,d:Value,initial_data:Map<String,Value>)->Result<Self>{
        if !root.is_absolute()||!root.is_dir(){bail!("MV_SPOOL must be an existing absolute directory");}
        mv_protocol::validate_definition(&d)?;
        let experiment_id=d["experiment_id"].as_str().context("missing experiment ID")?.to_owned();
        let dir=root.join(&experiment_id);
        fs::create_dir_all(dir.join("definitions"))?;fs::create_dir_all(dir.join("pending"))?;
        let path=dir.join("definitions/00000001.json");
        if path.exists(){let old:Value=serde_json::from_slice(&fs::read(&path)?)?;if old!=d{bail!("immutable definition differs on resume");}}
        else{
            immutable(&path,&d)?;
            // Register before GPU initialization, data loading or the first timed checkpoint.
            // Empty datasets mean no observations yet, not a measured zero rank.
            let mid=id();
            let initial=json!({"protocol_version":1,"experiment_id":experiment_id,"measurement_id":mid,"definition_version":1,"observed_at":now(),"status":"running","datasets":initial_data});
            mv_protocol::validate_measurement(&initial,&d)?;
            immutable(&dir.join("pending").join(format!("{mid}.json")),&initial)?;
        }
        let (tx,rx)=mpsc::sync_channel::<Value>(4);
        let harvest_view=d["datasets"].as_array().unwrap().iter().any(|set|set["id"]=="lift-current");
        let eid=experiment_id.clone();
        let worker=thread::Builder::new().name("ats-mv-spool".into()).spawn(move||{
            for m in rx{
                let mid=m["measurement_id"].as_str().unwrap();
                if let Err(e)=mv_protocol::validate_measurement(&m,&d).and_then(|_|immutable(&dir.join("pending").join(format!("{mid}.json")),&m)){
                    eprintln!("[MV] publication failed ({eid}): {e:#}");
                }
            }
        })?;
        Ok(Self{harvest_view,tx:Some(tx),worker:Some(worker),experiment_id})
    }
    pub fn emit(&self,datasets:Map<String,Value>,status:&str){
        let m=json!({"protocol_version":1,"experiment_id":self.experiment_id,"measurement_id":id(),"definition_version":1,"observed_at":now(),"status":status,"datasets":datasets});
        let tx=self.tx.as_ref().unwrap();
        if status=="running"{if let Err(e)=tx.try_send(m){eprintln!("[MV] checkpoint not queued: {e}");}}
        else if let Err(e)=tx.send(m){eprintln!("[MV] terminal checkpoint not queued: {e}");}
    }
}
impl Drop for Publisher{fn drop(&mut self){self.tx.take();if let Some(t)=self.worker.take(){if t.join().is_err(){eprintln!("[MV] writer panicked");}}}}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn start_bank_snapshots_are_compact_and_keep_the_static_policy() {
        let title = "F2 · sk9 · 306→305 · static · #1 · Hensel · 2301 seeds";
        let original = trial_definition("bank-test", title, &[Method::Static], &json!({"policies":"static"}));
        assert!(original["datasets"].as_array().unwrap().iter().all(|d| d["id"] != BANK_DATASET));
        for mode in ["baseline", "random", "guided"] {
            let mut d = original.clone();
            add_search_control(&mut d);
            add_start_bank(&mut d, mode);
            add_rank_reference(&mut d);
            mv_protocol::validate_definition(&d).unwrap();
            assert!(d["title"].as_str().unwrap().starts_with(&format!("{mode} bank · F2 · sk9")));
            assert_eq!(d["layout"].as_array().unwrap().len(), original["layout"].as_array().unwrap().len());
            assert_eq!(d["datasets"].as_array().unwrap().iter().find(|ds| ds["id"] == BANK_DATASET).unwrap()["mode"], "snapshot");
            let metrics = if mode == "baseline" {
                json!({"bank_size":2301})
            } else {
                json!({"bank_size":2301,"generation":2,"sampled_parents":128,"proposals":768,"pass":730,
                    "outside":24,"transported":710,"replacements":96,"selected_outside":20,
                    "selected_transported":90,"overlap_before":0.875,"overlap_after":0.874,
                    "seed":u64::MAX,"chosen":[{"path":"private"}]})
            };
            let data = start_bank_data(mode, &metrics);
            let row = &data[BANK_DATASET][0];
            assert_eq!(row["mode"], mode);
            assert!(row.get("seed").is_none() && row.get("chosen").is_none());
            if mode == "baseline" {
                assert!(row["proposals"].is_null() && row["overlap_after_pct"].is_null());
            } else {
                assert_eq!(row["generation"], 2);
                assert_eq!(row["overlap_before_pct"], 87.5);
                assert_eq!(row["selected_transported"], 90);
            }
            let m = json!({"protocol_version":1,"experiment_id":"bank-test","measurement_id":"sample",
                "definition_version":1,"observed_at":now(),"status":"running","datasets":data});
            mv_protocol::validate_measurement(&m, &d).unwrap();
        }
    }

    #[test]fn validates_paired_definition(){let d=paired_definition("paired-test");mv_protocol::validate_definition(&d).unwrap();let m=json!({"protocol_version":1,"experiment_id":"paired-test","measurement_id":"sample","definition_version":1,"observed_at":now(),"status":"completed","datasets":{"paired-progress":[{"wall_s":1.0,"kernel_s":0.9,"groups":1,"rollouts":8,"positive_horizons":24}]}});mv_protocol::validate_measurement(&m,&d).unwrap();}
    #[test]fn trial_identity_visible_at_registration(){
        let root=std::env::temp_dir().join(id());fs::create_dir(&root).unwrap();
        let methods=[Method::FrontierMl];
        let title=trial_title("wt5",41,40,&methods,"learned",0);
        assert_eq!(title,"wt5 · 41→40 · Paired Ridge · #1");
        assert!(trial_title("ww5",64,63,&methods,"random",1).contains("Random Joint"));
        let row=json!({"ring":"ZT","tensor":"wt5","start_rank":41,"target_rank":40,"policies":"frontier-ml","joint_mode":"learned",
            "seed":"6","budget_s":180.0,"quantum_s":0.5,"walkers":4096,"walker_state":"persistent","reward":"local",
            "repeat":0,"migration_gap":0,"catalog_publication":true,"campaign":"ats-test"});
        let mut d=trial_definition("identity-test",&title,&methods,&row);
        d["session"]=json!({"id":"session-test","title":"ML evaluation","group_id":"group-test","group_title":"Screening","planned_trials":60});
        add_rank_reference(&mut d);
        add_search_control(&mut d);
        assert!(d["description"].as_str().unwrap().contains("Seed: 6."));
        mv_protocol::validate_definition(&d).unwrap();
        let mut initial=Map::new();initial.insert("trial-identity-v2".into(),json!([row]));
        initial.insert("rank-reference-v2".into(),json!([{"ring":"ZT","catalog_ring_rank":41,"naive_rank":75,"catalog_zt":41,"catalog_overall":40,"catalog_revision":"abc","catalog_sha256":"test"}]));
        initial.insert("plan-progress".into(),json!([{"plan_id":"screen-test","total":60,"offset":0,"slots":1,"completed":0}]));
        let p=Publisher::open_with_initial(&root,d.clone(),initial).unwrap();
        let registered:Value=serde_json::from_slice(&fs::read(root.join("identity-test/definitions/00000001.json")).unwrap()).unwrap();
        assert_eq!(registered["session"]["planned_trials"],60);
        let mut final_data=Map::new();
        final_data.insert("plan-progress".into(),json!([{"plan_id":"screen-test","total":60,"offset":0,"slots":1,"completed":1}]));
        final_data.insert("budget-state".into(),json!([{"policy":"frontier-ml","mode":"adaptive","minimum_s":180.0,"stagnation_limit_s":300.0,"maximum_s":null,"elapsed_s":480.1,"stagnation_s":300.1,"probability":null,"model_active":false,"reason":"stagnation","rank_at_minimum":41}]));
        p.emit(final_data,"completed");drop(p);
        let dir=root.join("identity-test/pending");
        let mut samples=Vec::new();
        for entry in fs::read_dir(dir).unwrap(){
            let m:Value=serde_json::from_slice(&fs::read(entry.unwrap().path()).unwrap()).unwrap();
            mv_protocol::validate_measurement(&m,&d).unwrap();samples.push(m);
        }
        let m=samples.iter().find(|m|m["status"]=="running").unwrap();
        assert_eq!(m["datasets"]["trial-identity-v2"][0]["tensor"],"wt5");
        assert_eq!(m["datasets"]["plan-progress"][0]["total"],60);
        let m=samples.iter().find(|m|m["status"]=="completed").unwrap();
        assert_eq!(m["datasets"]["plan-progress"][0]["completed"],1);
        assert_eq!(m["datasets"]["budget-state"][0]["reason"],"stagnation");
        fs::remove_dir_all(root).unwrap();
    }
    #[test]fn validates_definition(){mv_protocol::validate_definition(&definition("test-ats","Test",&Method::all())).unwrap();}
    #[test]fn compact_layout_and_complete_datasets(){
        let d=definition("test-ats","Test",&Method::all());
        mv_protocol::validate_definition(&d).unwrap();
        for section in d["layout"].as_array().unwrap(){
            for panel in section["panels"].as_array().unwrap(){
                for id in panel["widgets"].as_array().unwrap(){
                    let widget=d["widgets"].as_array().unwrap().iter().find(|w|w["id"]==*id).unwrap();
                    if widget["kind"]=="chart"{assert_eq!(panel["columns"],3,"desktop chart grid for {id}");}
                }
            }
        }
        let datasets=json!({
            "rank-events-static":[{"time":now(),"elapsed_s":0.0,"kernel_s":0.0,"rank":64},{"time":now(),"elapsed_s":1.123,"kernel_s":1.0,"rank":34}],
            "progress-v2-static":[{"time":now(),"elapsed_s":5.0,"kernel_s":4.9,"rank":34,"flips_per_s":100.0,"interval_flips_per_s":110.0,"flips_exact":"490","plateau_s":3.877,"training_ms":0.0,"auc":null,"brier":null,"observations":1,"positive_labels":1,"fits":0}],
            "dynamics-v1-static":[{"time":now(),"elapsed_s":5.0,"mod_rank":34,"lifted_rank":34,"resets":12,"reductions":8,"harvest_queued":0}],
            "run-kpis":[{"best_rank":34,"best_lifted_rank":34,"best_maxden":1,"flips_per_s":100.0,"flips_exact":"490","resets":12,"reductions":8,"tested":1,"mod4_pass":1,"lifted":1,"harvest_queued":0,"a2_run_id":"test-run"}],
            "lift-funnel-v1":[{"time":now(),"tested":1,"mod4_pass":1,"lifted":1,"harvest_queued":0}],
            "rank-buckets-v1":[{"rank":34,"tested":1,"general_mod4":1,"ternary_mod4":1,"lifted_zt":1,"lifted":1}],
            "target-cost":[{"policy":"static","hit_s":null,"censored_s":45.0},{"policy":"neural","hit_s":5.291,"censored_s":null}],
            "arms-v2":[{"policy":"static","arm":"f9-s4-p20000","samples":1,"discounted_reward":0.5,"kernel_s":4.9,"selected":true,"share_pct":100.0}],
            "distribution-v2":[{"policy":"static","rank":34,"count":4096,"share_pct":100.0}],
            "importance-context":[{"policy":"frontier-ml","model":"frontier-ml / GBDT","feature":"rank_ratio","share_pct":75.0,"raw_score":0.75,"metric":"normalized split gain","group":"context"}],
            "importance-action":[{"policy":"frontier-ml","model":"frontier-ml / GBDT","feature":"AnchorDrift","share_pct":25.0,"raw_score":0.25,"metric":"normalized split gain","group":"action"}],
            "model-state":[{"policy":"static","observations":1,"positive_labels":1,"negative_labels":0,"censored_labels":0,"fits":0,"state_reuses":0,"reinitializations":1,"resident_contexts":1,"active_models":"none"}],
            "summary":[{"policy":"static","start_rank":64,"best_rank":34,"target":33,"hit":false,"wall_s":45.0,"kernel_s":44.0,"time_to_target_s":null}]
        });
        let m=json!({"protocol_version":1,"experiment_id":"test-ats","measurement_id":"sample","definition_version":1,"observed_at":now(),"status":"completed","datasets":datasets});
        mv_protocol::validate_measurement(&m,&d).unwrap();
    }
    #[test]fn spool_roundtrip(){
        let root=std::env::temp_dir().join(id());fs::create_dir(&root).unwrap();
        let p=Publisher::open(&root,"Test",&[Method::Static]).unwrap();let dir=root.join(&p.experiment_id);
        let paths=fs::read_dir(dir.join("pending")).unwrap().collect::<Result<Vec<_>,std::io::Error>>().unwrap();
        assert_eq!(paths.len(),1);
        let initial:Value=serde_json::from_slice(&fs::read(paths[0].path()).unwrap()).unwrap();
        assert_eq!(initial["status"],"running");assert_eq!(initial["datasets"],json!({}));
        let mut ds=Map::new();ds.insert("progress-v2-static".into(),json!([{"time":now(),"elapsed_s":0.0,"kernel_s":0.0,"rank":64,"flips_per_s":null,"interval_flips_per_s":null,"flips_exact":"0","plateau_s":0.0,"training_ms":0.0,"auc":null,"brier":null,"observations":0,"positive_labels":0,"fits":0}]));
        ds.insert("rank-events-static".into(),json!([{"time":now(),"elapsed_s":0.0,"kernel_s":0.0,"rank":64}]));
        p.emit(ds,"completed");drop(p);
        let d:Value=serde_json::from_slice(&fs::read(dir.join("definitions/00000001.json")).unwrap()).unwrap();
        let mut statuses=vec![];
        for entry in fs::read_dir(dir.join("pending")).unwrap(){
            let m:Value=serde_json::from_slice(&fs::read(entry.unwrap().path()).unwrap()).unwrap();
            mv_protocol::validate_measurement(&m,&d).unwrap();statuses.push(m["status"].as_str().unwrap().to_owned());
        }
        statuses.sort();assert_eq!(statuses,vec!["completed","running"]);
        let p=Publisher::open_definition(&root,d).unwrap();drop(p);
        assert_eq!(fs::read_dir(dir.join("pending")).unwrap().count(),2);
        fs::remove_dir_all(root).unwrap();
    }
}
