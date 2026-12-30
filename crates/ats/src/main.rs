mod algebra;
#[cfg(any(feature="gpu",test))]
mod ab_moves;
#[cfg(any(feature="gpu",test))]
mod ab_bank;
#[cfg(any(feature="gpu",test))]
mod bank_run;
mod core;
mod harvester;
mod harvest_view;
mod lifting;
mod policy;
mod recomb;
mod search_policy;
mod slp;
mod slp_q;
mod ss4_policy;
mod ss4_discovery;
#[cfg(any(test, feature = "gpu"))]
mod ss4_mix;
mod ss4_route;
mod telemetry;
mod trap_report;
mod trap_view;
mod export;
mod witnesses;
mod catalog;
mod duration;
mod paired;
mod session;
mod time_budget;
mod screen;
#[cfg(feature="gpu")]
mod runner;
#[cfg(feature="gpu")]
mod ss4_runner;
use anyhow::{bail,Result};
use clap::{Parser,Subcommand};
use std::path::PathBuf;
use policy::{Method,RewardMode};

#[derive(Parser)]
#[command(name="ats",version,about="Adaptive Tensor Search — reproducible Rust/CUDA experiments")]
struct Cli{
    #[arg(long,default_value=".")]
    root:PathBuf,
    #[command(flatten)]
    session:session::Options,
    #[command(subcommand)]
    cmd:Cmd,
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,clap::ValueEnum,serde::Serialize,serde::Deserialize)]
#[serde(rename_all="kebab-case")]
enum WalkerState {
    /// Historical mode: changing arms restarts the single population.
    #[default]
    Restart,
    /// Preserve a separate device-resident search state for every selected arm.
    Persistent,
}
impl WalkerState {
    fn name(self)->&'static str{match self{Self::Restart=>"restart",Self::Persistent=>"persistent"}}
}
#[derive(clap::Args,Clone,Debug,serde::Serialize,serde::Deserialize)]
struct Budget{
    #[arg(long,value_enum,default_value="zt")]
    #[serde(default)]
    ring:core::SearchRing,
    /// Try a characteristic-zero lift after each finite-field trial.
    #[arg(long)]
    #[serde(default)]
    auto_lift:bool,
    /// Enable step-2 free-digit rescue in F3/F5 Hensel lifting.
    #[arg(long)]
    #[serde(default)]
    f3_quad:bool,
    /// Enable live background Harvester collecting intermediate finite-field schemes up to this rank.
    #[arg(long)]
    #[serde(default)]
    harvest_rank:Option<usize>,
    /// Maximum queued tests to start after the GPU budget ends.
    #[arg(long,default_value_t=128)]
    #[serde(default="default_harvest_drain")]
    harvest_drain:usize,
    /// Additional verified same-rank seeds for static round-robin GPU initialization.
    #[arg(long)]
    #[serde(default)]
    extra_start:Vec<PathBuf>,
    /// Static F2 start bank. Guided-1 and guided-4 avoid the last one or four parents per slot.
    #[arg(long,default_value="off",value_parser=["off","baseline","random","guided","guided-1","guided-4"])]
    #[serde(default="default_bank_mode")]
    bank_mode:String,
    /// Verified ZT parents with the same filenames and term order as the F2 starts.
    #[arg(long)]
    #[serde(default)]
    signed_starts:Option<PathBuf>,
    #[arg(skip)]
    #[serde(default)]
    signed_starts_sha256:Option<String>,
    /// Wall seconds between equal-rank bank refreshes (random or any guided mode, zero disables).
    #[arg(long,default_value_t=0)]
    #[serde(default)]
    bank_refresh_s:u32,
    /// Run mod-4 checks on workers only, even when the queue is under pressure.
    #[arg(long)]
    #[serde(default)]
    worker_mod4:bool,
    /// F2 lifting with the mod-4 filter and ternary sign search, without rational reconstruction.
    #[arg(long)]
    #[serde(default)]
    ternary_only:bool,
    /// Restart the static F2 population on a strictly better verified ternary lift.
    #[arg(long)]
    #[serde(default)]
    reseed_zt:bool,
    /// Minimum rank collected by the live Harvester.
    #[arg(long,default_value_t=1)]
    #[serde(default="default_harvest_min")]
    harvest_min:usize,
    /// Launch interval between Harvester polls from GPU walks.
    #[arg(long,default_value_t=4)]
    #[serde(default="default_harvest_every")]
    harvest_every:u64,
    /// Background CPU lifting worker threads when Harvester is enabled.
    #[arg(long,default_value_t=4)]
    #[serde(default="default_lift_threads")]
    lift_threads:usize,
    /// Hensel / support-lifting retry attempts for Harvester and post-trial auto-lift.
    #[arg(long,default_value_t=harvester::DEFAULT_HENSEL_ATTEMPTS)]
    #[serde(default="default_hensel_attempts")]
    hensel_attempts:u32,
    /// Wall seconds per trial (not total campaign time).
    #[arg(long,default_value_t=45.0)]
    seconds:f64,
    #[command(flatten)]
    #[serde(flatten)]
    time_policy:time_budget::Options,
    #[arg(long,default_value_t=5.0)]
    quantum:f64,
    #[arg(long,default_value_t=4096)]
    walkers:u32,
    #[arg(long,default_value_t=2000)]
    launch_steps:u64,
    #[arg(long,default_value_t=1)]
    seed:u64,
    #[arg(long,default_value_t=0)]
    device:u32,
    #[arg(long)]
    no_telemetry:bool,
    #[arg(long)]
    static_flags:Option<u32>,
    /// Rank slack for static and restart policies.
    #[arg(long)]
    static_slack:Option<u32>,
    /// Plateau limit for static and restart policies.
    #[arg(long)]
    static_plateau:Option<u64>,
    /// State management for adaptive and random policies (population and static controls unchanged).
    #[arg(long,value_enum,default_value="restart")]
    #[serde(default)]
    walker_state:WalkerState,
    /// Learning objective; local preserves historical behavior.
    #[arg(long,value_enum,default_value="local")]
    #[serde(default)]
    reward:RewardMode,
    /// Maximum total configurations for Evolution; initial portfolio contains eight.
    #[arg(long,default_value_t=32)]
    #[serde(default="default_max_arms")]
    max_arms:usize,
    /// Minimum consecutive observation quanta per selection in persistent adaptive mode.
    #[arg(long,default_value_t=1)]
    #[serde(default="default_min_dwell_quanta")]
    min_dwell_quanta:usize,
    /// Choose duration blocks using a fixed schedule, a random control or a validated contextual model.
    #[arg(long,value_enum,default_value="fixed")]
    #[serde(default)]
    dwell_mode:duration::Mode,
    /// Joint arm-duration selector, separate from the historical online policy.
    #[arg(long,value_enum,default_value="off")]
    #[serde(default)]
    joint_mode:paired::Mode,
    /// Append Static Advanced with Min Mode Overlap to the joint portfolio.
    #[arg(long)]
    #[serde(default)]
    min_mode_overlap: bool,
    /// Append explicitly specified ZT arms (flags:slack:plateau).
    #[arg(long, value_parser=paired::parse_arm)]
    #[serde(default)]
    extra_arm: Vec<core::Arm>,
    #[arg(long)]
    #[serde(default)]
    paired_data:Option<PathBuf>,
    #[arg(skip)]
    #[serde(default)]
    paired_sha256:Option<String>,
    /// Reinitialize a selected stale population from the global incumbent at a block boundary; zero disables.
    #[arg(long,default_value_t=0)]
    #[serde(default)]
    migration_gap:usize,
    /// Conservative upper bound on estimated persistent GPU allocations, not free VRAM.
    #[arg(long,default_value_t=8192)]
    #[serde(default="default_resident_limit")]
    resident_limit_mib:u64,
    /// Publish verified new rank candidates to Machina Visualis (enabled by default).
    #[arg(long,default_value_t=true,action=clap::ArgAction::SetTrue)]
    #[serde(default="default_publish_catalog")]
    publish_catalog:bool,
    /// Explicit opt-out for isolated timing experiments.
    #[arg(long,conflicts_with="publish_catalog")]
    #[serde(skip)]
    no_publish_catalog:bool,
    /// Opt-in SS4 algebraic escape policy configuration (all off by default).
    #[command(flatten)]
    #[serde(default)]
    ss4:ss4_policy::Ss4EscapeConfig,
    /// Optional explicit output directory for this campaign (default: work/runs/ats-<id>).
    #[arg(long)]
    #[serde(default)]
    run_dir:Option<PathBuf>,
}
fn default_publish_catalog()->bool{true}
fn default_harvest_drain()->usize{128}
fn default_harvest_min()->usize{1}
fn default_harvest_every()->u64{4}
fn default_lift_threads()->usize{4}
fn default_hensel_attempts()->u32{harvester::DEFAULT_HENSEL_ATTEMPTS}
fn default_resident_limit()->u64{8192}
fn default_max_arms()->usize{32}
fn default_min_dwell_quanta()->usize{1}
fn default_bank_mode()->String{"off".into()}
impl Budget{
    fn static_arm(&self)->core::Arm{
        let default=core::portfolio()[0];
        core::Arm{
            flags:self.static_flags.unwrap_or(default.flags),
            slack:self.static_slack.unwrap_or(default.slack),
            plateau:self.static_plateau.unwrap_or(default.plateau),
        }
    }
    fn validate(&self)->Result<()>{
        if !self.seconds.is_finite()||!self.quantum.is_finite()||self.seconds<1.0||self.quantum<0.25||self.quantum>self.seconds{bail!("require finite seconds >= 1 and 0.25 <= quantum <= seconds");}
        self.time_policy.validate(self.seconds)?;
        if self.walkers<128||self.walkers>65536||self.walkers%4!=0{bail!("walkers must be a multiple of 4 in [128,65536]");}
        if !(1..=200000).contains(&self.launch_steps){bail!("launch_steps must be in [1,200000]");}
        if !(8..=32).contains(&self.max_arms){bail!("max-arms must be in [8,32]");}
        if !(1..=64).contains(&self.min_dwell_quanta){bail!("min-dwell-quanta must be in [1,64]");}
        if self.dwell_mode!=duration::Mode::Fixed&&(self.walker_state!=WalkerState::Persistent||self.min_dwell_quanta!=1){bail!("random/learned dwell requires persistent state and min-dwell-quanta=1");}
        if self.joint_mode!=paired::Mode::Off&&(self.walker_state!=WalkerState::Persistent||self.dwell_mode!=duration::Mode::Fixed||self.min_dwell_quanta!=1||self.reward!=RewardMode::Local){bail!("joint mode requires persistent state, fixed dwell=1 and local reward");}
        paired::extended_portfolio(self.min_mode_overlap, &self.extra_arm)?;
        if (self.min_mode_overlap || !self.extra_arm.is_empty()) && self.joint_mode==paired::Mode::Off {bail!("extended portfolio requires a joint selector");}
        if (self.joint_mode==paired::Mode::Learned)!=self.paired_data.is_some(){bail!("--paired-data is required only for learned joint mode");}
        if self.migration_gap>0&&self.walker_state!=WalkerState::Persistent{bail!("migration requires persistent state");}
        if self.min_dwell_quanta>1&&self.walker_state!=WalkerState::Persistent{bail!("min-dwell-quanta > 1 requires persistent walker state");}
        if !(128..=65536).contains(&self.resident_limit_mib){bail!("resident-limit-mib must be in [128,65536]");}
        if !self.static_arm().valid(self.ring.engine()){bail!("invalid static {} arm: {}",self.ring.name(),self.static_arm().label());}
        if self.ring!=core::SearchRing::Zt && (self.joint_mode!=paired::Mode::Off || self.time_policy.budget_data.is_some()) {bail!("paired and trained budget datasets currently require ZT");}
        if !(1..=64).contains(&self.lift_threads){bail!("lift-threads must be in [1,64]");}
        if !(1..=256).contains(&self.hensel_attempts){bail!("hensel-attempts must be in [1,256]");}
        if self.harvest_every==0||self.harvest_min==0{bail!("harvest-every and harvest-min must be >= 1");}
        if (self.ternary_only||self.worker_mod4||self.reseed_zt) && (self.ring!=core::SearchRing::F2||self.harvest_rank.is_none()){
            bail!("worker-mod4, ternary-only and reseed-zt require F2 with live harvesting");
        }
        if self.extra_start.len()>=self.walkers as usize{bail!("more start schemes than walkers");}
        match self.bank_mode.as_str(){
            "off" if self.signed_starts.is_some() => bail!("--signed-starts requires --bank-mode"),
            "off"=>{},
            "baseline"|"random"|"guided"|"guided-1"|"guided-4"=>{
                if self.ring!=core::SearchRing::F2||self.extra_start.is_empty(){bail!("bank comparison requires F2 and multiple starts");}
            }
            _=>bail!("invalid bank mode"),
        }
        if self.bank_refresh_s!=0 && (!matches!(self.bank_mode.as_str(),"random"|"guided"|"guided-1"|"guided-4") || self.bank_refresh_s<5){
            bail!("--bank-refresh-s requires random or a guided mode and a period of at least five seconds");
        }
        if let Some(hr)=self.harvest_rank{
            if self.ring==core::SearchRing::Zt{bail!("--harvest-rank requires a finite-field ring (f2, f3, or f5)");}
            if hr<self.harvest_min{bail!("--harvest-rank must be >= --harvest-min");}
        }
        self.ss4.validate()?;
        if self.ss4.ss4_escape && self.ring != core::SearchRing::F2 {
            bail!("--ss4-escape requires --ring f2");
        }
        Ok(())
    }
}
#[derive(Subcommand)]
enum Cmd{
    /// Verify SS4/F2 scheme files or replay captured discovery.jsonl events on CPU.
    Ss4Analyze {
        #[arg(required=true)] files:Vec<PathBuf>,
        /// Max flip states per input (0 disables exploration).
        #[arg(long,default_value_t=512)] component_limit:usize,
        /// Bound offline work when replaying a large log.
        #[arg(long,default_value_t=64)] max_inputs:usize,
        /// Replay only this length. The input bound applies after filtering.
        #[arg(long)] only_length:Option<usize>,
        /// Write verified inputs and reduction certificates to a new directory.
        #[arg(long)] cases:Option<PathBuf>,
    },
    Doctor{#[arg(long)]gpu:bool,#[arg(long,default_value_t=0)]device:u32},
    List,
    /// Create a new research session; print its ID for subsequent runs.
    SessionNew{
        #[arg(long)]title:String,
        /// Total number of planned trials across the entire session.
        #[arg(long,required_unless_present="open",conflicts_with="open",value_parser=clap::value_parser!(u32).range(1..=1_000_000))]
        planned_trials:Option<u32>,
        /// Explicitly create a session without a fixed trial total.
        #[arg(long)]open:bool,
    },
    /// Collect matched, independently verified fresh-start arm-duration episodes.
    CollectPaired{#[command(flatten)]config:paired::Collection},
    /// Verify a dataset and evaluate the frozen transfer model on CPU before using GPU time.
    EvaluatePaired{
        #[arg(long)]data:PathBuf,
        #[arg(long)]min_mode_overlap:bool,
        #[arg(long, value_parser=paired::parse_arm)]extra_arm:Vec<core::Arm>,
        #[arg(long)]target_format:String,
        #[arg(long,default_value_t=0.5)]quantum:f64,
        #[arg(long,default_value_t=4096)]walkers:u32,
        #[arg(long,default_value_t=2000)]launch_steps:u64,
    },
    /// Freeze completed fixed-budget trajectories for the trial-wide ML controller.
    PrepareBudgetData{#[arg(long,required=true)]run:Vec<PathBuf>,#[arg(long)]out:PathBuf},
    /// Plan a sequential matrix of tensor formats, algorithms and repeats.
    Screen{
        #[arg(long)]formats:String,
        #[arg(long,default_value="static-advanced,random-joint,paired-ridge")]algorithms:String,
        #[arg(long,default_value_t=1)]repeats:u32,
        /// Optional directory containing verified <format>.scheme.txt starting witnesses.
        #[arg(long)]start_dir:Option<PathBuf>,
        #[arg(long)]target:Option<usize>,
        #[command(flatten)]budget:Budget,
    },
    Benchmark{
        #[arg(long,default_value="smoke")]
        suite:String,
        #[arg(long)]
        case:Option<String>,
        #[arg(long,default_value="all")]
        policies:String,
        #[arg(long,default_value_t=1)]
        repeats:u32,
        /// Optional directory of completed training campaigns. Same-family samples are excluded.
        #[arg(long)]
        history:Option<PathBuf>,
        #[command(flatten)]
        budget:Budget,
    },
    Search{
        #[arg(long)]
        format:String,
        #[arg(long)]
        start:Option<PathBuf>,
        /// Explicit target rank; defaults to improving the pinned record for the selected ring.
        #[arg(long)]
        target:Option<usize>,
        #[arg(long,value_enum,default_value="contextual")]
        policy:Method,
        #[arg(long)]
        history:Option<PathBuf>,
        #[command(flatten)]
        budget:Budget,
    },
    /// Lift a verified finite-field witness on CPU.
    Lift{#[arg(long)]input:PathBuf,#[arg(long)]publish_catalog:bool,#[arg(long)]f3_quad:bool,#[arg(long,default_value_t=16)]attempts:u32},
    /// Restrict a verified structured scheme from size n to n-1 by dropping one index (or --drop-all).
    Restrict{
        #[arg(long)]input:PathBuf,
        #[arg(long)]op:Option<String>,
        #[arg(long)]n:Option<usize>,
        #[arg(long)]drop:Option<usize>,
        #[arg(long)]drop_all:bool,
        #[arg(long)]out:Option<PathBuf>,
    },
    /// Exact orientation-matched total-order border extension (n -> n+1) for ss, sw, ww.
    BorderExtend{
        #[arg(long)]input:PathBuf,
        #[arg(long)]op:Option<String>,
        #[arg(long)]n:Option<usize>,
        #[arg(long,default_value_t=1)]steps:usize,
        #[arg(long)]out:PathBuf,
    },
    /// Reduce a verified ZT or Q (gcd(den, p) == 1) scheme into a native F2, F3, or F5 seed.
    ReduceMod{
        #[arg(long)]input:PathBuf,
        #[arg(long,value_enum)]ring:core::SearchRing,
        #[arg(long)]out:PathBuf,
    },
    /// Derive the exact isomorphic twin (uu<->ut, ug<->gt) for a ZT, Fp, or Q scheme.
    Twin{
        #[arg(long)]input:PathBuf,
        #[arg(long)]out:PathBuf,
    },
    /// Project w input modes onto k by setting the n diagonal entries to zero.
    ZeroDiag{
        #[arg(long)]input:PathBuf,
        #[arg(long)]op:Option<String>,
        #[arg(long)]n:Option<usize>,
        #[arg(long)]out:PathBuf,
    },
    /// Project a square ugN ZT scheme onto rectangular ug{m}x{N} across all C(N, m) subsets.
    ProjUgRect{
        #[arg(long)]input:PathBuf,
        #[arg(long)]m:usize,
        #[arg(long,default_value_t=3)]keep:usize,
        #[arg(long)]out_dir:PathBuf,
    },
    /// Exact mod-4 GF(2) ternary sign-lift for rectangular ug(p, c) in small_fg format.
    UgRectLift{
        #[arg(long)]p:usize,
        #[arg(long)]c:usize,
        #[arg(long)]f2_in:PathBuf,
        #[arg(long)]out:PathBuf,
    },
    /// Uneven general or structure-aware block recombination with exact prune-and-merge.
    Recomb{
        #[arg(long,default_value="general")]mode:String,
        #[arg(long,default_value="strassen")]outer:String,
        #[arg(long)]op:Option<String>,
        #[arg(long)]m_parts:String,
        #[arg(long)]k_parts:String,
        #[arg(long)]p_parts:String,
        #[arg(long)]inner_dir:Option<PathBuf>,
        #[arg(long)]out:PathBuf,
    },
    /// Audit PLinOpt .sms/.slp triple (exact Brent check, strict op counts, canonical/Tellegen floors).
    SlpAudit{
        #[arg(long)]prefix:PathBuf,
        #[arg(long,default_value="f2")]ring:String,
    },
    /// Optimize F2 linear maps of a PLinOpt triple via randomized Boyar-Peralta + Tellegen transposition.
    SlpBpF2{
        #[arg(long)]prefix:PathBuf,
        #[arg(long)]out_prefix:Option<PathBuf>,
        #[arg(long,default_value_t=64)]runs:usize,
        #[arg(long,default_value_t=1)]slack:u8,
        #[arg(long,default_value_t=0.5)]prob:f64,
        #[arg(long,default_value_t=1)]seed:u64,
        #[arg(long,default_value_t=4)]threads:usize,
    },
    /// Search square (d=16) or rectangular (d=17..32) alternative bases over F2 with exact verification,
    /// atomic checkpoints, .a2/stop handling, and optional Visualis v1 telemetry.
    CobF2{
        #[arg(long)]prefix:PathBuf,
        #[arg(long,default_value_t=16)]d:usize,
        #[arg(long,default_value_t=2000)]restarts:usize,
        #[arg(long,default_value_t=400)]swaps:usize,
        #[arg(long,default_value_t=64)]bp_runs:usize,
        #[arg(long,default_value_t=4)]threads:usize,
        #[arg(long,default_value_t=1)]seed:u64,
        #[arg(long,default_value_t=0.0)]time_budget_s:f64,
        #[arg(long,default_value_t=30.0)]telemetry_interval_s:f64,
        #[arg(long)]visualis_spool:Option<PathBuf>,
        #[arg(long,default_value_t=false)]no_telemetry:bool,
        #[arg(long)]experiment_id:Option<String>,
        #[arg(long)]out_prefix:Option<PathBuf>,
    },
    /// Construct exact mixed-dimension F2 CoB via reverse-peeling triangle DAGs (achieves exact C = 5.000000).
    /// Optimize an integer/dyadic linear map (.sms) via parallel signed Greedy-Intersections
    SlpOptQ{
        #[arg(long)]
        matrix:PathBuf,
        #[arg(long)]
        transpose:bool,
        #[arg(long,default_value_t=50000)]
        trials:usize,
        #[arg(long,default_value_t=16)]
        threads:usize,
        #[arg(long,default_value_t=1)]
        seed:u64,
        #[arg(long)]
        allow_row_sign:bool,
        #[arg(long)]
        out:Option<PathBuf>,
    },
    /// Search exact Q/Z[1/2] alternative-basis (CoB) factorizations using M-rows and shared pair-sum vectors H
    CobQ{
        #[arg(long)]
        matrix:PathBuf,
        #[arg(long)]
        transpose:bool,
        #[arg(long)]
        cob_init:Option<PathBuf>,
        #[arg(long,default_value_t=24)]
        d:usize,
        #[arg(long,default_value_t=1800)]
        time_budget_s:u64,
        #[arg(long,default_value_t=16)]
        threads:usize,
        #[arg(long,default_value_t=1)]
        seed:u64,
        #[arg(long)]
        bp_mode:bool,
        #[arg(long)]
        visualis_spool:Option<PathBuf>,
        #[arg(long)]
        no_telemetry:bool,
        #[arg(long)]
        experiment_id:Option<String>,
        #[arg(long)]
        out_prefix:Option<PathBuf>,
    },
    /// Ambient-16D exact diff-frequency BP CoB evaluator/searcher (never freezes ker(CoB^T))
    CobAmbientQ{
        #[arg(long)]
        matrix:PathBuf,
        #[arg(long)]
        transpose:bool,
        #[arg(long)]
        cob_init:Option<PathBuf>,
        #[arg(long)]
        fixed_cob:bool,
        #[arg(long,default_value_t=24)]
        d:usize,
        #[arg(long)]
        eval_only:bool,
        #[arg(long,default_value_t=256)]
        trials:usize,
        #[arg(long,default_value_t=1800)]
        time_budget_s:u64,
        #[arg(long,default_value_t=16)]
        threads:usize,
        #[arg(long,default_value_t=1)]
        seed:u64,
        #[arg(long)]
        visualis_spool:Option<PathBuf>,
        #[arg(long)]
        no_telemetry:bool,
        #[arg(long)]
        experiment_id:Option<String>,
        #[arg(long)]
        title:Option<String>,
        #[arg(long)]
        session_title:Option<String>,
        #[arg(long)]
        session_id:Option<String>,
        #[arg(long)]
        group_title:Option<String>,
        #[arg(long)]
        tensor:Option<String>,
        #[arg(long)]
        target:Option<usize>,
        #[arg(long)]
        out_prefix:Option<PathBuf>,
    },
    /// Sweep GL_4(F_2)^3 isotropies on an exact C=5/1 4x4:47 factorization to minimize CoB/ONE_SHOT_N4
    CobIsoF2{
        #[arg(long)]
        prefix:PathBuf,
        #[arg(long,default_value_t=1800)]
        time_budget_s:u64,
        #[arg(long,default_value_t=16)]
        threads:usize,
        #[arg(long,default_value_t=128)]
        bp_runs:usize,
        #[arg(long,default_value_t=1)]
        seed:u64,
        #[arg(long)]
        coord_descent:bool,
        #[arg(long,default_value_t=192)]
        top_k:usize,
        #[arg(long)]
        visualis_spool:Option<PathBuf>,
        #[arg(long)]
        no_telemetry:bool,
        #[arg(long)]
        experiment_id:Option<String>,
        #[arg(long)]
        out_prefix:Option<PathBuf>,
    },
    CobExactF2{
        #[arg(long)]prefix:PathBuf,
        #[arg(long,default_value_t=4000)]trials:usize,
        #[arg(long,default_value_t=128)]bp_runs:usize,
        #[arg(long,default_value_t=8)]threads:usize,
        #[arg(long,default_value_t=1)]seed:u64,
        #[arg(long)]out_prefix:Option<PathBuf>,
    },
    /// Construct exact mixed-dimension Z CoB via reverse-peeling triangle DAGs + Tellegen transposition
    CobExactZt{
        #[arg(long)]scheme:PathBuf,
        #[arg(long,default_value="auto")]p_mode:String,
        #[arg(long)]peel_p:bool,
        #[arg(long,default_value_t=4000)]trials:usize,
        #[arg(long,default_value_t=1000)]bp_trials:usize,
        #[arg(long,default_value_t=8)]threads:usize,
        #[arg(long,default_value_t=42)]seed:u64,
        #[arg(long)]out_prefix:Option<PathBuf>,
    },
    Resume{#[arg(long)]run:PathBuf},
    /// Import completed trials and/or retry the durable catalog queue without CUDA.
    PublishCatalog{#[arg(long)]run:Vec<PathBuf>,#[arg(long)]paired_data:Vec<PathBuf>},
    /// Export compact, independently verified and path-redacted evidence for Git.
    Export{#[arg(long)]run:PathBuf,#[arg(long)]out:PathBuf,#[arg(long)]include_observations:bool},
}
fn methods(s:&str)->Result<Vec<Method>>{
    use clap::ValueEnum;
    if s=="all"{return Ok(Method::all());}
    let mut m=Vec::new();
    for x in s.split(','){let v=Method::from_str(x,true).map_err(anyhow::Error::msg)?;if m.contains(&v){bail!("duplicate policy {x}");}m.push(v);}
    if m.is_empty(){bail!("empty policy selection");}Ok(m)
}
fn main()->Result<()>{
    let cli=Cli::parse();
    match cli.cmd{
        Cmd::Ss4Analyze{files,component_limit,max_inputs,only_length,cases}=>ss4_discovery::analyze(files,component_limit,max_inputs,only_length,cases),
        Cmd::SessionNew{title,planned_trials,open:_}=>{println!("{}",cli.session.create(&cli.root,&title,planned_trials)?);Ok(())},
        Cmd::PrepareBudgetData{run,out}=>time_budget::prepare(&run,&out),
        Cmd::Screen{formats,algorithms,repeats,start_dir,target,mut budget}=>{
            budget.publish_catalog &= !budget.no_publish_catalog;
            let context=cli.session.resolve(&cli.root)?;
            let jobs=screen::jobs(&formats,&algorithms,repeats,start_dir.as_deref(),target,&budget,context.catalog.as_deref())?;
            #[cfg(feature="gpu")]{
                let total=session::trial_count(jobs.len(),1,repeats)?;
                let context=context.ensure_plan(&cli.root,"ATS Screening",total)?;
                screen::execute(&cli.root,jobs,repeats,context)
            }
            #[cfg(not(feature="gpu"))]{let _=(jobs,context);bail!("screen requires GPU support")}
        }
        Cmd::EvaluatePaired{data,min_mode_overlap,extra_arm,target_format,quantum,walkers,launch_steps}=>{
            let fmt=fmm::scheme::Format::parse(&target_format).map_err(anyhow::Error::msg)?;
            if std::fs::metadata(&data)?.len()>128*1024*1024{bail!("paired dataset exceeds 128 MiB");}
            let digest=core::digest(&std::fs::read(&data)?);
            let mut model=paired::Controller::new(paired::Mode::Learned,0,min_mode_overlap);
            model.arms=paired::extended_portfolio(min_mode_overlap,&extra_arm)?;
            model.load(&data,&digest,&fmt.to_string(),quantum,walkers,launch_steps)?;
            println!("{}",serde_json::to_string_pretty(&model.diagnostics())?);
            Ok(())
        }
        Cmd::CollectPaired{mut config}=>{
            config.session=cli.session.resolve(&cli.root)?.session;
            let formats=config.validate()?;
            #[cfg(feature="gpu")]{runner::collect_paired(&cli.root,config,formats)}
            #[cfg(not(feature="gpu"))]{let _=(config,formats);bail!("paired collection requires GPU support")}
        }
        Cmd::List=>{for c in core::cases(&cli.root)?{println!("{}\t{}\t{}\t{} -> {}",c.id,c.suite,c.format,c.start_rank,c.target);}for m in Method::all(){println!("policy\t{}",m.name());}Ok(())}
        Cmd::Doctor{gpu,device}=>{
            for c in core::cases(&cli.root)?{c.load(&cli.root)?;println!("verified {} ({} rank {})",c.id,c.ring.name(),c.start_rank);}
            mv_protocol::validate_definition(&telemetry::definition("doctor","ATS doctor",&Method::all()))?;
            println!("telemetry definition: valid");
            match telemetry::configured_spool(){Ok(Some(p))=>println!("MV spool: {} (exists={})",p.display(),p.is_dir()),Ok(None)=>println!("MV spool not configured"),Err(e)=>eprintln!("MV configuration error: {e}")};
            if gpu{
                #[cfg(feature="gpu")]{runner::doctor(device)?;}
                #[cfg(not(feature="gpu"))]{let _=device;bail!("binary built without GPU support");}
            }
            Ok(())
        }
        Cmd::Benchmark{suite,case,policies,repeats,history,mut budget}=>{
            budget.publish_catalog &= !budget.no_publish_catalog;
            budget.validate()?;if repeats==0||repeats>100{bail!("repeats must be in [1,100]");}
            let selected:Vec<_>=core::cases(&cli.root)?.into_iter().filter(|c|case.as_ref().map_or(suite=="all"||c.suite==suite,|id|c.id==*id)).collect();
            if selected.is_empty(){bail!("no matching benchmark cases");}
            let methods=methods(&policies)?;
            #[cfg(feature="gpu")]{
                let total=session::trial_count(selected.len(),methods.len(),repeats)?;
                let context=cli.session.resolve(&cli.root)?.ensure_plan(&cli.root,"ATS Benchmark",total)?;
                runner::start(&cli.root,selected,methods,repeats,history,budget,context)
            }
            #[cfg(not(feature="gpu"))]{let _=(methods,history,budget);bail!("benchmark requires a GPU-enabled build")}
        }
        Cmd::Search{format,start,target,policy,history,mut budget}=>{
            use fmm::scheme::{Format,Scheme};
            budget.publish_catalog &= !budget.no_publish_catalog;
            budget.validate()?;
            let fmt=Format::parse(&format).map_err(anyhow::Error::msg)?;
            let seed=match &start{Some(p)=>Scheme::parse(&std::fs::read_to_string(p)?).map_err(anyhow::Error::msg)?,None=>Scheme::naive_in(fmt,budget.ring.engine())};
            seed.verify().map_err(anyhow::Error::msg)?;
            if seed.fmt!=fmt||seed.ring!=budget.ring.engine(){bail!("search requires a matching ring and format");}
            let context=cli.session.resolve(&cli.root)?;
            let format=fmt.to_string();
            let target=match target{Some(value)=>value,None=>session::improvement_target(&format,budget.ring,Scheme::naive_in(fmt,budget.ring.engine()).rank(),seed.rank(),context.catalog.as_deref())?};
            let c=core::Case{ring:budget.ring,id:"custom".into(),suite:"frontier".into(),format,seed:start.map(|p|std::fs::canonicalize(p)).transpose()?,start_rank:seed.rank(),target};
            if c.target==0||c.target>=c.start_rank{bail!("target must be positive and below start rank");}
            #[cfg(feature="gpu")]{runner::start(&cli.root,vec![c],vec![policy],1,history,budget,context)}
            #[cfg(not(feature="gpu"))]{let _=(policy,history,c,budget,context);bail!("search requires a GPU-enabled build")}
        }
        Cmd::Lift{input,publish_catalog,f3_quad,attempts}=>lifting::command(&cli.root,&input,publish_catalog,f3_quad,attempts),
        Cmd::Restrict{input,op,n,drop,drop_all,out}=>algebra::cmd_restrict(&input,op.as_deref(),n,drop,drop_all,out.as_deref()),
        Cmd::BorderExtend{input,op,n,steps,out}=>algebra::cmd_border_extend(&input,op.as_deref(),n,steps,&out),
        Cmd::ReduceMod{input,ring,out}=>algebra::cmd_reduce_mod(&input,ring,&out),
        Cmd::Twin{input,out}=>algebra::cmd_twin(&input,&out),
        Cmd::ZeroDiag{input,op,n,out}=>recomb::cmd_zero_diag(&input,op.as_deref(),n,&out),
        Cmd::ProjUgRect{input,m,keep,out_dir}=>recomb::cmd_proj_ug_rect(&input,m,keep,&out_dir),
        Cmd::UgRectLift{p,c,f2_in,out}=>recomb::cmd_ug_rect_lift(p,c,&f2_in,&out),
        Cmd::Recomb{mode,outer,op,m_parts,k_parts,p_parts,inner_dir,out}=>recomb::cmd_recomb(&mode,&outer,op.as_deref(),&m_parts,&k_parts,&p_parts,inner_dir.as_deref(),&out),
        Cmd::SlpAudit{prefix,ring}=>slp::cmd_slp_audit(&prefix,&ring),
        Cmd::SlpBpF2{prefix,out_prefix,runs,slack,prob,seed,threads}=>slp::cmd_slp_bp_f2(&prefix,out_prefix.as_deref(),runs,slack,prob,seed,threads),
        Cmd::CobF2{prefix,d,restarts,swaps,bp_runs,threads,seed,time_budget_s,telemetry_interval_s,visualis_spool,no_telemetry,experiment_id,out_prefix}=>slp::cmd_cob_f2(slp::CobF2Config{prefix,d,restarts,swaps,bp_runs,threads,seed,time_budget_s,telemetry_interval_s,visualis_spool,no_telemetry,experiment_id,out_prefix}),
        Cmd::SlpOptQ{matrix,transpose,trials,threads,seed,allow_row_sign,out}=>slp_q::cmd_slp_opt_q(&matrix,transpose,trials,threads,seed,allow_row_sign,out.as_deref()),
        Cmd::CobQ{matrix,transpose,cob_init,d,time_budget_s,threads,seed,bp_mode,visualis_spool,no_telemetry,experiment_id,out_prefix}=>slp_q::cmd_cob_q(&matrix,transpose,cob_init.as_deref(),d,time_budget_s,threads,seed,bp_mode,visualis_spool.as_deref(),no_telemetry,experiment_id.as_deref(),out_prefix.as_deref()),
        Cmd::CobAmbientQ{matrix,transpose,cob_init,fixed_cob,d,eval_only,trials,time_budget_s,threads,seed,visualis_spool,no_telemetry,experiment_id,title,session_title,session_id,group_title,tensor,target,out_prefix}=>slp_q::cmd_cob_ambient_q(&matrix,transpose,cob_init.as_deref(),fixed_cob,d,eval_only,trials,time_budget_s,threads,seed,visualis_spool.as_deref(),no_telemetry,experiment_id.as_deref(),title.as_deref(),session_title.as_deref(),session_id.as_deref(),group_title.as_deref(),tensor.as_deref(),target,out_prefix.as_deref()),
        Cmd::CobIsoF2{prefix,time_budget_s,threads,bp_runs,seed,coord_descent,top_k,visualis_spool,no_telemetry,experiment_id,out_prefix}=>slp::cmd_cob_iso_f2(&prefix,time_budget_s,threads,bp_runs,seed,coord_descent,top_k,visualis_spool.as_deref(),no_telemetry,experiment_id.as_deref(),out_prefix.as_deref()),
        Cmd::CobExactF2{prefix,trials,bp_runs,threads,seed,out_prefix}=>slp::cmd_cob_exact_f2(&prefix,trials,bp_runs,threads,seed,out_prefix.as_deref()),
        Cmd::CobExactZt{scheme,p_mode,peel_p,trials,bp_trials,threads,seed,out_prefix}=>slp_q::cmd_cob_exact_zt(&scheme,&p_mode,peel_p,trials,bp_trials,threads,seed,out_prefix.as_deref()),
        Cmd::Export{run,out,include_observations}=>export::export(&run,&out,include_observations),
        Cmd::PublishCatalog{run,paired_data}=>{let root=std::fs::canonicalize(&cli.root)?;for path in run{catalog::import_run(&root,&path)?;}for path in paired_data{catalog::import_paired(&root,&path)?;}catalog::flush_verbose(&root)?;Ok(())}
        Cmd::Resume{run}=>{
            #[cfg(feature="gpu")]{runner::resume(&cli.root,&run)}
            #[cfg(not(feature="gpu"))]{let _=run;bail!("resume requires a GPU-enabled build")}
        }
    }
}

#[cfg(test)]
mod publication_cli_tests{
    use super::*;
    #[test]fn parse_ring_options(){
        for (name,ring) in [("zt",core::SearchRing::Zt),("f2",core::SearchRing::F2),("f3",core::SearchRing::F3),("f5",core::SearchRing::F5)]{
            for args in [vec!["ats","search","--format","sw4","--ring",name],vec!["ats","screen","--formats","sw4","--ring",name]]{
                let c=Cli::try_parse_from(args).unwrap();
                let b=match c.cmd{Cmd::Search{budget,..}|Cmd::Screen{budget,..}=>budget,_=>panic!()};
                assert_eq!(b.ring,ring);
                b.validate().unwrap();
            }
        }
        assert!(Cli::try_parse_from(["ats","search","--format","sw4","--ring","f7"]).is_err());
    }
    #[test]fn static_arm_overrides(){
        let parse=|args:&[&str]|{
            let cli=Cli::try_parse_from(["ats","search","--format","kw5"].into_iter().chain(args.iter().copied())).unwrap();
            let Cmd::Search{budget,..}=cli.cmd else{panic!("wrong command")};
            budget
        };
        let b=parse(&["--static-flags","131177","--static-slack","8","--static-plateau","100000"]);
        let expected=core::Arm{flags:131177,slack:8,plateau:100000};
        b.validate().unwrap();
        for method in [Method::Static,Method::Restart]{
            let p=policy::Policy::new(method,4000,Some(b.static_arm()),0.5);
            assert_eq!(p.arms[0],expected);
        }
        assert_eq!(policy::Policy::new(Method::Random,4000,Some(b.static_arm()),0.5).arms[0],core::portfolio()[0]);
        assert_eq!(parse(&[]).static_arm(),core::portfolio()[0]);
        assert_eq!(parse(&["--static-slack","8"]).static_arm().slack,8);
        for args in [["--static-slack","1"],["--static-slack","13"],["--static-plateau","999"],["--static-plateau","200001"],["--static-flags","1"]]{
            assert!(parse(&args).validate().is_err());
        }
        parse(&["--static-flags","46653"]).validate().unwrap();
    }
    #[test]fn new_session_requires_a_positive_trial_count(){
        assert!(Cli::try_parse_from(["ats","session-new","--title","Evaluation"]).is_err());
        for invalid in ["0","-1","1000001"]{
            assert!(Cli::try_parse_from(["ats","session-new","--title","Evaluation","--planned-trials",invalid]).is_err());
        }
        let cli=Cli::try_parse_from(["ats","session-new","--title","Evaluation","--planned-trials","24"]).unwrap();
        let Cmd::SessionNew{planned_trials,..}=cli.cmd else{panic!("wrong command")};
        assert_eq!(planned_trials,Some(24));
        let cli=Cli::try_parse_from(["ats","session-new","--title","Evaluation","--open"]).unwrap();
        let Cmd::SessionNew{planned_trials,open,..}=cli.cmd else{panic!("wrong command")};
        assert!(open&&planned_trials.is_none());
        assert!(Cli::try_parse_from(["ats","session-new","--title","Evaluation","--open","--planned-trials","24"]).is_err());
    }
    #[test]fn publication_default_and_legacy_flag(){
        for (args,want) in [(vec!["ats","benchmark"],true),(vec!["ats","benchmark","--publish-catalog"],true),(vec!["ats","benchmark","--no-publish-catalog"],false),
            (vec!["ats","search","--format","ww5"],true),(vec!["ats","search","--format","ww5","--no-publish-catalog"],false)]{
            let cli=Cli::try_parse_from(args).unwrap();
            let b=match cli.cmd{Cmd::Benchmark{budget,..}|Cmd::Search{budget,..}=>budget,_=>panic!("wrong command")};
            assert_eq!(b.publish_catalog&&!b.no_publish_catalog,want);
        }
        let cli=Cli::try_parse_from(["ats","collect-paired","--out","test.json"]).unwrap();
        let Cmd::CollectPaired{config}=cli.cmd else{panic!("wrong command")};assert!(!config.no_publish_catalog);
        assert!(Cli::try_parse_from(["ats","search","--format","ww5","--session","session-test"]).is_err());
        assert!(Cli::try_parse_from(["ats","search","--format","ww5","--session","session-test","--experiment","Naive screening"]).is_ok());
        let cli=Cli::try_parse_from(["ats","publish-catalog","--run","ats-one","--run","ats-two"]).unwrap();
        let Cmd::PublishCatalog{run,..}=cli.cmd else{panic!("wrong command")};assert_eq!(run.len(),2);
    }
    #[test]fn ss4_escape_flags_default_off_zero_regression(){
        let cli=Cli::try_parse_from(["ats","search","--format","ss4","--ring","f2"]).unwrap();
        let Cmd::Search{budget,..}=cli.cmd else{panic!("wrong command")};
        assert!(!budget.ss4.ss4_escape);
        assert!(!budget.ss4.ss4_route_c32);
        assert!(!budget.ss4.ss4_detach_best);
        assert!(!budget.ss4.ss4_trace_origins);
        assert!(!budget.ss4.ss4_pivot_mix);
        let mut config = budget.ss4.clone();
        config.ss4_escape = true;
        config.ss4_trace_origins = true;
        assert!(config.validate().is_err());
        config.ss4_trace_origins = false;
        config.ss4_detach_best = true;
        assert!(config.validate().is_err());
        config.ss4_route_c32 = true;
        config.validate().unwrap();
        assert!(!config.ss4_half_shift);
        assert_eq!(config.ss4_shift_trace_ones, 0);
        config.ss4_shift_trace_ones = 5;
        assert!(config.validate().is_err());
        config.ss4_shift_trace_ones = 0;
        config.ss4_half_shift = true;
        assert!(config.validate().is_err());
        config.ss4_half_shift = false;
        assert!(!config.ss4_shift_core);
        config.ss4_shift_core = true;
        assert!(config.validate().is_err());
        config.ss4_shift_core = false;
        assert!(!config.ss4_link_mix);
        config.ss4_link_mix = true;
        assert!(config.validate().is_err());
        config.ss4_pivot_mix = true;
        assert!(config.validate().is_err());
        config.ss4_trace_origins = true;
        config.validate().unwrap();
        config.ss4_shift_core = true;
        assert!(config.validate().is_err());
        config.ss4_link_mix = false;
        config.validate().unwrap();
        config.ss4_half_shift = true;
        config.validate().unwrap();
        config.ss4_shift_trace_ones = 5;
        config.validate().unwrap();
        assert_eq!(config.ss4_trace_guard_steps, 0);
        config.ss4_trace_guard_steps = 2048;
        assert!(config.validate().is_err());
        config.ss4_shift_trace_ones = 3;
        config.validate().unwrap();
        config.ss4_trace_guard_steps = 2049;
        assert!(config.validate().is_err());
        assert!(!config.ss4_coupled_shift);
        config.ss4_trace_guard_steps = 2048;
        config.ss4_coupled_shift = true;
        assert!(config.validate().is_err());
        config.ss4_half_shift = false;
        assert!(config.validate().is_err());
        config.ss4_shift_trace_ones = 0;
        config.validate().unwrap();
        config.ss4_shift_core = false;
        assert!(config.validate().is_err());
        config.ss4_shift_core = true;
        config.ss4_coupled_shift = false;
        config.ss4_half_shift = true;
        config.ss4_trace_guard_steps = 0;
        config.ss4_shift_trace_ones = 6;
        assert!(config.validate().is_err());
        assert!(budget.run_dir.is_none());
        assert_eq!(budget.static_arm(),core::portfolio()[0]);
        budget.validate().unwrap();
        let def=telemetry::definition("default-reg-test","Default",&[Method::Static]);
        assert!(def["datasets"].as_array().unwrap().iter().all(|d|d["id"]!="trap-kpis-v2"));
        assert!(def["layout"].as_array().unwrap().iter().all(|s|s["title"]!="Trap & Orbit Telemetry"));

        // Opt-in flags parse and validate cleanly for F2, rejected for ZT.
        let cli_on=Cli::try_parse_from([
            "ats","search","--format","ss4","--ring","f2","--ss4-escape",
            "--escape-frac","0.75","--trap-stall-steps","256","--elliptic-protect-steps","16"
        ]).unwrap();
        let Cmd::Search{budget:b_on,..}=cli_on.cmd else{panic!("wrong command")};
        assert!(b_on.ss4.ss4_escape);
        b_on.validate().unwrap();

        let cli_zt=Cli::try_parse_from(["ats","search","--format","ss4","--ring","zt","--ss4-escape"]).unwrap();
        let Cmd::Search{budget:b_zt,..}=cli_zt.cmd else{panic!("wrong command")};
        assert!(b_zt.validate().is_err());
    }
}
