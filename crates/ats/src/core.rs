use anyhow::{bail, Context, Result};
use fmm::scheme::{Format, Ring, Scheme};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::{Path, PathBuf}};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub suite: String,
    pub format: String,
    pub seed: Option<PathBuf>,
    pub start_rank: usize,
    pub target: usize,
}
pub fn cases(root: &Path) -> Result<Vec<Case>> {
    Ok(serde_json::from_slice(&fs::read(root.join("benchmarks/suite.json"))?)?)
}
pub fn digest(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }
impl Case {
    pub fn load(&self, root: &Path) -> Result<Scheme> {
        let fmt = Format::parse(&self.format).map_err(anyhow::Error::msg)?;
        let s = match &self.seed {
            Some(p) => Scheme::parse(&fs::read_to_string(root.join(p))?)
                .map_err(anyhow::Error::msg)?,
            None => Scheme::naive_in(fmt, Ring::ZT),
        };
        s.verify().map_err(anyhow::Error::msg).context(self.id.clone())?;
        if s.fmt != fmt || s.ring != Ring::ZT || s.rank() != self.start_rank || self.target >= self.start_rank {
            bail!("manifest mismatch for {}", self.id);
        }
        Ok(s)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Arm { pub flags: u32, pub slack: u32, pub plateau: u64 }
impl Arm {
    pub fn label(self) -> String { format!("f{}-s{}-p{}", self.flags,self.slack,self.plateau) }
    pub fn valid(self) -> bool {
        self.flags & 9 == 9 && self.flags < (1<<18)
        && self.flags & (128|256) == 0 // ZT study: F3-only lambda controls excluded
        && (self.flags & (2048|8192) == 0 || self.flags & 1024 != 0)
        && (self.flags & 65536 == 0 || self.flags & 32 != 0)
        && (self.flags & 32768 == 0 || self.flags & 4096 != 0)
        && (2..=12).contains(&self.slack) && (1000..=200000).contains(&self.plateau)
    }
}
pub fn portfolio() -> Vec<Arm> {
    [
        (9,4,20000), (1597,4,20000), (132669,4,20000),
        (9|2|4|16|32|64,6,20000),
        (9|32|65536|131072,8,20000),
        (9|512|1024|2048|16384,6,20000),
        (9|512|4096|32768,6,20000),
        (9|32|64|131072,8,100000),
    ].into_iter().map(|(flags,slack,plateau)| Arm{flags,slack,plateau}).collect()
}
pub const CONTEXT: usize = 15;
pub const FEATURES: usize = CONTEXT+18+2;
pub fn context(s:&Scheme, initial:usize, target:usize, plateau:f64, last_rate:f64, last_reset:f64) -> [f64;CONTEXT] {
    use std::collections::HashMap;
    let dims=s.fmt.dims(); let r=s.rank().max(1);
    let mut density=[0.;3]; let mut shared=[0.;3]; let mut max_group=[0.;3];
    for d in 0..3 {
        let mut counts=HashMap::<(u128,u128),usize>::new();
        for (i,p) in s.terms.iter().enumerate() {
            let n=s.neg.get(i).map(|t|t[d]).unwrap_or(0);
            let mut pair=(p[d],n);
            if pair.0 > pair.1 { pair=(pair.1,pair.0); }
            density[d]+=(p[d]|n).count_ones() as f64;
            *counts.entry(pair).or_default()+=1;
        }
        density[d]/=(r*dims[d].max(1)) as f64;
        shared[d]=counts.values().map(|&n|n.saturating_sub(1)).sum::<usize>() as f64/r as f64;
        max_group[d]=counts.values().copied().max().unwrap_or(0) as f64/r as f64;
    }
    [dims[0] as f64/128.,dims[1] as f64/128.,dims[2] as f64/128.,
     (r as f64/initial.max(1) as f64).min(2.),
     r.saturating_sub(target) as f64/initial.max(1) as f64,
     density[0],density[1],density[2],shared[0],shared[1],shared[2],
     max_group.into_iter().fold(0.,f64::max),
     plateau.ln_1p()/8.,last_rate.clamp(0.,1.),last_reset.clamp(0.,1.)]
}
pub fn features(x:&[f64;CONTEXT],a:Arm)->Vec<f64>{
    let mut v=x.to_vec();
    v.extend((0..18).map(|i| f64::from((a.flags>>i)&1)));
    v.push(a.slack as f64/12.); v.push((a.plateau as f64).ln()/12.);
    v
}
pub fn atomic_write(path:&Path,bytes:&[u8])->Result<()> {
    use std::io::Write;
    let parent=path.parent().context("missing parent")?;
    fs::create_dir_all(parent)?;
    let tmp=parent.join(format!(".{}-{:016x}.tmp",std::process::id(),rand::random::<u64>()));
    let mut f=fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let res=(||->Result<()> { f.write_all(bytes)?; f.sync_all()?; fs::rename(&tmp,path)?; fs::File::open(parent)?.sync_all()?; Ok(()) })();
    if res.is_err(){let _=fs::remove_file(tmp);}
    res
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn valid_portfolio(){ assert!(portfolio().iter().all(|a| a.valid())); }
    #[test] fn verify_manifest(){let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");for c in cases(&root).unwrap(){c.load(&root).unwrap();}}
    #[test] fn feature_shape(){let s=Scheme::naive_in(Format::parse("sw4").unwrap(),Ring::ZT); let f=features(&context(&s,s.rank(),33,0.,0.,0.),portfolio()[0]); assert_eq!(f.len(),FEATURES);assert!(f.iter().all(|x|x.is_finite()));}
}
