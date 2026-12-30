//! One fresh FMM search per genome. Reuse only the loaded code and scratch space.
use super::*;
use fmm::gpu::{GpuParams, GpuSearch};
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::ptr;

const GROUPS: usize = 256;
const CAPACITY: u32 = TEST_TICKS;
const _: () = assert!(TRAIN_TICKS <= CAPACITY);
const FLAGS: u32 = 199791;
// With kGroupReduce and without kAllSlotGroup a successful group_reduce
// exits the probe loop before either flips or misses is incremented.
// kAllSlotGroup would allow an extra group probe during a plus burst.
const _: () = assert!(FLAGS & 2 != 0 && FLAGS & (1 << 23) == 0);

fn checked_outcome(totals: [u64; 4], expected: u64) -> Result<Outcome> {
    let [flips, misses, plus, groups] = totals;
    let steps = flips
        .checked_add(misses)
        .and_then(|v| v.checked_add(groups))
        .context("CUDA counter overflow")?;
    ensure!(
        steps == expected,
        "CUDA step mismatch: {steps} expected {expected}, flips={flips}, misses={misses}, group_reductions={groups}, plus={plus}"
    );
    Ok(Outcome {
        steps,
        flips,
        plus,
        group_reductions: Some(groups),
        ..Default::default()
    })
}
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/atse_plan.cubin"));
#[repr(align(16))]
struct Image([u8; IMAGE.len()]);
static CUBIN: Image = Image(*include_bytes!(concat!(
    env!("OUT_DIR"),
    "/atse_plan.cubin"
)));

#[link(name = "atse_bridge", kind = "static")]
unsafe extern "C" {
    fn atse_open(image: *const u8, groups: u32, ticks: u32, m: *mut *mut c_void) -> *const c_char;
    fn atse_close(m: *mut c_void);
    fn atse_run(
        m: *mut c_void,
        h: *mut c_void,
        genomes: *const Genome,
        groups: u32,
        chunk: u32,
        ticks: u32,
        mask: u32,
        log: *mut u32,
        totals: *mut u64,
        ms: *mut f32,
    ) -> *const c_char;
}

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The bridge returns only static C strings or CUDA runtime error descriptions.
        anyhow::bail!(
            "ATS-E CUDA: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

pub struct Device(*mut c_void);
impl Drop for Device {
    fn drop(&mut self) {
        unsafe { atse_close(self.0) }
    }
}

fn init(g: Genome, panel: &[Group], groups: usize, seed: u64) -> Result<GpuSearch> {
    ensure!(!panel.is_empty() && groups.is_multiple_of(panel.len()));
    let starts: Vec<_> = panel
        .iter()
        .flat_map(|group| group.starts.iter().chain(&group.starts).cloned())
        .collect();
    ensure!(starts.len() == 8 * panel.len());
    let p = GpuParams {
        walks: (8 * groups) as u32,
        seed,
        flags: FLAGS,
        slack: g.slack.into(),
        probes: g.probes.into(),
        plateau: g.plateau.into(),
        target: 0,
        plus_denom: 0,
        wide: 0,
        ring: 0,
    };
    let gpu = GpuSearch::new_multi(&starts, p).map_err(anyhow::Error::msg)?;
    let lengths = gpu.best_ranks().map_err(anyhow::Error::msg)?;
    ensure!(
        gpu.slots == 2
            && lengths
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == starts[i % starts.len()].rank()),
        "unexpected FMM initial layout"
    );
    Ok(gpu)
}

impl Device {
    pub fn open() -> Result<Self> {
        let mut m = ptr::null_mut();
        // The immutable cubin outlives the CUDA module.
        check(unsafe { atse_open(CUBIN.0.as_ptr(), GROUPS as u32, CAPACITY, &mut m) })?;
        ensure!(!m.is_null());
        Ok(Self(m))
    }

    fn launch(
        &mut self,
        gpu: &mut GpuSearch,
        g: Genome,
        ticks: u32,
    ) -> Result<(Outcome, f64, Vec<u32>)> {
        let groups = gpu.walks / 8;
        ensure!(groups > 0 && groups <= GROUPS && ticks > 0 && ticks <= CAPACITY);
        let genomes = vec![g; groups];
        let mut log = vec![0u32; groups * ticks as usize];
        let mut totals = [0u64; 4];
        let mut ms = 0f32;
        let mask = if g.copies == 0 {
            u32::MAX
        } else {
            u32::from(g.period_mask)
        };
        // All host slices cover the capacity used by this call. The adapter checks
        // h and waits for the last event before reading counters and returning.
        check(unsafe {
            atse_run(
                self.0,
                gpu.as_raw_handle(),
                genomes.as_ptr(),
                groups as u32,
                CHUNK as u32,
                ticks,
                mask,
                log.as_mut_ptr(),
                totals.as_mut_ptr(),
                &mut ms,
            )
        })?;
        let mut outcome = checked_outcome(totals, gpu.walks as u64 * CHUNK * u64::from(ticks))?;
        let used = (1..ticks).filter(|t| t & mask == 0).count() * groups;
        log.truncate(used);
        outcome.copies = log
            .iter()
            .map(|&v| u64::from(v != 0) + u64::from(v > 255))
            .sum();
        Ok((outcome, f64::from(ms) * 0.001, log))
    }

    // One deterministic conformance check against the established FMM host API.
    // Use a separate continuation stream and exclude both runs from selection.
    pub fn parity(&mut self, panel: &[Group]) -> Result<serde_json::Value> {
        let start = Instant::now();
        let seed = panel[0].continuation + 50000;
        let g = Genome {
            copies: 2,
            ..CONTROL
        };
        let mut reference = init(g, panel, panel.len(), seed)?;
        let mut native = init(g, panel, panel.len(), seed)?;
        let ticks = 4;
        let (o, device_s, log) = self.launch(&mut native, g, ticks)?;
        ensure!(o.copies > 0, "preflight did not exercise a copy");
        let mut reference_s = 0.;
        let mut expected = Vec::new();
        for tick in 1..=ticks {
            let step = reference.step(CHUNK).map_err(anyhow::Error::msg)?;
            reference_s += f64::from(step.kernel_ms) * 0.001;
            if tick == ticks {
                let c = step.counters;
                let groups = o.group_reductions.context("missing GPU group counter")?;
                let actual = [o.flips, o.steps - o.flips - groups, o.plus, groups];
                let expected = [c.flips, c.misses, c.plus, c.groups];
                ensure!(
                    actual == expected,
                    "CUDA counters diverged: {actual:?} expected {expected:?}"
                );
                break;
            }
            let ranks = reference.best_ranks().map_err(anyhow::Error::msg)?;
            let mut pairs = Vec::new();
            for (i, chunk) in ranks.as_chunks::<8>().0.iter().enumerate() {
                let mut code = plan(g, chunk, tick);
                expected.push(code);
                while code != 0 {
                    let (src, dst) = policy::endpoints(code);
                    pairs.push(((8 * i + dst) as i32, (8 * i + src) as i32));
                    code >>= 8;
                }
            }
            reference.copy_walks(&pairs).map_err(anyhow::Error::msg)?;
        }
        ensure!(log == expected, "CUDA checkpoint plans diverged");
        for best in [true, false] {
            let got = native.all_schemes(best).map_err(anyhow::Error::msg)?;
            let want = reference.all_schemes(best).map_err(anyhow::Error::msg)?;
            ensure!(got.len() == native.walks && want.len() == got.len());
            for (a, b) in got.iter().zip(want) {
                ensure!(a.terms == b.terms, "CUDA bank mismatch, best={best}");
                a.verify().map_err(anyhow::Error::msg)?;
            }
        }
        Ok(
            json!({"seed":seed,"ticks":ticks,"copies":o.copies,"walks":native.walks,
            "counters":o,"device_s":device_s,"reference_walk_s":reference_s,"wall_s":start.elapsed().as_secs_f64(),
            "groups_per_candidate":GROUPS,"flags":FLAGS,"build_flags":GpuSearch::build_flags(),
            "kernel_info":native.kernel_info()}),
        )
    }

    pub fn evaluate(
        &mut self,
        g: Genome,
        panel: &[Group],
        ticks: u32,
        dir: &Path,
    ) -> Result<Trial> {
        let start = Instant::now();
        let mut gpu = init(g, panel, GROUPS, panel[0].continuation)?;
        let (mut o, device_s, _) = self.launch(&mut gpu, g, ticks)?;
        let best = gpu.all_schemes(true).map_err(anyhow::Error::msg)?;
        ensure!(best.len() == gpu.walks, "missing CUDA walk");
        drop(gpu);
        let check = Instant::now();
        for (i, group) in best.as_chunks::<8>().0.iter().enumerate() {
            let x = group.iter().min_by_key(|s| s.rank()).unwrap();
            let initial = panel[i % panel.len()].starts[0].rank();
            o.record(x, initial, dir, "GPU")?;
        }
        let verify = check.elapsed().as_secs_f64();
        Ok(Trial {
            o,
            wall: start.elapsed().as_secs_f64(),
            verify,
            device: Some(device_s),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn group_reductions_fill_steps_and_plus_moves_do_not() {
        let o = checked_outcome([509, 2, 7, 1], 512).unwrap();
        assert_eq!(o.steps, 512);
        assert_eq!(o.group_reductions, Some(1));
        assert_eq!(o.plus, 7);
        assert!(checked_outcome([509, 2, 7, 0], 512).is_err());
        assert!(checked_outcome([509, 2, 7, 2], 512).is_err());
        assert!(checked_outcome([u64::MAX, 0, 0, 1], 512).is_err());
        assert!(checked_outcome([512, 0, 0, 0], 512).is_ok());
    }
    #[test]
    fn image_has_both_entries_and_checkpoints_use_the_expected_abi() {
        assert!(CUBIN.0.starts_with(b"\x7fELF"));
        for name in [b"atse_plan\0", b"atse_copy\0"] {
            assert!(CUBIN.0.windows(name.len()).any(|x| x == name));
        }
        assert_eq!(std::mem::size_of::<Genome>(), 8);
        assert_eq!(std::mem::offset_of!(Genome, period_mask), 4);
        assert_eq!(std::mem::offset_of!(Genome, ceiling), 7);
        assert_eq!(std::mem::size_of::<*mut c_void>(), 8);
    }
}
