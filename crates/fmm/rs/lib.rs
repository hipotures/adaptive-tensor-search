//! Flip-graph search for matrix multiplication schemes over F2.
//!
//! * [`scheme`]: formats, F2 schemes, Brent-equation verification, text I/O
//!   (the ALENEX artifact format: `shape=MxNxP` plus `idx: hexA hexB hexC` lines).
//! * [`walk`]: reference CPU random walk (flips, reductions, plus transitions).
//! * `gpu` (feature `gpu`): CUDA warp-per-walk search (cuda/walk.cu) behind a safe wrapper.
//! * [`rng`]: small deterministic PRNG (xoshiro256**), no external crates.

pub mod f3lift;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod ss4_gpu;
pub mod lift;
pub mod rng;
pub mod scheme;
pub mod walk;
