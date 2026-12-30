//! Standalone PTX entry point. This file is compiled separately from Cargo.
//! One thread decides where to copy within one group of eight walks.
#![no_std]
#![feature(abi_ptx, stdarch_nvptx)]

mod policy;
mod transfer;
use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};
use policy::{plan, Genome};

/// # Safety
/// Launch a 1D grid with at most u32::MAX threads. Pass valid aligned, disjoint
/// arrays with groups genomes, 8 * groups best lengths in 1..=40 and groups
/// writable u32 results. All arrays must outlive the launch.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn atse_plan(
    genomes: *const Genome,
    best: *const i32,
    output: *mut u32,
    groups: u32,
    tick: u32,
) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    if i < groups {
        let j = i as usize;
        unsafe {
            let lengths = &*best.cast::<[i32; 8]>().add(j);
            output
                .add(j)
                .write(plan(genomes.add(j).read(), lengths, tick));
        }
    }
}

/// Apply a completed plan in place to the FMM binary32 layout. One block per
/// possible copy. Counters and random streams belong to their original walks.
///
/// # Safety
/// Launch after atse_plan on the same stream, with a 1D grid of 2*groups
/// blocks and a 1D block. The plan must be intact and match these groups.
/// Each of the six writable arrays must be independent, initialized and aligned.
/// Terms and best_terms each hold 8*groups*words u32 values (words = S*3*32).
/// The other four arrays each hold 8*groups elements. Nothing else accesses
/// them until completion. Plan endpoints are disjoint, including across blocks.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn atse_copy(
    plans: *const u32,
    terms: *mut u32,
    best_terms: *mut u32,
    rank: *mut i32,
    best_rank: *mut i32,
    best_nnz: *mut i32,
    since: *mut u64,
    words: u32,
) {
    let banks = transfer::Banks {
        terms,
        best_terms,
        rank,
        best_rank,
        best_nnz,
        since,
        words,
    };
    unsafe {
        banks.copy_lane(
            plans,
            _block_idx_x() as usize,
            _thread_idx_x() as usize,
            _block_dim_x() as usize,
        );
    }
}
