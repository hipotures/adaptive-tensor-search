//! Shared, allocation-free decision logic. A group has two walks per start.
//! The first four walks are protected, so all four starts can keep exploring.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(
    not(target_arch = "nvptx64"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct Genome {
    pub plateau: u16,
    pub slack: u8,
    pub probes: u8,
    pub period_mask: u8, // 0, 1 or 3 for every 1, 2 or 4 checkpoints
    pub copies: u8,      // zero to two
    pub min_gain: u8,    // minimum strict improvement for the receiver
    pub ceiling: u8,     // largest donor length
}
const _: () = assert!(core::mem::size_of::<Genome>() == 8);

/// Each nonzero byte encodes (destination << 4) | source. Endpoints are disjoint.
/// A one-based checkpoint is eligible when the masked low bits are zero.
#[inline(always)]
pub fn plan(g: Genome, lengths: &[i32; 8], tick: u32) -> u32 {
    if tick & u32::from(g.period_mask) != 0 || g.copies == 0 {
        return 0;
    }
    let mut used = 0u32;
    let mut output = 0;
    for slot in 0..2 {
        if slot >= g.copies {
            break;
        }
        let mut lo = 256;
        let mut hi = 0;
        let mut src = 0;
        let mut dst = 0;
        for (i, &length) in lengths.iter().enumerate() {
            if used & (1 << i) != 0 {
                continue;
            }
            if length < lo {
                lo = length;
                src = i;
            }
            if i >= 4 && length > hi {
                hi = length;
                dst = i;
            }
        }
        if lo > i32::from(g.ceiling) || hi - lo < i32::from(g.min_gain).max(1) {
            break;
        }
        used |= (1 << src) | (1 << dst);
        output |= ((dst << 4 | src) as u32) << (slot * 8);
    }
    output
}

#[inline(always)]
pub fn endpoints(moves: u32) -> (usize, usize) {
    ((moves & 15) as usize, ((moves >> 4) & 15) as usize)
}
