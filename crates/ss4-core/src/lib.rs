//! Shared SS4 reference, substitution screens and exact SAT partitions.
pub mod prior;
pub mod reduction;
pub mod tree;

pub fn indices(code: &str) -> Vec<usize> {
    code.chars()
        .map(|z| z.to_digit(16).unwrap() as usize)
        .collect()
}
