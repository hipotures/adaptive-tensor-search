//! Generic search policy interface allowing tensor-specific algebraic plugins
//! without altering default ATS behavior when disabled.
#![allow(dead_code)]

use fmm::scheme::Scheme;
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamKind {
    Exploit,
    Escape,
}

/// Generic hook interface implemented by tensor-specific search plugins (e.g. SS4 escape)
/// and by `NoopSearchPolicy` when no plugin is enabled.
pub trait SearchPolicy {
    fn name(&self) -> &'static str;
    fn is_enabled(&self) -> bool;
    /// Primary exploitation score for candidate selection (higher is better).
    fn score_candidate(&self, scheme: &Scheme) -> i64;
    /// Escape/diversity score for escape-stream selection (higher is better).
    fn score_escape(&self, scheme: &Scheme) -> i64;
    /// Optional algebraic family classification for a verified witness.
    fn classify_witness(&mut self, scheme: &Scheme) -> Option<String>;
    /// Snapshot of structured diagnostics to embed into trial `result.json`.
    fn diagnostics(&self) -> Value;
    /// Optional Visualis datasets emitted alongside standard ATS datasets.
    fn telemetry_datasets(&self) -> Map<String, Value>;
}

/// Default no-op policy preserving 100% historical ATS behavior.
#[derive(Default)]
pub struct NoopSearchPolicy;

impl SearchPolicy for NoopSearchPolicy {
    fn name(&self) -> &'static str {
        "noop"
    }
    fn is_enabled(&self) -> bool {
        false
    }
    fn score_candidate(&self, _scheme: &Scheme) -> i64 {
        0
    }
    fn score_escape(&self, _scheme: &Scheme) -> i64 {
        0
    }
    fn classify_witness(&mut self, _scheme: &Scheme) -> Option<String> {
        None
    }
    fn diagnostics(&self) -> Value {
        Value::Null
    }
    fn telemetry_datasets(&self) -> Map<String, Value> {
        Map::new()
    }
}
