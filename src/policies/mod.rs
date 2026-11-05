//! The policy registry: name → fresh instance per game.
//!
//! CONVENTION (frozen): every policy module `foo.rs` here defines
//! `pub struct TfmPolicy` with `pub fn new(seed: u64, seat: usize) -> Self`.
//! That shared shape is what lets a KEEP promote the candidate with
//! `cp src/policies/candidate.rs src/policies/incumbent.rs`.
//!
//! `seed` is the game seed (determinism: same seeds → same games) and
//! `seat` is the player id (0/1) the policy will act for. Policies may
//! ignore either.

pub mod candidate;
pub mod incumbent;
pub mod probe;
pub mod random;

use crate::Policy;

/// Build a fresh instance of a named policy for a single game.
pub fn by_name(name: &str, seed: u64, seat: usize) -> Box<dyn Policy + Send> {
    match name {
        "incumbent" => Box::new(incumbent::TfmPolicy::new(seed, seat)),
        "candidate" => Box::new(candidate::TfmPolicy::new(seed, seat)),
        "random" => Box::new(random::TfmPolicy::new(seed, seat)),
        "probe" => Box::new(probe::TfmPolicy::new(seed, seat)),
        other => panic!("unknown policy {other:?} — register it in src/policies/mod.rs"),
    }
}

/// The one-line description the harness prints for a named policy.
pub fn describe(name: &str) -> String {
    by_name(name, 0, 0).description()
}