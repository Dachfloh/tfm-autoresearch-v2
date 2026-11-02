//! The policy schema and the bridge into the engine's agent contract.
//!
//! A **policy** is any type implementing [`Policy`]: given the current
//! game state and the engine's complete list of legal actions for the
//! acting player, return one of them. What happens inside the policy is
//! of no concern to the engine — any logic, any data structures.

pub mod policies;

use tfm_engine_rs::actions::Action;
use tfm_engine_rs::agents::SimulationAgent;
use tfm_engine_rs::state::GameState;

/// The one schema every policy follows.
pub trait Policy: Send {
    /// One-line description of this policy version (goes into the
    /// commit message and the `results.tsv` log).
    fn description(&self) -> String;

    /// Pick one of `actions` — the engine's complete legal-action list
    /// for `player_id` in `state`. The list is never empty in practice;
    /// return `Action::Pass` if it ever is.
    fn generate_action(
        &mut self,
        state: &mut GameState,
        player_id: usize,
        actions: &[Action],
    ) -> Action;
}

/// Bridges any [`Policy`] into the engine's `SimulationAgent` contract
/// (the engine's own `generate_action`-equivalent entry point).
pub struct PolicyBridge {
    policy: Box<dyn Policy + Send>,
}

impl PolicyBridge {
    /// Build the named policy for one game (see `policies::by_name`).
    pub fn by_name(name: &str, seed: u64, seat: usize) -> Self {
        Self {
            policy: policies::by_name(name, seed, seat),
        }
    }
}

impl SimulationAgent for PolicyBridge {
    fn choose_action(
        &mut self,
        state: &mut GameState,
        player_id: usize,
        actions: &[Action],
    ) -> Action {
        self.policy.generate_action(state, player_id, actions)
    }
}