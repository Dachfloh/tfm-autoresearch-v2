//! BASELINE random policy — uniform random legal action.
//!
//! This is the frozen reference the loop starts from: run it against
//! itself (`tfm_eval --policy-a random --policy-b random`) to sanity-check
//! the setup at any time (see instruct.md → Baseline). Never edit this
//! file — copy from it instead.

use tfm_engine_rs::actions::Action;
use tfm_engine_rs::agents::opening_choices;
use tfm_engine_rs::rng::PythonRng;
use tfm_engine_rs::state::GameState;

use crate::Policy;

pub struct TfmPolicy {
    rng: PythonRng,
}

impl TfmPolicy {
    pub fn new(seed: u64, seat: usize) -> Self {
        // Distinct stream per seat, so both seats can run this policy
        // in the same game without producing identical choices.
        Self {
            rng: PythonRng::new(seed ^ (seat as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        }
    }
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "random legal action (frozen baseline)".to_string()
    }

    fn generate_action(
        &mut self,
        _state: &mut GameState,
        _player_id: usize,
        actions: &[Action],
    ) -> Action {
        if actions.is_empty() {
            return Action::Pass;
        }
        // The opening prompt carries a SINGLE OpeningChoice action that
        // describes the whole joint (corp, prelude pair, kept-cards)
        // space — expand it and sample uniformly, instead of always
        // taking the offered action as-is.
        for action in actions {
            if let Action::OpeningChoice {
                max_keep,
                pair_budgets,
                ..
            } = action
            {
                let choices = opening_choices(*max_keep, pair_budgets);
                if choices.is_empty() {
                    return action.clone();
                }
                return choices[self.rng.choose_index(choices.len())].clone();
            }
        }
        actions[self.rng.choose_index(actions.len())].clone()
    }
}