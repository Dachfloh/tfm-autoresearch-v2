//! CANDIDATE policy — greedy priority heuristic with terraform guards.
//!
//! Experiment 2: same scored argmax as experiment 1, BUT the policy no
//! longer wastes money on standard projects whose terraforming target
//! is already maxed (asteroid at max temperature and aquifer at max
//! oceans are pure 14/18 MC waste in this engine — no TR, no VP;
//! greenery at max oxygen still yields its 1 tile VP). Opening choice
//! stays uniform random.

use tfm_engine_rs::actions::{Action, SpName};
use tfm_engine_rs::agents::opening_choices;
use tfm_engine_rs::data::{card_data, jint};
use tfm_engine_rs::payment::discounted_card_cost;
use tfm_engine_rs::rng::PythonRng;
use tfm_engine_rs::state::{GameState, MAX_OCEANS, MAX_OXYGEN, MAX_TEMPERATURE};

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

/// Score one legal action (higher = take it first).
fn score(state: &GameState, player_id: usize, action: &Action) -> i64 {
    let player = state.player(player_id);
    let params = &state.global_params;
    match action {
        // The engine only enumerates milestones whose requirements are met.
        Action::ClaimMilestone { .. } => 12_000,
        Action::FundAward { .. } => 11_000,
        Action::FinalGreeneryPlacement => 10_000,
        // Free TR: conversions use resources already owned. Greenery keeps
        // full value (tile VP even at max oxygen).
        Action::ConvertPlants { .. } => 1_200,
        // Heat conversion is a real TR step only below max temperature.
        Action::ConvertHeat { .. } => {
            if params.temperature >= MAX_TEMPERATURE { 30 } else { 1_100 }
        }
        // Terraforming projects: direct TR (VP) at fixed cost — unless
        // the target parameter is already maxed (pure waste, below pass).
        Action::StandardProject { name, .. } => match name {
            SpName::Asteroid => {
                if params.temperature >= MAX_TEMPERATURE { -50 } else { 900 }
            }
            SpName::Aquifer => {
                if params.oceans >= MAX_OCEANS { -50 } else { 880 }
            }
            SpName::Greenery => {
                if params.oxygen >= MAX_OXYGEN { 400 } else { 860 }
            }
            SpName::City => 150,
            SpName::PowerPlant => 150,
        },
        // Active-card repeatable effects keep producing value.
        Action::PerformCardAction { .. } => 700,
        Action::PerformCorporationAction { .. } => 700,
        Action::PlayCard { card_id, .. } => {
            let vp = card_data(*card_id)
                .and_then(|d| jint(d, "vp"))
                .unwrap_or(0) as i64;
            let tags: Vec<String> = card_data(*card_id)
                .and_then(|d| {
                    tfm_engine_rs::data::jarray(d, "tags")
                        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                })
                .unwrap_or_default();
            let cost = discounted_card_cost(card_cost(*card_id), player, &tags) as i64;
            100 + vp * 50 - cost
        }
        // Pending-decision prompts must be resolved to keep the game moving.
        Action::CompletePlayerDecision { .. } => 600,
        Action::SelectOption { .. } | Action::MultiSelectOption { .. } => 550,
        // Dumping cards for 1 MC is worse than almost anything else.
        Action::SellPatents { .. } => -10,
        Action::Pass | Action::PassSecondAction => 0,
        _ => 50,
    }
}

fn card_cost(id: u32) -> i32 {
    card_data(id)
        .and_then(|d| jint(d, "cost"))
        .unwrap_or(0) as i32
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "greedy priority + terraform guards: never buy SPs over a maxed parameter".to_string()
    }

    fn generate_action(
        &mut self,
        state: &mut GameState,
        player_id: usize,
        actions: &[Action],
    ) -> Action {
        if actions.is_empty() {
            return Action::Pass;
        }
        // The opening prompt carries a SINGLE OpeningChoice action that
        // describes the whole joint (corp, prelude pair, kept-cards)
        // space — expand it and sample uniformly (opening logic is a
        // later experiment).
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
        // Greedy argmax with random tie-break.
        let mut best = vec![0usize];
        let mut best_score = score(state, player_id, &actions[0]);
        for (i, action) in actions.iter().enumerate().skip(1) {
            let s = score(state, player_id, action);
            if s > best_score {
                best_score = s;
                best.clear();
                best.push(i);
            } else if s == best_score {
                best.push(i);
            }
        }
        let idx = if best.len() == 1 {
            best[0]
        } else {
            best[self.rng.choose_index(best.len())]
        };
        actions[idx].clone()
    }
}