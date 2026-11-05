//! CANDIDATE policy — champion heuristics + value-scored card upgrade.
//!
//! Ideas over the random baseline:
//! 1. Never take `Pass`/`PassSecondAction` while any real action is legal.
//! 2. Sell-patent discipline: ban `SellPatents` from the preferred pool
//!    (it is once-per-hand-card filler that discards the hand for 2 MC);
//!    sell only in the desperation pool.
//! 3. Payment discipline: when a PlayCard is played, use the card's best
//!    enumerated payment variant (Steel > Titanium > MC).
//! 4. Free conversions first: `ConvertPlants` (8 plants → greenery:
//!    +1 TR + 1 own-greenery VP) and `ConvertHeat` (8 heat → temperature:
//!    +1 TR) spend resources with no other sink and no MC — take them
//!    before anything else whenever legal.
//! 5. Late-game milestones: claim milestones (8 MC → 5 VP guaranteed) as
//!    soon as affordable from generation 13 on. Awards stay unfunded
//!    (their VP goes to the metric leader at game end).
//! 6. Value-scored card upgrade (NEW): when the uniform draw lands on a
//!    PlayCard, play the highest-estimated-value affordable card instead
//!    (estimate = direct VP + crude immediate-effect values − effective
//!    cost). Draw probabilities unchanged; only the card played changes.

use tfm_engine_rs::actions::{Action, PaymentMethod};
use tfm_engine_rs::agents::opening_choices;
use tfm_engine_rs::data::{card_data, jarray, jint, jstr};
use tfm_engine_rs::payment::discounted_card_cost;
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
        "value-scored card upgrade + champion heuristics".to_string()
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
        // space — expand it and sample uniformly (baseline behavior,
        // untouched by this experiment).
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
        // NEVER PASS and NEVER WASTE HAND: ignore Pass/PassSecondAction and
        // SellPatents (one enumerated action per hand card, discarding a
        // card for 2 MC — a hand-eating filler action) while anything real
        // is legal.
        let viable: Vec<&Action> = actions
            .iter()
            .filter(|a| {
                !matches!(
                    a,
                    Action::Pass | Action::PassSecondAction | Action::SellPatents { .. }
                )
            })
            .collect();
        if viable.is_empty() {
            // Desperation pool: sells and/or pass-likes only (or literally
            // nothing but pass-likes). Uniform like the baseline.
            let viable: Vec<&Action> = actions
                .iter()
                .filter(|a| !matches!(a, Action::Pass | Action::PassSecondAction))
                .collect();
            if viable.is_empty() {
                // Forced pass: only pass-like actions are offered. actions[0]
                // is the slot-correct one (Pass at slot 0, PassSecondAction
                // at slot 1).
                return actions[0].clone();
            }
            return viable[self.rng.choose_index(viable.len())].clone();
        }
        // FREE CONVERSIONS FIRST: ConvertPlants (8 plants → greenery) and
        // ConvertHeat (8 heat → temperature) both bank TR for resources
        // with no other sink. Plants first (extra greenery VP).
        for action in actions {
            if matches!(action, Action::ConvertPlants { .. } | Action::ConvertHeat { .. }) {
                return action.clone();
            }
        }
        // LATE-GAME VP PURCHASES: milestones (8 MC → 5 VP) in the endgame
        // when the marginal value of production has collapsed.
        if _state.generation >= 13 {
            for action in actions {
                if matches!(action, Action::ClaimMilestone { .. }) {
                    return action.clone();
                }
            }
        }
        // Uniform draw over the same pool as before...
        let picked = viable[self.rng.choose_index(viable.len())].clone();
        // ...then CARD VALUE UPGRADE: if we drew a PlayCard, play the
        // highest-estimated-value affordable card instead (its best
        // payment variant). Draw probabilities of non-card actions
        // unchanged.
        if let Action::PlayCard { .. } = picked {
            let card_actions: Vec<&Action> = viable
                .iter()
                .filter(|a| matches!(***a, Action::PlayCard { .. }))
                .map(|a| *a)
                .collect();
            if let Some(best) = best_value_card(_state, _player_id, &card_actions) {
                return best;
            }
        }
        picked
    }
}

/// Among the PlayCard actions in `card_actions`, return the action for the
/// card with the highest estimated value (ties: lowest card id), using the
/// card's best enumerated payment variant.
fn best_value_card(state: &GameState, player_id: usize, card_actions: &[&Action]) -> Option<Action> {
    let player = &state.players[player_id];
    let mut best: Option<(i64, u32, Action)> = None;
    for action in card_actions {
        let Action::PlayCard { card_id, .. } = **action else {
            continue;
        };
        let Some(data) = card_data(card_id) else { continue };
        let tags: Vec<String> = jarray(data, "tags")
            .map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let cost = discounted_card_cost(jint(data, "cost").unwrap_or(0) as i32, player, &tags);

        // Crude card value estimate in MC-equivalents: direct VP plus
        // immediate effects (production at ~7 remaining generations;
        // resources at their rough sinks), NOT counting the cost.
        let mut value: i64 = jint(data, "vp").unwrap_or(0);
        if let Some(effects) = jarray(data, "immediate_effects") {
            for effect in effects {
                let amount = jint(effect, "amount").unwrap_or(0);
                let et = jstr(effect, "type").unwrap_or_default();
                value += match et {
                    "prod" | "any_prod" => match jstr(effect, "resource").unwrap_or_default() {
                        "mc" => 7 * amount,
                        "steel" => 11 * amount,
                        "titanium" => 15 * amount,
                        "plants" => 2 * amount,
                        "energy" => 3 * amount,
                        "heat" => 3 * amount,
                        _ => 2 * amount,
                    },
                    "gain_resource" => match jstr(effect, "resource").unwrap_or_default() {
                        "steel" => 2 * amount,
                        "titanium" => 3 * amount,
                        _ => amount,
                    },
                    "raise_temperature" | "gain_tr" | "raise_oxygen" => 3,
                    "place_ocean" | "place_tile" => 3,
                    "place_city" | "place_greenery" | "place_capital" => 2,
                    "draw_cards" => amount,
                    _ => 0,
                };
            }
        }
        value -= cost as i64;
        if best
            .as_ref()
            .map_or(true, |(v, id, _)| value > *v || (value == *v && card_id < *id))
        {
            if let Some(variant) = best_card_payment_variant_of(card_actions, card_id) {
                best = Some((value, card_id, variant));
            }
        }
    }
    best.map(|(_, _, action)| action)
}

/// The card's best enumerated payment-variant action among `card_actions`:
/// Steel > Titanium > MC (None if absent).
fn best_card_payment_variant_of(card_actions: &[&Action], card_id: u32) -> Option<Action> {
    for method in [
        PaymentMethod::Steel,
        PaymentMethod::Titanium,
        PaymentMethod::Mc,
    ] {
        for a in card_actions {
            if let Action::PlayCard {
                card_id: id,
                payment_method: Some(m),
                ..
            } = **a
            {
                if id == card_id && m == method {
                    return Some((*a).clone());
                }
            }
        }
    }
    None
}
