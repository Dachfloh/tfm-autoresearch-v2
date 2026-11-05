//! CANDIDATE policy — champion heuristics + greedy opening.
//!
//! Ideas over the random baseline:
//! 1. Never take `Pass`/`PassSecondAction` while any real action is legal.
//! 2. Sell-patent discipline: ban `SellPatents` from the preferred pool
//!    (it is once-per-hand-card filler that discards the hand for 2 MC);
//!    sell only in the desperation pool.
//! 3. Payment discipline: when a PlayCard is drawn, switch to the card's
//!    best enumerated payment variant (Steel > Titanium > MC).
//! 4. Free conversions first: `ConvertPlants` (8 plants → greenery:
//!    +1 TR + 1 own-greenery VP) and `ConvertHeat` (8 heat → temperature:
//!    +1 TR) spend resources with no other sink and no MC — take them
//!    before anything else whenever legal. (Plants before heat: the
//!    plant route also banks a greenery VP.)
//! 5. Greedy opening (NEW): pick the (corp, prelude-pair) block with the
//!    largest keep budget (budget ≈ post-prelude MC / 3, so its argmax ≈
//!    the most liquid start) and keep exactly that many cards.

use tfm_engine_rs::actions::{Action, PaymentMethod};
use tfm_engine_rs::agents::PAIRS;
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

/// The per-(corp, pair) effective budget table — the engine's helper is
/// private, so mirror it: legacy/empty lists fall back to the advertised
/// `max_keep` for every block.
fn effective_pair_budgets(max_keep: usize, pair_budgets: &[usize]) -> Vec<usize> {
    if pair_budgets.len() == 2 * PAIRS.len() {
        pair_budgets.to_vec()
    } else {
        vec![max_keep.min(10); 2 * PAIRS.len()]
    }
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "greedy opening (max-budget corp/pair, max keeps) + champion heuristics".to_string()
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
        // space — GREEDY OPENING: pick the (corp, pair) block with the
        // largest keep budget (the budget = post-prelude MC / 3, so its
        // argmax ≈ the most-liquid start) and keep exactly that many
        // cards (all-keeps → the largest legal starting hand).
        for action in actions {
            if let Action::OpeningChoice {
                max_keep,
                pair_budgets,
                ..
            } = action
            {
                let budgets = effective_pair_budgets(*max_keep, pair_budgets);
                if budgets.is_empty() {
                    return action.clone();
                }
                let (block, _) = budgets
                    .iter()
                    .enumerate()
                    .max_by_key(|&(i, b)| (*b, std::cmp::Reverse(i)))
                    .unwrap();
                let keep = budgets[block].min(10);
                let kept: Vec<usize> = (0..keep).collect();
                let (corp_index, pair) = (block / PAIRS.len(), block % PAIRS.len());
                return Action::OpeningChoice {
                    corp_index,
                    prelude_indices: PAIRS[pair],
                    kept_card_indices: kept,
                    max_keep: *max_keep,
                    pair_budgets: pair_budgets.clone(),
                };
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
        // Uniform draw over the same pool as the no-sell version...
        let picked = viable[self.rng.choose_index(viable.len())].clone();
        // ...then PAYMENT DISCIPLINE: if we drew a PlayCard, upgrade it to
        // that card's best enumerated payment variant: Steel > Titanium >
        // MC. (Each variant is a separate enumerated action; the pick
        // probability of the CARD is unchanged — only the variant chosen.)
        if let Action::PlayCard { card_id, .. } = picked {
            if let Some(best) = best_card_payment_variant(&viable, card_id) {
                return best;
            }
        }
        picked
    }
}

/// The card's best enumerated payment-variant action: Steel > Titanium >
/// MC (None if none of the three variants is in the pool).
fn best_card_payment_variant(viable: &[&Action], card_id: u32) -> Option<Action> {
    for method in [
        PaymentMethod::Steel,
        PaymentMethod::Titanium,
        PaymentMethod::Mc,
    ] {
        for a in viable {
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
