//! CANDIDATE policy — no-pass, no-sell, resource payments, free
//! conversions first.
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
//! 5. Late-game milestones (NEW): claim milestones (8 MC → 5 VP
//!    guaranteed) as soon as affordable from generation 13 on, when the
//!    compounding value of remaining production has collapsed. Awards
//!    stay unfunded (their VP goes to the metric leader at game end).

use tfm_engine_rs::actions::{Action, PaymentMethod};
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
        "late-game milestones (gen>=13) + champion heuristics".to_string()
    }

    fn generate_action(
        &mut self,
        state: &mut GameState,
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
        // LATE-GAME VP PURCHASES: milestones (8 MC → 5 VP, 0.62 VP/MC —
        // the best guaranteed VP/MC in the game) lose to compounding
        // capital in the mid-game (measured earlier), but in the ENDGAME
        // the marginal value of remaining production collapses — claim as
        // soon as affordable from generation 13 on. (Awards are NOT
        // blindly funded: their 5 VP goes to the end-game metric leader,
        // not necessarily the funder.)
        if state.generation >= 13 {
            for action in actions {
                if matches!(action, Action::ClaimMilestone { .. }) {
                    return action.clone();
                }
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
