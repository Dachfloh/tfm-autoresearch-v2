//! CANDIDATE policy — champion heuristics + placement quality.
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
//! 5. Late-game milestones: claim milestones (8 MC → 5 VP
//!    guaranteed) as soon as affordable from generation 13 on, when the
//!    compounding value of remaining production has collapsed. Awards
//!    stay unfunded (their VP goes to the metric leader at game end).
//! 6. Placement quality (NEW): when the prompt is a tile-placement
//!    pending decision, score the candidate hexes — greenery: most
//!    adjacent own city-like tiles; city-like: most adjacent greenery +
//!    future empty spots; ocean: best placement bonus — and take the
//!    best. The uniform draw is replaced only for placement prompts.
//! 7. Value-ranked research picks (NEW): in draft rounds, claim the
//!    highest-estimated-value offered card (crude VP/production estimate,
//!    requirement-locked cards penalized) instead of a uniform pick.
//! 8. No self-harm (NEW): for a `player_target` pending decision with a
//!    NEGATIVE effect amount, always target the other player — the
//!    engine legally lists self as a target and the uniform draw
//!    sometimes self-sabotages.
//! 9. Don't ConvertHeat at max temperature: raise_temperature() no-ops
//!    at 8°C while ConvertHeat still consumes the 8 heat — skip the
//!    conversion then.
//! 10. Value-ranked opening (NEW): score the 12 (corp, prelude-pair)
//!     blocks by estimated value (start_mc + corporate start productions
//!     + effects + both preludes' immediate effects) and take the argmax
//!     block; the kept subset stays uniform within that block.

use tfm_engine_rs::actions::{Action, PaymentMethod};
use tfm_engine_rs::agents::{opening_choices, PAIRS};
use tfm_engine_rs::data::{card_data, corporation_data, jarray, jint, jobj, jstr, prelude_data};
use tfm_engine_rs::rng::PythonRng;
use tfm_engine_rs::rules::card_requirement_failure_reason;
use tfm_engine_rs::state::{Bonus, DecisionValue, GameState, HexKind};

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
        "value-ranked opening (corp/prelude block) + champion heuristics".to_string()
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
        // space — VALUE-RANKED (corp, prelude-pair) selection: score each
        // of the 12 (corp, pair) blocks by estimated value (start_mc +
        // corporate production / effects + both preludes' immediate
        // effects); take the argmax block; sample the kept subset
        // uniformly WITHIN that block (keeps stay uniform as before).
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
                let Some(offer) = state.current_offer.as_ref() else {
                    return choices[self.rng.choose_index(choices.len())].clone();
                };
                let mut scores = vec![i64::MIN / 4; 2 * PAIRS.len()];
                for (block, (pair_a, pair_b)) in PAIRS.iter().enumerate() {
                    let corp_index = block / PAIRS.len();
                    let Some(&corp_id) = offer.corp_ids.get(corp_index) else { continue };
                    let (Some(&pid_a), Some(&pid_b)) = (
                        offer.prelude_ids.get(*pair_a),
                        offer.prelude_ids.get(*pair_b),
                    ) else {
                        continue;
                    };
                    scores[block] = offer_value(corp_id, pid_a, pid_b);
                }
                let block = (0..scores.len())
                    .max_by(|&i, &j| scores[i].cmp(&scores[j]))
                    .unwrap_or(0);
                let in_block: Vec<&Action> = choices
                    .iter()
                    .filter(|c| match c {
                        Action::OpeningChoice {
                            corp_index,
                            prelude_indices,
                            ..
                        } => {
                            *corp_index == block / PAIRS.len()
                                && *prelude_indices == PAIRS[block % PAIRS.len()]
                        }
                        _ => false,
                    })
                    .collect();
                if in_block.is_empty() {
                    return choices[self.rng.choose_index(choices.len())].clone();
                }
                return in_block[self.rng.choose_index(in_block.len())].clone();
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
        // with no other sink. Plants first (extra greenery VP). ConvertHeat
        // is SKIPPED at max temperature: raise_temperature() no-ops there,
        // so the engine would still consume the 8 heat for ZERO return.
        for action in actions {
            if matches!(action, Action::ConvertPlants { .. }
                | Action::ConvertHeat { .. }
                    if !(matches!(action, Action::ConvertHeat { .. }) && state.global_params.temperature >= tfm_engine_rs::state::MAX_TEMPERATURE))
            {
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
        // ...then PLACEMENT QUALITY: if the picked action resolves a
        // tile-placement decision, upgrade it to the best-scored hex (see
        // the helper below) instead of the uniform draw's hex. Draw
        // probabilities unchanged; only the hex chosen.
        if matches!(picked, Action::CompletePlayerDecision { .. }) {
            if let Some(best) = best_placement(state, player_id, &viable) {
                return best;
            }
        }
        // ...then RESEARCH-PICK QUALITY: if we drew a draft pick, claim
        // the highest-value offered card instead.
        if matches!(picked, Action::SelectOption { .. }) {
            if let Some(best) = best_research_pick(state, player_id, &viable) {
                return best;
            }
        }
        // ...then NO SELF-HARM: if we drew a player-target decision for a
        // NEGATIVE effect, always take the other player instead (uniform
        // sometimes self-targets: the engine lists self as legal).
        if let Action::CompletePlayerDecision { .. } = &picked {
            if let Some(harmless) = best_harmless_target(state, player_id, &viable) {
                return harmless;
            }
        }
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

/// best_research_pick's estimator lives above; this helper implements the
/// NO SELF-HARM rule: for a `player_target` pending decision with a
/// NEGATIVE effect amount, always target the other player (the engine
/// legally lists self too, and the uniform draw sometimes self-sabotages).
fn best_harmless_target(
    state: &GameState,
    player_id: usize,
    viable: &[&Action],
) -> Option<Action> {
    let pending = state.players[player_id].pending_player_decision.as_ref()?;
    if pending.kind != "player_target" {
        return None;
    }
    // Negative-amount prompts only (`gain_resource` plants / `any_prod`).
    let amount = pending.effect.as_ref().and_then(|e| jint(e, "amount"));
    if amount.map_or(true, |a| a >= 0) {
        return None; // positive or unknown effect: keep the draw
    }
    let other = 1 - player_id;
    viable.iter().find_map(|a| match a {
        Action::CompletePlayerDecision { decision, value } if decision == "player_target" => {
            if let DecisionValue::Int(v) = value {
                if *v == other as i64 {
                    return Some((*a).clone());
                }
            }
            None
        }
        _ => None,
    })
}
/// Among `SelectOption { kind: "research_pick", index }` actions, pick the
/// option whose offered card has the highest estimated value. The offer
/// rides on `state.current_offer` (kind "research_pick").
fn best_research_pick(state: &GameState, player_id: usize, viable: &[&Action]) -> Option<Action> {
    let offer = state.current_offer.as_ref()?;
    if offer.kind != "research_pick" {
        return None;
    }
    let mut best: Option<(i64, usize, &Action)> = None;
    for a in viable {
        let Action::SelectOption { kind, index } = a else {
            continue;
        };
        if kind != "research_pick" {
            continue;
        }
        let Some(card_id) = offer.card_ids.get(*index).copied() else {
            continue;
        };
        let Some(data) = card_data(card_id) else { continue };
        // Value estimate (no cost deduction — the buy decision comes
        // later and is uniform for now); requirement-locked cards are
        // dead weight for now: subtract.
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
        if card_requirement_failure_reason(state, player_id, data).is_some() {
            value -= 4; // locked now; may unlock later
        }
        if best
            .map_or(true, |(v, bi, _)| value > v || (value == v && *index < bi))
        {
            best = Some((value, *index, a));
        }
    }
    best.map(|(_, _, a)| (*a).clone())
}

/// PLACEMENT QUALITY: among tile-placement decision actions (kind
/// "tile_placement" via `CompletePlayerDecision`), return the
/// highest-scored candidate:
/// * greenery: most adjacent OWN city-like tiles (each banks +1 city VP);
/// * city-like: most adjacent greenery now, tie-break by adjacent empties
///   (future greenery spots);
/// * ocean: highest placement-bonus value (titanium 3, steel/plant 2,
///   card 1);
/// * anything else: None (caller keeps the uniform draw).
fn best_placement(state: &GameState, player_id: usize, viable: &[&Action]) -> Option<Action> {
    let pending = state.players[player_id].pending_player_decision.as_ref()?;
    if pending.kind != "tile_placement" {
        return None;
    }
    let effect = pending.effect.as_ref();
    let effect_type = effect
        .and_then(|e| jstr(e, "type"))
        .unwrap_or_default()
        .to_string();
    let tile_type = effect
        .and_then(|e| jstr(e, "tile_type"))
        .unwrap_or_default()
        .to_string();
    let placement = match (effect_type.as_str(), tile_type.as_str()) {
        ("place_city", _) | ("place_capital", _) => PlacementKind::City,
        ("place_greenery", _) => PlacementKind::Greenery,
        ("place_ocean", _) => PlacementKind::Ocean,
        ("place_tile", "commercial_district") | ("place_tile", "industrial_center")
        | ("place_tile", "capital") => PlacementKind::City,
        _ => return None,
    };
    let board = &state.board;
    let mut best: Option<(i64, usize, &Action)> = None;
    for a in viable {
        let Action::CompletePlayerDecision { decision, value } = a else {
            continue;
        };
        if decision != "tile_placement" {
            continue;
        }
        let Some((col, row)) = value.pair_key() else { continue };
        let score: i64 = match placement {
            PlacementKind::Ocean => board
                .hexes
                .iter()
                .find(|h| h.col == col as i32 && h.row == row as i32)
                .map(|h| {
                    h.placement_bonus
                        .iter()
                        .map(|b| match b {
                            Bonus::Titanium => 3,
                            Bonus::Steel | Bonus::Plant => 2,
                            Bonus::Card => 1,
                        })
                        .sum::<i64>()
                })
                .unwrap_or(0),
            PlacementKind::Greenery => board
                .neighbors(col as i32, row as i32)
                .filter(|n| n.kind.counts_as_city() && n.owner == Some(player_id))
                .count() as i64
                * 2,
            PlacementKind::City => {
                let greens = board
                    .neighbors(col as i32, row as i32)
                    .filter(|n| n.kind == HexKind::Greenery)
                    .count() as i64;
                let empties = board
                    .neighbors(col as i32, row as i32)
                    .filter(|n| n.kind.is_empty())
                    .count() as i64;
                greens * 2 + empties
            }
        };
        if best.map_or(true, |(bs, _, _)| score > bs) {
            best = Some((score, 0, a));
        }
    }
    best.map(|(_, _, a)| (*a).clone())
}

enum PlacementKind {
    City,
    Greenery,
    Ocean,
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

/// Estimated MC-equivalent value of one (corp, prelude pair) opening
/// block: start_mc + corporate start productions / effects + both
/// preludes' immediate effects. Same crude weight table as the card
/// estimator.
fn offer_value(corp_id: u32, pid_a: u32, pid_b: u32) -> i64 {
    let mut value: i64 = 0;
    if let Some(corp) = corporation_data(corp_id) {
        value += jint(corp, "start_mc").unwrap_or(0);
        if let Some(prod) = jobj(corp, "start_production") {
            for (resource, amount) in prod {
                let amount = amount.as_i64().unwrap_or(0);
                let w = match resource.as_str() {
                    "mc_prod" => 7,
                    "steel_prod" => 11,
                    "titanium_prod" => 15,
                    "plant_prod" => 2,
                    "energy_prod" => 3,
                    "heat_prod" => 3,
                    _ => 2,
                };
                value += amount * w;
            }
        }
        if let Some(effects) = jarray(corp, "effects") {
            for effect in effects {
                let et = jstr(effect, "type").unwrap_or_default();
                if et == "rebate_on_cost_threshold" {
                    // E.g. Credicor: +4 MC on every project ≥ 20.
                    value += jint(effect, "amount").unwrap_or(0) * 2;
                }
            }
        }
    }
    for pid in [pid_a, pid_b] {
        if let Some(prelude) = prelude_data(pid) {
            if let Some(effects) = jarray(prelude, "immediate_effects") {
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
        }
    }
    value
}
