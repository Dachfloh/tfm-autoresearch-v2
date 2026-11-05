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
//! 9. Don't ConvertHeat at max temperature (NEW): raise_temperature()
//!    no-ops at 8°C while ConvertHeat still consumes the 8 heat —
//!    skip the conversion then (heat is worth more as cash/fuel than
//!    8-for-nothing).
//! 10. Always buy all drafted cards (NEW): in the research-purchase loop,
//!    when the uniform draw lands on the STOP action, buy one of the
//!     remaining drafted cards instead, so the full 4 cards/draft are
//!     bought every generation.
//! 11. Desperation pass-only (NEW): when nothing real is affordable and
//!     only sells + passes remain, pass instead of selling — keep the
//!     hand intact and refill via the production phase instead of
//!     discarding cards at 2 MC each.
//! 12. Full SP ban (NEW): all standard projects are redirected out of
//!     the draw (11-25 MC for ~1 VP-equivalent; last-resort fallback).
//! 13. Milestone-ready mc reserve (NEW): from gen 9, with a claimable
//!     milestone and mc < 8, drop MC-costing plays (MC-paid cards, SPs,
//!     research buys, award funds) so the claim lands sooner; free
//!     actions stay.
//! 14. Claims before free converts (NEW): milestone claims (MC-gated,
//!     raceable — the opponent acts in between our turns) jump ahead of
//!     the free conversions from gen 9 on.
//! 15. Playcard 1-ply lookahead (NEW): when a PlayCard is drawn, apply
//!     each affordable play to a cloned state (real engine effects) and
//!     take the argmax of zero-sum VP + economy.
//! 16. Card-action lookahead (NEW): same real-effect lookahead for
//!     PerformCardAction draws; the once-per-gen budget is spent on the
//!     best action first.
//! 17. Special-tile placement bonus-max (NEW): place_tile pendings for
//!     special tiles (mining areas, preserves, ...) score candidate hexes
//!     by placement bonus instead of a uniform draw.
//! 18. Generic decision lookahead (NEW): pending prompts not covered by
//!     the specific rules (resource choices, steals, buy-or-discard
//!     prompts...) resolve by the same real-effect lookahead.

use tfm_engine_rs::actions::{Action, PaymentMethod};
use tfm_engine_rs::agents::opening_choices;
use tfm_engine_rs::data::{card_data, jarray, jint, jstr};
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
        "econ weight 150 lookahead + special-tile bonus placement".to_string()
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
            // Desperation pool: only sells and/or pass-likes are left.
            // NEVER SELL: sell-actions burn hand cards for 2 MC while
            // locking the player out of everything — just pass; the
            // production phase refills MC instead.
            let passes: Vec<&Action> = actions
                .iter()
                .filter(|a| matches!(a, Action::Pass | Action::PassSecondAction))
                .collect();
            if passes.is_empty() {
                return actions[0].clone();
            }
            return passes[0].clone();
        }
        // LATE-GAME VP PURCHASES (knob retune: gate at gen 11 — without
        // SP purchases MC accumulates faster; claims start earlier).
        if state.generation >= 9 {
            for action in actions {
                if matches!(action, Action::ClaimMilestone { .. }) {
                    return action.clone();
                }
            }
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
        // CORPORATION ACTIONS FIRST (NEW): UNMI (+1 TR for 3 MC — the
        // best value in the game, usable after any TR raise this gen) and
        // Robinson (+1 lowest production for 4 MC) fire as top priority,
        // every generation they are legal.
        for action in actions {
            if matches!(action, Action::PerformCorporationAction { .. }) {
                return action.clone();
            }
        }
        // MILESTONE-READY MC RESERVE (NEW): from gen 9, when some
        // unclaimed milestone's requirement is already met but MC is
        // short (< 8), stop spending MC: drop MC-costing plays (MC-paid
        // cards, standard projects, award funds) from the pool so the
        // claim lands sooner. Free actions (converts, resource-paid
        // plays, card/corp actions, pending resolutions) stay.
        let reserve = state.generation >= 9
            && state.players[player_id].mc < 8
            && state
                .milestones
                .iter()
                .any(|m| m.claimed_by.is_none() && m.requirements_met(state, player_id));
        let pool: Vec<&Action> = if reserve {
            let reserved: Vec<&Action> = viable
                .iter()
                .filter(|a| match a {
                    Action::StandardProject { .. } | Action::FundAward { .. } => false,
                    Action::PlayCard { payment_method, .. } => {
                        !matches!(payment_method, Some(PaymentMethod::Mc))
                    }
                    _ => true,
                })
                .map(|a| *a)
                .collect();
            if reserved.is_empty() {
                viable.clone()
            } else {
                reserved
            }
        } else {
            viable.clone()
        };
        // Uniform draw over the same pool as the no-sell version...
        let picked = pool[self.rng.choose_index(pool.len())].clone();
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
        // ...then BUY-ALL DRAFTED: if we drew the research-purchase STOP
        // action, buy one of the remaining drafted cards instead — never
        // stop buying early (drafted cards are the value-ranked picks; at
        // 3 MC each they more than pay for themselves in play volume).
        if let Action::MultiSelectOption { kind, indices } = &picked {
            if kind == "research_purchase" && indices.is_empty() && !reserve {
                let buys: Vec<&Action> = pool
                    .iter()
                    .filter(|a| matches!(**a, Action::SelectOption { kind: k, .. } if k == "research_purchase"))
                    .map(|a| *a)
                    .collect();
                if let Some(buy) = buys.get(self.rng.choose_index(buys.len())) {
                    return (*buy).clone();
                }
            }
        }
        // ...then PLAYCARD 1-PLY LOOKAHEAD (NEW): when a PlayCard is
        // drawn, apply each affordable play to a cloned state (real
        // engine effects) and take the argmax value. Returns directly —
        // no further cascades needed (payment variants are separate
        // candidates the lookahead weighs for real).
        if let Action::PlayCard { .. } = &picked {
            if let Some(best) = best_playcard_by_lookahead(state, player_id, &viable) {
                return best;
            }
        }
        // ...then CARD-ACTION LOOKAHEAD (NEW): when a PerformCardAction
        // is drawn, apply each available card action to a cloned state
        // and take the argmax (real effects; the once-per-gen budget is
        // spent on the best action first).
        if let Action::PerformCardAction { .. } = &picked {
            if let Some(best) = best_card_action_by_lookahead(state, player_id, &viable) {
                return best;
            }
        }
        // ...then GENERIC DECISION LOOKAHEAD (NEW): for pending-decision
        // prompts not covered above (resource choices, steals, ...),
        // resolve by the real-effect lookahead as the last fallback.
        if let Action::CompletePlayerDecision { .. } = &picked {
            if let Some(best) = best_decision_by_lookahead(state, player_id, &viable) {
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
        // ...then AWARD FUNDING DISCIPLINE (retest): a drawn award funding
        // in the endgame is redirected to an award whose metric we
        // currently LEAD; with no led metric, skip funding this prompt (a
        // blind fund gifts the opponent the end-game metric).
        if let Action::FundAward { .. } = &picked {
            if state.generation >= 12 {
                if let Some(better) = best_leading_award(state, player_id, &viable) {
                    return better;
                }
                let non_fund: Vec<&Action> = viable
                    .iter()
                    .filter(|a| !matches!(**a, Action::FundAward { .. }))
                    .map(|a| *a)
                    .collect();
                if !non_fund.is_empty() {
                    return non_fund[self.rng.choose_index(non_fund.len())].clone();
                }
            }
        }
        // ...then SP BAN (full): standard projects (11-25 MC for ~1
        // VP-equivalent) are simply not worth buying in this play profile;
        // redirect a drawn SP into the non-SP pool (SP only if it is all
        // that is left).
        if let Action::StandardProject { .. } = &picked {
            let non_sp: Vec<&Action> = viable
                .iter()
                .filter(|a| !matches!(**a, Action::StandardProject { .. }))
                .map(|a| *a)
                .collect();
            if !non_sp.is_empty() {
                return non_sp[self.rng.choose_index(non_sp.len())].clone();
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
        ("place_tile", _) => PlacementKind::Bonus, // special tiles: best hex bonus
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
            PlacementKind::Bonus => board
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
    /// Special tiles scored purely by hex placement bonus.
    Bonus,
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

/// AWARD FUNDING: among FundAward actions, the first award whose metric
/// the player currently leads (strictly > opponent); None when nothing
/// is led.
fn best_leading_award(
    state: &GameState,
    player_id: usize,
    viable: &[&Action],
) -> Option<Action> {
    let other = 1 - player_id;
    for a in viable {
        let Action::FundAward { award_id } = a else {
            continue;
        };
        let Some(award) = state.awards.iter().find(|m| m.id == *award_id) else {
            continue;
        };
        if award.metric(state, player_id) > award.metric(state, other) {
            return Some((*a).clone());
        }
    }
    None
}

/// PLAYCARD LOOKAHEAD: score each affordable PlayCard variant by applying
/// it to a clone and valuing the post-state; return the argmax.
fn best_playcard_by_lookahead(
    state: &GameState,
    player_id: usize,
    viable: &[&Action],
) -> Option<Action> {
    let card_actions: Vec<&Action> = viable
        .iter()
        .filter(|a| matches!(**a, Action::PlayCard { .. }))
        .map(|a| *a)
        .collect();
    if card_actions.is_empty() {
        return None;
    }
    let baseline = play_value(state, player_id);
    let mut best: Option<(i64, &Action)> = None;
    for a in &card_actions {
        let mut s = state.clone();
        let v = match tfm_engine_rs::transition::apply_action_mut(&mut s, player_id, a) {
            Ok(()) => play_value(&s, player_id) - baseline,
            Err(_) => i64::MIN / 4,
        };
        if best.map_or(true, |(bv, _)| v > bv) {
            best = Some((v, a));
        }
    }
    best.map(|(_, a)| (*a).clone())
}

/// The playcard-lookahead valuation: zero-sum VP (×1000) plus an economy
/// term (×100): resources + production flows × remaining generations.
fn play_value(state: &GameState, me: usize) -> i64 {
    let gens_left = (15.2 - state.generation as f64).max(2.0);
    let other = 1 - me;
    let econ = |p: &tfm_engine_rs::state::PlayerState| -> f64 {
        let r = gens_left;
        (p.mc as f64)
            + (p.steel as f64) * 1.5
            + (p.titanium as f64) * 2.0
            + (p.plants as f64) * 0.7
            + (p.heat as f64) * 0.3
            + (p.energy as f64) * 0.3
            + (p.mc_prod as f64) * 0.9 * r
            + (p.steel_prod as f64) * 1.4 * r
            + (p.titanium_prod as f64) * 2.0 * r
            + (p.plant_prod as f64) * 0.7 * r
            + (p.energy_prod as f64) * 0.7 * r
            + (p.heat_prod as f64) * 0.7 * r
    };
    let me_vp = tfm_engine_rs::outcome::player_total_vp(state, me);
    let other_vp = tfm_engine_rs::outcome::player_total_vp(state, other);
    (1000.0 * (me_vp - other_vp) as f64 + 150.0 * (econ(&state.players[me]) - econ(&state.players[other]))) as i64
}

/// CARD-ACTION LOOKAHEAD: score each available PerformCardAction by
/// applying it to a clone; return the argmax.
fn best_card_action_by_lookahead(
    state: &GameState,
    player_id: usize,
    viable: &[&Action],
) -> Option<Action> {
    let ca: Vec<&Action> = viable
        .iter()
        .filter(|a| matches!(**a, Action::PerformCardAction { .. }))
        .map(|a| *a)
        .collect();
    if ca.is_empty() {
        return None;
    }
    let baseline = play_value(state, player_id);
    let mut best: Option<(i64, &Action)> = None;
    for a in &ca {
        let mut s = state.clone();
        let v = match tfm_engine_rs::transition::apply_action_mut(&mut s, player_id, a) {
            Ok(()) => play_value(&s, player_id) - baseline,
            Err(_) => i64::MIN / 4,
        };
        if best.map_or(true, |(bv, _)| v > bv) {
            best = Some((v, a));
        }
    }
    best.map(|(_, a)| (*a).clone())
}

/// GENERIC DECISION LOOKAHEAD: score each CompletePlayerDecision option
/// for the CURRENT pending by applying it to a clone; the caller keeps the
/// draw when the prompt is one of the explicitly-handled kinds.
fn best_decision_by_lookahead(
    state: &GameState,
    player_id: usize,
    viable: &[&Action],
) -> Option<Action> {
    let handled_kinds = ["tile_placement", "player_target", "robinson_lowest_production"];
    let pending = state.players[player_id].pending_player_decision.as_ref()?;
    if handled_kinds.contains(&pending.kind.as_str()) {
        return None;
    }
    let opts: Vec<&Action> = viable
        .iter()
        .filter(|a| matches!(**a, Action::CompletePlayerDecision { .. }))
        .map(|a| *a)
        .collect();
    if opts.is_empty() {
        return None;
    }
    let baseline = play_value(state, player_id);
    let mut best: Option<(i64, &Action)> = None;
    for a in &opts {
        let mut s = state.clone();
        let v = match tfm_engine_rs::transition::apply_action_mut(&mut s, player_id, a) {
            Ok(()) => play_value(&s, player_id) - baseline,
            Err(_) => i64::MIN / 4,
        };
        if best.map_or(true, |(bv, _)| v > bv) {
            best = Some((v, a));
        }
    }
    best.map(|(_, a)| (*a).clone())
}
