//! CANDIDATE policy — unified MC-delta engine (lookahead + static merge).
//!
//! Experiment 13: ONE consistent scale for the mid-game argmax. The
//! high-leverage few (standard projects, conversions, the top-4 cards
//! by static MC value) are probed on cloned states with greedy
//! chain-resolution of queued pending decisions; everything else is
//! statically estimated in MC units (the probe-play delta structure:
//! playing a card gains what the hand no longer holds). Pending
//! prompts resolve by static option scores. Passing scores −6: only
//! clearly-bad actions stay below it. Research prompts keep exp5
//! behavior.

use tfm_engine_rs::actions::Action;
use tfm_engine_rs::agents::{opening_choices, prelude_upfront_mc, PAIRS};
use tfm_engine_rs::data::{card_data, corporation_data, jint, jarray, jobj, jstr, prelude_data};
use tfm_engine_rs::outcome::player_total_vp;
use tfm_engine_rs::payment::discounted_card_cost;
use tfm_engine_rs::rng::PythonRng;
use tfm_engine_rs::rules::{card_requirement_failure_reason, legal_actions};
use tfm_engine_rs::state::{Card, GameState};
use tfm_engine_rs::transition::apply_action_mut;

use crate::Policy;

pub struct TfmPolicy {
    rng: PythonRng,
    /// Per-generation memo of card static deltas (card_id → MC units)
    /// and the generation it was built at. The policy instance acts for
    /// exactly one seat, so pid is fixed.
    est_gen: i32,
    est_cache: Vec<(u32, f64)>,
}

impl TfmPolicy {
    pub fn new(seed: u64, seat: usize) -> Self {
        // Distinct stream per seat, so both seats can run this policy
        // in the same game without producing identical choices.
        Self {
            rng: PythonRng::new(seed ^ (seat as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            est_gen: -1,
            est_cache: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------
// MC-equivalent value model (1 VP = 5 MC).
// ---------------------------------------------------------------------

/// Generations of production income the opening stage can expect.
const HORIZON: f64 = 15.0;
/// Generations of production income a static mid-game estimate expects.
const MID_HORIZON: f64 = 7.0;

/// MC worth of passing (only clearly-bad actions stay below it).
const PASS_PENALTY: f64 = -6.0;

fn prod_unit_value(res: &str) -> f64 {
    match res {
        "mc_prod" => 1.0,
        "steel_prod" => 1.6,
        "titanium_prod" => 2.2,
        "plant_prod" => 0.8,
        "energy_prod" | "heat_prod" => 0.6,
        _ => 1.0,
    }
}

fn gain_value(res: &str) -> f64 {
    match res {
        "mc" => 1.0,
        "steel" => 2.0,
        "titanium" => 3.0,
        "plants" => 0.7,
        "energy" | "heat" => 0.6,
        "microbes" | "microbe" => 1.5,
        "animals" | "animal" => 3.0,
        "science" => 2.0,
        "floater" => 0.8,
        "fighter" => 1.0,
        "data" => 1.0,
        _ => 1.0,
    }
}

/// Dynamic horizon for the lookahead: income expected for the rest of
/// the game (games end around generation 12-14).
fn remaining_horizon(generation: i32) -> f64 {
    (14.0 - generation as f64).max(2.0)
}

/// Score a single card/corp/prelude effect dict (static scale).
fn effect_value_of(ty: &str, amt: f64, res: &str, horizon: f64) -> f64 {
    let tr_step = 5.0 + horizon;
    match ty {
        "prod" => horizon * prod_unit_value(res),
        "any_prod" => 20.0,
        "gain_resource" => amt * gain_value(res),
        "place_ocean" => tr_step,
        "raise_temperature" | "raise_oxygen" => tr_step,
        "place_greenery" => tr_step + 5.0,
        "place_city" => 9.0,
        "place_capital" | "place_tile" => 12.0,
        "draw_cards" => 3.2 * amt,
        "gain_tr" => tr_step * amt,
        "card_cost_discount" | "rebate" => amt.abs() * 8.0,
        "next_card_discount" => amt.abs() * 6.0,
        "rebate_on_cost_threshold" => amt.abs() * 8.0,
        "exchange_rate" | "titanium_exchange_rate_bonus" => 15.0,
        "wild_tag_effect" | "reveal_until_tagged_cards" => 8.0,
        "play_card_ignore_global_requirements" => 20.0,
        "select_and_play_prelude" | "increase_lowest_production" => 20.0,
        "fund_award" => 12.0,
        "unmi_action" => 10.0,
        "on_earth_tag_draw_card" | "on_event_play_gain_mc" => 15.0,
        "on_non_negative_vp_card_gain_mc" => 20.0,
        "on_city_placed_increase_mc_prod" => 30.0,
        "on_jovian_tag_increase_mc_prod" => 12.0,
        "on_city_place_gain_mc" | "mineral_bonus_to_steel_production" => 8.0,
        "greenery_plant_cost" | "heat_as_mc" | "global_requirement_modifier"
        | "power_card_and_sp_discount" | "earth_card_discount"
        | "science_card_discount" | "building_card_discount" => 8.0,
        _ => 5.0,
    }
}

/// Sum effect values over one JSON blob's effect list ($key).
macro_rules! eff_sum {
    ($data:expr, $key:expr, $horizon:expr) => {{
        let mut s = 0.0f64;
        if let Some(effs) = jarray($data, $key) {
            for e in effs {
                let ty = jstr(e, "type").unwrap_or("");
                let amt = jint(e, "amount").unwrap_or(0) as f64;
                let res = jstr(e, "resource").unwrap_or("");
                s += effect_value_of(ty, amt, res, $horizon);
            }
        }
        s
    }};
}

/// How much holding this card is worth (MC-equivalents), before any
/// price. Used for opening keeps and draft picks (HORIZON scale).
fn card_hold_value(card_id: u32, horizon: f64) -> f64 {
    let Some(d) = card_data(card_id) else { return 0.0 };
    let mut v = jint(d, "vp").unwrap_or(0) as f64 * 15.0;
    v += eff_sum!(d, "immediate_effects", horizon);
    if jstr(d, "type") == Some("active") {
        v += 6.0;
    }
    if let Some(acts) = jarray(d, "card_actions") {
        v += acts.len() as f64 * 3.0;
    }
    v
}

/// Static play-delta estimate for a card (`Card` in my hand), in the
/// same units as probe deltas: playing realizes the net play value the
/// hand still held.
fn card_static_delta(
    state: &GameState,
    pid: usize,
    card: &Card,
    horizon: f64,
) -> f64 {
    let Some(d) = card_data(card.id) else { return 0.0 };
    let cost = discounted_card_cost(card.cost, state.player(pid), &card.tags) as f64;
    let mut raw = jint(d, "vp").unwrap_or(0) as f64 * 5.0;
    raw += eff_sum!(d, "immediate_effects", horizon);
    for (res, amount) in &card.resources {
        raw += (*amount as f64) * gain_value(res);
    }
    if jstr(d, "type") == Some("active") {
        raw += 4.0;
    }
    raw += card.card_actions.len() as f64 * 2.0;
    let blocked = card_requirement_failure_reason(state, pid, d).is_some();
    let net = (raw - 0.9 * cost) * if blocked { 0.4 } else { 1.0 };
    0.5 * net
}

// ---------------------------------------------------------------------
// Lookahead probe machinery (standard projects + top cards).
// ---------------------------------------------------------------------

fn hand_card_net(state: &GameState, pid: usize, card: &Card, horizon: f64) -> f64 {
    let Some(d) = card_data(card.id) else { return 0.25 };
    let cost = discounted_card_cost(card.cost, state.player(pid), &card.tags) as f64;
    let mut raw = jint(d, "vp").unwrap_or(0) as f64 * 5.0;
    raw += eff_sum!(d, "immediate_effects", horizon);
    for (res, amount) in &card.resources {
        raw += (*amount as f64) * gain_value(res);
    }
    if jstr(d, "type") == Some("active") {
        raw += 4.0;
    }
    raw += card.card_actions.len() as f64 * 2.0;
    let blocked = card_requirement_failure_reason(state, pid, d).is_some();
    let net = (raw - 0.9 * cost) * if blocked { 0.4 } else { 1.0 };
    net.max(0.25)
}

/// Static estimate cache key suffix for card-action estimates.
fn card_action_key(card_id: u32, action_id: i64) -> u32 {
    card_id.wrapping_mul(1000).wrapping_add(action_id as u32 & 0x3ff)
}

/// Value of a hand; memoized per (player, card) inside one decision.
fn hand_sum(
    state: &GameState,
    pid: usize,
    horizon: f64,
    memo: &mut Vec<(usize, u32, f64)>,
) -> f64 {
    let mut total = 0.0;
    for c in &state.player(pid).available_cards {
        if let Some(&(_, _, v)) = memo.iter().find(|(p, id, _)| *p == pid && *id == c.id) {
            total += v;
        } else {
            let v = 0.5 * hand_card_net(state, pid, c, horizon);
            memo.push((pid, c.id, v));
            total += v;
        }
    }
    total
}

fn assets_of(state: &GameState, pid: usize, horizon: f64, memo: &mut Vec<(usize, u32, f64)>) -> f64 {
    let p = state.player(pid);
    let mut v = p.mc as f64
        + p.steel as f64 * 2.0
        + p.titanium as f64 * 3.0
        + p.microbes as f64 * 1.5
        + p.animals as f64 * 3.0
        + p.plants as f64 * 2.2
        + (p.energy + p.heat) as f64 * 0.6;
    // Production phase: mc += mc_prod + tr (TR is direct MC income).
    v += horizon
        * (p.mc_prod as f64 * 1.0
            + p.tr as f64
            + p.steel_prod as f64 * 1.6
            + p.titanium_prod as f64 * 2.2
            + p.plant_prod as f64 * 0.8
            + (p.energy_prod + p.heat_prod) as f64 * 0.6);
    for c in &p.played_cards {
        for (res, amount) in &c.resources {
            v += (*amount as f64) * gain_value(res);
        }
    }
    v += hand_sum(state, pid, horizon, memo);
    v
}

/// Lookahead objective: my VP (×5 MC) + assets − the opponent's (×1.0).
fn lookahead_value(
    state: &GameState,
    me: usize,
    opp_w: f64,
    horizon: f64,
    memo: &mut Vec<(usize, u32, f64)>,
) -> f64 {
    let oi = 1 - me;
    5.0 * player_total_vp(state, me) as f64
        + assets_of(state, me, horizon, memo)
        - opp_w * (5.0 * player_total_vp(state, oi) as f64 + assets_of(state, oi, horizon, memo))
}

/// Resolve queued pending decisions greedily inside a probe (best
/// static option), simulating what the next decisions will do.
fn chain_resolve(probe: &mut GameState, pid: usize) {
    for _ in 0..4 {
        if probe.players[pid].pending_player_decision.is_none() {
            return;
        }
        let opts = legal_actions(probe, pid, 0);
        if opts.is_empty()
            || !matches!(
                opts[0],
                Action::CompletePlayerDecision { .. } | Action::FinalGreeneryPlacement
            )
        {
            return;
        }
        let mut best_i = 0usize;
        let mut best_s = i64::MIN;
        for (i, o) in opts.iter().enumerate() {
            let s = decision_option_score(probe, pid, o);
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        let action = opts[best_i].clone();
        if apply_action_mut(probe, pid, &action).is_err() {
            return;
        }
    }
}

/// Static score for one pending-decision option (chain + prompt path).
fn decision_option_score(state: &GameState, pid: usize, action: &Action) -> i64 {
    match action {
        Action::CompletePlayerDecision { decision, value, .. } => match decision.as_str() {
            // Tile placement: score the hex by neighborhood value.
            "tile_placement" => {
                let Some(pair) = value.pair_key() else { return 0 };
                let (col, row) = (pair.0 as i32, pair.1 as i32);
                let mut s = 0i64;
                for n in state.board.neighbors(col, row) {
                    match n.kind {
                        tfm_engine_rs::state::HexKind::City => s += 4,
                        tfm_engine_rs::state::HexKind::Greenery => s += 3,
                        tfm_engine_rs::state::HexKind::Ocean => s += 1,
                        _ => {}
                    }
                    if n.owner == Some(pid) {
                        s += 2;
                    }
                    s += n.placement_bonus.len() as i64;
                }
                s
            }
            // Target choices: hitting the opponent beats self-targeting.
            "player_target" | "virus_target" | "hired_raiders_choice"
            | "sabotage_choice" | "large_convoy_target" | "ghg_producing_bacteria"
            | "nitrite_reducing_bacteria" | "extreme_cold_fungus_target"
            | "local_heat_trapping_target" => {
                if let Some(t) = value.repr().parse::<i64>().ok() {
                    if t as usize != pid { 10 } else { -30 }
                } else {
                    0
                }
            }
            _ => 0,
        },
        Action::FinalGreeneryPlacement => 5,
        _ => 0,
    }
}

/// Static MC-unit delta for the actions we do not probe.
fn static_estimate(state: &GameState, pid: usize, action: &Action, horizon: f64) -> f64 {
    match action {
        // Milestones cost 8 and are worth 5 VP (engine checks met+paid).
        Action::ClaimMilestone { .. } => 25.0 - 8.0,
        // Award value depends on whether I currently lead its metric.
        Action::FundAward { award_id } => {
            let funded = state.awards.iter().filter(|a| a.funded_by.is_some()).count();
            let cost = [8.0, 14.0, 20.0][funded.min(2)];
            let Some(award) = state.awards.iter().find(|a| a.id == *award_id) else {
                return -10.0;
            };
            let me_m = award.metric(state, pid);
            let opp_m = award.metric(state, 1 - pid);
            match me_m.cmp(&opp_m) {
                std::cmp::Ordering::Greater => 25.0 - cost,
                std::cmp::Ordering::Equal => 10.0 - cost,
                std::cmp::Ordering::Less => -cost,
            }
        }
        // Repeatable card actions: small static estimates by type.
        Action::PerformCardAction { card_id, action_id, .. } => {
            let mut v = 3.0;
            if let Some(d) = card_data(*card_id) {
                if let Some(acts) = jarray(d, "card_actions") {
                    if let Some(a) = acts.get(*action_id as usize) {
                        // The action's cost dict (mc/steel/energy...).
                        if let Some(cost) = jobj(a, "cost") {
                            for (k, n) in cost.iter() {
                                let n = n.as_f64().unwrap_or(0.0);
                                v -= match k.as_str() {
                                    "mc" => n,
                                    "steel" => n * 2.0,
                                    "titanium" => n * 3.0,
                                    "plants" => n * 2.2,
                                    "energy" | "heat" => n * 0.6,
                                    "energy_prod" | "heat_prod" => n * 0.6 * horizon,
                                    "mc_prod" => n * horizon,
                                    "steel_prod" => n * 1.6 * horizon,
                                    _ => n * 2.0,
                                };
                            }
                        }
                        // The action's payload by handler type.
                        v += match jstr(a, "type").unwrap_or("") {
                            "inventors_guild" | "development_center" => 5.0,
                            "place_ocean" => 5.0 + horizon,
                            "underground_detonations" => 4.0,
                            "electro_catapult" | "birds" | "caretaker_contract"
                            | "physics_complex" | "power_infrastructure"
                            | "water_splitting_plant" => 4.0,
                            "predators" | "ants" | "tardigrades" | "fish"
                            | "small_animals" | "psychrophiles" | "symbiotic_fungus"
                            | "extreme_cold_fungus" | "ghg_producing_bacteria"
                            | "nitrite_reducing_bacteria" | "regolith_eaters"
                            | "security_fleet" | "ironworks" | "steelworks"
                            | "ore_processor" | "martian_rails" | "space_mirrors"
                            | "space_elevator" | "ai_central" | "restricted_area"
                            | "business_network" | "industrial_center" => 3.0,
                            "search_for_life" => 1.5,
                            "equatorial_magnetizer" => 5.0,
                            _ => 3.0,
                        };
                    }
                }
            }
            v
        }
        Action::PerformCorporationAction { .. } => 3.0,
        // Selling patents for 1 MC is worse than passing.
        Action::SellPatents { .. } => -6.2,
        _ => 0.0,
    }
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "unified MC-delta engine: probes (SPs/conversions/top-4 cards) + static merge".to_string()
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
        // Opening prompt: single OpeningChoice describing the joint
        // (corp, prelude pair, kept-cards) space.
        for action in actions {
            if let Action::OpeningChoice {
                max_keep,
                pair_budgets,
                ..
            } = action
            {
                let offered = action.clone();
                if let Some(better) = Self::opening_choice(state, *max_keep, pair_budgets) {
                    return better;
                }
                // Fallback (unexpected offer shape): uniform sampling.
                let choices = opening_choices(*max_keep, pair_budgets);
                if choices.is_empty() {
                    return offered;
                }
                return choices[self.rng.choose_index(choices.len())].clone();
            }
        }
        // Research draft: pick the highest-value offered card.
        for action in actions {
            if let Action::SelectOption { kind, index } = action {
                if kind == "research_pick" {
                    if let Some(offer) = state.current_offer.as_ref() {
                        if offer.card_ids.len() == actions.len() {
                            let mut best_i = *index;
                            let mut best_v = card_hold_value(offer.card_ids[*index], HORIZON);
                            for i in 0..offer.card_ids.len() {
                                let v = card_hold_value(offer.card_ids[i], HORIZON);
                                if v > best_v {
                                    best_v = v;
                                    best_i = i;
                                }
                            }
                            return Action::SelectOption {
                                kind: kind.clone(),
                                index: best_i,
                            };
                        }
                    }
                }
            }
        }
        // Research purchase (loop-with-sentinel): this experiment never
        // buys drafted cards — terminate immediately.
        for action in actions {
            if let Action::MultiSelectOption { kind, .. } = action {
                if kind == "research_purchase" {
                    return Action::MultiSelectOption {
                        kind: kind.clone(),
                        indices: Vec::new(),
                    };
                }
            }
        }
        // Pending-decision prompts: static option scores (cheap).
        if state.players[player_id].pending_player_decision.is_some() {
            let mut best = vec![0usize];
            let mut best_score = decision_option_score(state, player_id, &actions[0]);
            for (i, action) in actions.iter().enumerate().skip(1) {
                let s = decision_option_score(state, player_id, action);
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
            return actions[idx].clone();
        }
        // Unified mid-game decision: (a) probe the high-leverage few —
        // standard projects (deduped by name), conversions, and top
        // static-valued cards (cap 5); (b) statically estimate the rest
        // in the same MC units (card deltas cached per generation);
        // (c) take the argmax above the pass floor.
        let horizon = remaining_horizon(state.generation);
        if self.est_gen != state.generation {
            self.est_gen = state.generation;
            self.est_cache.clear();
        }
        let est_cache = &mut self.est_cache;
        let mut memo: Vec<(usize, u32, f64)> = Vec::new();
        let base = lookahead_value(state, player_id, 1.0, horizon, &mut memo);

        let mut probes: Vec<usize> = Vec::new();
        let mut seen_cards: Vec<u32> = Vec::new();
        let mut seen_sp: Vec<u8> = Vec::new();
        let mut card_delta: Vec<(f64, usize)> = Vec::new();
        for (i, action) in actions.iter().enumerate() {
            match action {
                Action::StandardProject { name, .. } if !seen_sp.contains(&(*name as u8)) => {
                    seen_sp.push(*name as u8);
                    probes.push(i);
                }
                Action::ConvertPlants { .. } | Action::ConvertHeat { .. } => probes.push(i),
                Action::PlayCard { card_id, .. } => {
                    if seen_cards.contains(card_id) {
                        continue;
                    }
                    seen_cards.push(*card_id);
                    let delta = if let Some(&(_, d)) =
                        est_cache.iter().find(|(id, _)| id == card_id)
                    {
                        d
                    } else if let Some(c) = state
                        .player(player_id)
                        .available_cards
                        .iter()
                        .find(|c| c.id == *card_id)
                    {
                        let d = card_static_delta(state, player_id, c, horizon);
                        est_cache.push((*card_id, d));
                        d
                    } else {
                        0.0
                    };
                    card_delta.push((delta, i));
                }
                _ => {}
            }
        }
        // The rest: static estimates (cards outside probes, milestones,
        // awards, actives, corp actions, sells).
        let mut cands: Vec<(f64, usize)> = Vec::new();
        card_delta.sort_by(|a: &(f64, usize), b: &(f64, usize)| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        for (rank, &(d, i)) in card_delta.iter().enumerate() {
            if rank >= 5 {
                cands.push((d, i)); // static estimate
            }
        }
        for (i, action) in actions.iter().enumerate() {
            match action {
                Action::PlayCard { .. } | Action::StandardProject { .. }
                | Action::ConvertPlants { .. } | Action::ConvertHeat { .. } => {}
                Action::Pass | Action::PassSecondAction => {}
                _ => {
                    // Per-generation cache for repeatable-action estimates.
                    let key = match action {
                        Action::PerformCardAction { card_id, action_id, .. } => {
                            Some(card_action_key(*card_id, *action_id))
                        }
                        _ => None,
                    };
                    let d = match key.and_then(|k| {
                        est_cache
                            .iter()
                            .find(|(id, _)| *id == k.wrapping_mul(3) + 1)
                            .map(|v| v.1)
                    }) {
                        Some(d) => d,
                        None => {
                            let d = static_estimate(state, player_id, action, horizon);
                            if let Some(k) = key {
                                est_cache.insert(0, (k.wrapping_mul(3) + 1, d));
                            }
                            d
                        }
                    };
                    cands.push((d, i));
                }
            }
        }

        // Probe the high-leverage few (cap 5 total).
        if probes.len() > 5 {
            probes.truncate(5);
        }
        for &i in &probes {
            let action = &actions[i];
            let mut probe = state.clone();
            if apply_action_mut(&mut probe, player_id, action).is_err() {
                continue;
            }
            chain_resolve(&mut probe, player_id);
            let v = lookahead_value(&probe, player_id, 1.0, horizon, &mut memo) - base;
            cands.push((v, i));
        }

        // Argmax above the pass floor; random tie-break.
        let mut best_delta = PASS_PENALTY;
        let mut ties: Vec<usize> = Vec::new();
        for &(d, i) in &cands {
            if d > best_delta + 1e-9 {
                best_delta = d;
                ties.clear();
                ties.push(i);
            } else if d > PASS_PENALTY + 1e-9 && (d - best_delta).abs() <= 1e-9 {
                ties.push(i);
            }
        }
        if !ties.is_empty() {
            return actions[ties[self.rng.choose_index(ties.len())]].clone();
        }
        // Nothing beats passing.
        return Action::Pass;
    }
}

impl TfmPolicy {
    /// Pick the highest-scoring (corp, prelude pair, keeps) triple from
    /// the current offer; `None` when the offer shape is unexpected.
    fn opening_choice(
        state: &GameState,
        max_keep: usize,
        pair_budgets: &[usize],
    ) -> Option<Action> {
        let offer = state.current_offer.as_ref()?;
        if offer.corp_ids.len() != 2 || offer.prelude_ids.len() != 4 {
            return None;
        }
        // Corporations: start MC + effects + actions + start_production.
        let mut corp_score = Vec::with_capacity(2);
        let mut corp_start_mc = Vec::with_capacity(2);
        for &cid in &offer.corp_ids {
            let d = corporation_data(cid)?;
            let mut s = jint(d, "start_mc").unwrap_or(0) as f64;
            s += eff_sum!(d, "effects", HORIZON);
            if let Some(acts) = jarray(d, "actions") {
                for a in acts {
                    let ty = jstr(a, "type").unwrap_or("");
                    s += match ty {
                        "select_and_play_prelude" | "increase_lowest_production" => 20.0,
                        "fund_award" => 12.0,
                        "unmi_action" => 10.0,
                        "place_city" => 8.0,
                        "draw_cards" => 9.0,
                        _ => 5.0,
                    };
                }
            }
            if let Some(sp) = jobj(d, "start_production") {
                for (k, v) in sp.iter() {
                    s += HORIZON * prod_unit_value(k) * v.as_f64().unwrap_or(0.0);
                }
            }
            corp_score.push(s);
            corp_start_mc.push(jint(d, "start_mc").unwrap_or(0) as usize);
        }
        // Preludes: immediate effects + vp − upfront MC drain.
        let mut pre_score = Vec::with_capacity(4);
        let mut pre_upfront = Vec::with_capacity(4);
        for &pid in &offer.prelude_ids {
            let d = prelude_data(pid)?;
            let mut s = jint(d, "vp").unwrap_or(0) as f64 * 5.0;
            s += eff_sum!(d, "immediate_effects", HORIZON);
            pre_upfront.push(prelude_upfront_mc(pid));
            pre_score.push(s);
        }
        // Cards: value of holding each (kept at a flat 3 MC).
        let card_delta: Vec<f64> = offer
            .card_ids
            .iter()
            .map(|&id| card_hold_value(id, HORIZON) - 3.0)
            .collect();
        // Enumerate (corp, pair) combos; pick the best total.
        let mut best: Option<(f64, usize, (usize, usize), Vec<usize>)> = None;
        for ci in 0..2 {
            for pi in 0..PAIRS.len() {
                let (ai, bi) = PAIRS[pi];
                // The engine would MC-underflow on this combo: skip.
                if corp_start_mc[ci] < pre_upfront[ai].saturating_add(pre_upfront[bi]) {
                    continue;
                }
                let budget = (if pair_budgets.len() == 2 * PAIRS.len() {
                    pair_budgets[ci * PAIRS.len() + pi]
                } else {
                    max_keep
                })
                .min(card_delta.len());
                // Keeps: sort by delta desc, take positive up to budget.
                let mut order: Vec<usize> = (0..card_delta.len()).collect();
                order.sort_by(|&x, &y| {
                    card_delta[y]
                        .partial_cmp(&card_delta[x])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| x.cmp(&y))
                });
                let mut keeps = Vec::new();
                let mut keep_sum = 0.0;
                for &k in &order {
                    if keeps.len() >= budget || card_delta[k] <= 0.0 {
                        break;
                    }
                    keeps.push(k);
                    keep_sum += card_delta[k];
                }
                let total = corp_score[ci] + pre_score[ai] + pre_score[bi] + keep_sum;
                if best.is_none() || total > best.as_ref().unwrap().0 {
                    best = Some((total, ci, (ai, bi), keeps));
                }
            }
        }
        let (_, ci, (ai, bi), keeps) = best?;
        Some(Action::OpeningChoice {
            corp_index: ci,
            prelude_indices: (ai, bi),
            kept_card_indices: keeps,
            max_keep,
            pair_budgets: pair_budgets.to_vec(),
        })
    }
}