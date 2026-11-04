//! CANDIDATE policy — static-plus (EXP21).
//!
//! Experiment 21: the champion structure WITHOUT probes: pending
//! decisions resolved by static option scores (hex adjacency / target
//! choice), award funding gated by metric leadership (funding a
//! behind-award is pure cost), and card plays ranked by tag-scaled
//! production at the dynamic terraform-pace horizon. The probe
//! machinery stays defined but unused; this candidate's side of an
//! evaluation is cheap enough to reliably fit the 2-minute budget.

use tfm_engine_rs::actions::{Action, SpName};
use tfm_engine_rs::agents::{opening_choices, prelude_upfront_mc, PAIRS};
use tfm_engine_rs::data::{card_data, corporation_data, jint, jarray, jobj, jstr, prelude_data};
use tfm_engine_rs::outcome::player_total_vp;
use tfm_engine_rs::payment::discounted_card_cost;
use tfm_engine_rs::rng::PythonRng;
use tfm_engine_rs::rules::{card_requirement_failure_reason, legal_actions};
use tfm_engine_rs::state::{Card, GameState, MAX_OCEANS, MAX_OXYGEN, MAX_TEMPERATURE};
use tfm_engine_rs::transition::apply_action_mut;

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

// ---------------------------------------------------------------------
// MC-equivalent value model (1 VP = 5 MC).
// ---------------------------------------------------------------------

/// Generations of production income the opening stage can expect.
const HORIZON: f64 = 15.0;
/// Generations of production income a mid-game static play expects.
const MID_HORIZON: f64 = 7.0;
const PROBE_CAP: usize = 48;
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

/// Dynamic horizon: expected remaining gens from terraform pace.
fn remaining_horizon(state: &GameState) -> f64 {
    let g = &state.global_params;
    let done = (g.temperature + 30) as f64 / 2.0 + g.oceans as f64 + g.oxygen as f64;
    let remaining = (42.0 - done).max(0.0);
    if remaining <= 1.0 {
        return 1.0;
    }
    let cur_gen = (state.generation as f64).max(1.0);
    let rate = (done / cur_gen).max(1.5);
    (remaining / rate).clamp(1.0, (50.0 - cur_gen).max(1.0))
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

/// Holding value of a card (opening keeps / draft picks).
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

fn card_cost_of(id: u32) -> i32 {
    card_data(id)
        .and_then(|d| jint(d, "cost"))
        .unwrap_or(0) as i32
}

// ---------------------------------------------------------------------
// Lookahead machinery (unused in this candidate but kept for the
// next experiments).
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

#[allow(dead_code)]
fn hand_sum(state: &GameState, pid: usize, horizon: f64, memo: &mut Vec<(usize, u32, f64)>) -> f64 {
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

#[allow(dead_code)]
fn assets_of(state: &GameState, pid: usize, horizon: f64, memo: &mut Vec<(usize, u32, f64)>) -> f64 {
    let p = state.player(pid);
    let mut v = p.mc as f64
        + p.steel as f64 * 2.0
        + p.titanium as f64 * 3.0
        + p.microbes as f64 * 1.5
        + p.animals as f64 * 3.0
        + p.plants as f64 * 2.2
        + (p.energy + p.heat) as f64 * 0.6;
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

#[allow(dead_code)]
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

/// Resolve queued pending decisions greedily inside a probe.
#[allow(dead_code)]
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

/// Static score for one pending-decision option.
fn decision_option_score(state: &GameState, pid: usize, action: &Action) -> i64 {
    match action {
        Action::CompletePlayerDecision { decision, value, .. } => match decision.as_str() {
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
            "player_target" | "virus_target" | "hired_raiders_choice"
            | "sabotage_choice" | "large_convoy_target" | "ghg_producing_bacteria"
            | "nitrite_reducing_bacteria" | "extreme_cold_fungus_target"
            | "local_heat_trapping_target" => {
                if let Ok(t) = value.repr().parse::<i64>() {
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

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "static-plus: award-aware + tag-aware cards + static pending (EXP21)".to_string()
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
        // Research purchase (loop-with-sentinel): never buy — end prompt.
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
        // Pending decision prompts: static option scores.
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
        // PURE STATIC argmax (no probes).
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
                if corp_start_mc[ci] < pre_upfront[ai].saturating_add(pre_upfront[bi]) {
                    continue;
                }
                let budget = (if pair_budgets.len() == 2 * PAIRS.len() {
                    pair_budgets[ci * PAIRS.len() + pi]
                } else {
                    max_keep
                })
                .min(card_delta.len());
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

/// Mid-game static scoring.
fn score(state: &GameState, player_id: usize, action: &Action) -> i64 {
    let player = state.player(player_id);
    let params = &state.global_params;
    match action {
        Action::ClaimMilestone { .. } => 12_000,
        // Award (5 VP) only worth funding while leading or tied.
        Action::FundAward { award_id } => {
            let funded = state.awards.iter().filter(|a| a.funded_by.is_some()).count();
            let cost = [8, 14, 20][funded.min(2)];
            let Some(award) = state.awards.iter().find(|a| a.id == *award_id) else {
                return -10;
            };
            match award.metric(state, player_id).cmp(&award.metric(state, 1 - player_id)) {
                std::cmp::Ordering::Greater => 11_000,
                std::cmp::Ordering::Equal => 9_500,
                std::cmp::Ordering::Less => -60,
            }
        }
        Action::FinalGreeneryPlacement => 10_000,
        Action::ConvertPlants { .. } => 1_200,
        Action::ConvertHeat { .. } => {
            if params.temperature >= MAX_TEMPERATURE { 30 } else { 1_100 }
        }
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
        Action::PerformCardAction { .. } => 700,
        Action::PerformCorporationAction { .. } => 700,
        Action::PlayCard { card_id, .. } => {
            // Tag-aware static rank at the dynamic horizon.
            let d = match card_data(*card_id) {
                Some(d) => d,
                None => return -50,
            };
            let tags: Vec<String> = state
                .player(player_id)
                .available_cards
                .iter()
                .find(|c| c.id == *card_id)
                .map(|c| c.tags.to_vec())
                .unwrap_or_else(|| {
                    jarray(d, "tags")
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default()
                });
            let cost = discounted_card_cost(card_cost_of(*card_id), player, &tags) as f64;
            let mh = remaining_horizon(state);
            let mut value = jint(d, "vp").unwrap_or(0) as f64 * 15.0;
            if jstr(d, "type") == Some("active") {
                value += 6.0;
            }
            if let Some(acts) = jarray(d, "card_actions") {
                value += acts.len() as f64 * 3.0;
            }
            if let Some(effs) = jarray(d, "immediate_effects") {
                for e in effs {
                    let ty = jstr(e, "type").unwrap_or("");
                    let amt = jint(e, "amount").unwrap_or(0) as f64;
                    let res = jstr(e, "resource").unwrap_or("");
                    value += match ty {
                        "prod" => mh * prod_unit_value(res),
                        "prod_per_tag" | "prod_per_n_tag" => {
                            let tag = jstr(e, "tag").unwrap_or("");
                            mh * prod_unit_value(res)
                                * tfm_engine_rs::card_helpers::count_player_tags(
                                    state,
                                    player_id,
                                    tag,
                                ) as f64
                        }
                        _ => effect_value_of(ty, amt, res, mh),
                    };
                }
            }
            200 + ((value - cost) * 20.0) as i64
        }
        Action::CompletePlayerDecision { .. } => 600,
        Action::SelectOption { .. } | Action::MultiSelectOption { .. } => 550,
        Action::SellPatents { .. } => -10,
        Action::Pass | Action::PassSecondAction => 0,
        _ => 50,
    }
}