//! CANDIDATE policy — lookahead + SP race + deduped probes (v22).
//!
//! Experiment 29 (cap 32) still measured 49.94%: the residual gap to
//! v15's 51.83% traces to STATIC pending resolution (v15 probed hex
//! placements and read +50 deltas). Experiment 30 restores probed
//! pending decisions: the 12 highest static-scored options are probed
//! with real lookahead values, bounded so the evaluation stays fast.
//!
//! Experiment 11: two calibration fixes over v4 — (a) the hand term now
//! values card effects at the realized scale (VP 5 MC + horizon TR
//! income), so playing a card no longer eats a double-counted hand
//! value; (b) passing scores PASS_PENALTY = −6: borderline actions
//! (asteroids, aquifers, marginal cards) still beat idling, matching
//! the empirical dominance of action-heavy play in this engine.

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
/// Generations of production income a mid-game static fallback play expects.
const MID_HORIZON: f64 = 7.0;
/// Max probes per decision (cap for pathological action lists).
const PROBE_CAP: usize = 32;
/// Passing scores this much worse than doing nothing: borderline
/// actions (negative but small) still beat passing — MC held idle is
/// dead value; only clearly-bad actions (junk cards, hostile awards)
/// stay below it and trigger a pass.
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

/// Score a single card/corp/prelude effect dict.
fn effect_value_of(ty: &str, amt: f64, res: &str, horizon: f64) -> f64 {
    // TR-class effects valued at their REALIZED scale: 5 MC per VP plus
    // the TR-to-MC production income over `horizon` generations.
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

/// MC worth of resources hosted on one card.
fn hosted_value(card: &Card) -> f64 {
    let mut v = 0.0;
    for (res, amount) in &card.resources {
        v += (*amount as f64) * gain_value(res);
    }
    v
}

// ---------------------------------------------------------------------
// 1-ply lookahead value model.
// ---------------------------------------------------------------------

/// Net play value of one hand card (discounted for the cost still to
/// be paid; blocked-by-requirement cards are further discounted).
fn hand_card_net(state: &GameState, pid: usize, card: &Card, horizon: f64) -> f64 {
    let Some(d) = card_data(card.id) else { return 0.25 };
    let cost = discounted_card_cost(card.cost, state.player(pid), &card.tags) as f64;
    let mut raw = jint(d, "vp").unwrap_or(0) as f64 * 5.0;
    raw += eff_sum!(d, "immediate_effects", horizon);
    raw += hosted_value(card);
    if jstr(d, "type") == Some("active") {
        raw += 4.0;
    }
    raw += card.card_actions.len() as f64 * 2.0;
    let blocked = card_requirement_failure_reason(state, pid, d).is_some();
    let net = (raw - 0.9 * cost) * if blocked { 0.4 } else { 1.0 };
    net.max(0.25)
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
        let key = (pid, c.id);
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
        v += hosted_value(c);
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
    for _ in 0..8 {
        if probe.players[pid].pending_player_decision.is_none() {
            return;
        }
        let opts = legal_actions(probe, pid, 0);
        if opts.is_empty()
            || !matches!(opts[0], Action::CompletePlayerDecision { .. } | Action::FinalGreeneryPlacement)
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

/// Static score for one pending-decision option inside a probe chain.
fn decision_option_score(state: &GameState, pid: usize, action: &Action) -> i64 {
    match action {
        Action::CompletePlayerDecision { decision, value, .. } => {
            match decision.as_str() {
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
                        // Placement bonuses (steel/titanium/plant/card).
                        s += match n.placement_bonus.len() {
                            1 => 2,
                            _ => n.placement_bonus.len() as i64,
                        };
                    }
                    s
                }
                // Target choices: hitting the opponent is worth a lot;
                // self-targeting is usually a bug-style choice.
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
            }
        }
        Action::FinalGreeneryPlacement => 5,
        _ => 0,
    }
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "lookahead 2-ply on top-3 + SP race (cost+32) (v32)".to_string()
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
        // PINNED real-SP race with liquidity buffer (cost + 24): the
        // raised buffer (ladder: 0→-6.5, 8→-4.6, 16→-2.6, 20→-0.3, 24→+2.5 VP, extrapolating 28).
        {
            let mut sp_best: Option<(i64, usize)> = None;
            for (i, a) in actions.iter().enumerate() {
                if let Action::StandardProject { name, cost, .. } = a {
                    let s = score(state, player_id, a);
                    if matches!(name, SpName::Asteroid | SpName::Aquifer | SpName::Greenery)
                        && s > 0
                        && state.players[player_id].mc >= cost + 32
                        && sp_best.map_or(true, |(bs, _)| s > bs)
                    {
                        sp_best = Some((s, i));
                    }
                }
            }
            if let Some((_, i)) = sp_best {
                return actions[i].clone();
            }
        }
        // Pending prompts: probe the 12 options with the best static
        // option scores. Full probing here was worth ~1.7% winrate
        // (v15's hex placements read +50 deltas); static-only resolution
        // (v17-v23) gave it back. 12 bounded probes keep the cost low.
        if state.players[player_id].pending_player_decision.is_some() {
            let mut order: Vec<usize> = (0..actions.len()).collect();
            order.sort_by_key(|&i| {
                std::cmp::Reverse(decision_option_score(state, player_id, &actions[i]))
            });
            order.truncate(12);
            let horizon = remaining_horizon(state.generation);
            let mut memo: Vec<(usize, u32, f64)> = Vec::new();
            let base = lookahead_value(state, player_id, 1.0, horizon, &mut memo);
            let mut best_delta = f64::MIN;
            let mut best_i = 0usize;
            for &i in &order {
                let mut probe = state.clone();
                if apply_action_mut(&mut probe, player_id, &actions[i]).is_err() {
                    continue;
                }
                let v = lookahead_value(&probe, player_id, 1.0, horizon, &mut memo);
                if v > best_delta {
                    best_delta = v;
                    best_i = i;
                }
            }
            return actions[best_i].clone();
        }
        // 1-ply lookahead with chain-resolved pending decisions: pass is
        // the 0-delta baseline; only actions with positive value win.
        if !actions
            .iter()
            .any(|a| matches!(a, Action::SelectOption { .. } | Action::MultiSelectOption { .. }))
        {
            let horizon = remaining_horizon(state.generation);
            let mut memo: Vec<(usize, u32, f64)> = Vec::new();
            let base = lookahead_value(state, player_id, 1.0, horizon, &mut memo);
            // Candidates to probe (skip pass variants); cap list length.
            let mut probe_list: Vec<usize> = Vec::new();
            let mut seen_cards: Vec<u32> = Vec::new();
            for (i, action) in actions.iter().enumerate() {
                match action {
                    Action::Pass | Action::PassSecondAction | Action::SellPatents { .. } => {
                        continue;
                    }
                    // Payment variants of the same card share one probe:
                    // the engine resolves exact payment inside each, and
                    // their value deltas are near-identical.
                    Action::PlayCard { card_id, .. } => {
                        if seen_cards.contains(card_id) {
                            continue;
                        }
                        seen_cards.push(*card_id);
                        probe_list.push(i);
                    }
                    _ => probe_list.push(i),
                }
            }
            if probe_list.len() > PROBE_CAP {
                probe_list.sort_by_key(|&i| std::cmp::Reverse(score(state, player_id, &actions[i])));
                probe_list.truncate(PROBE_CAP);
            }
            let mut best_delta = PASS_PENALTY; // passing scores PASS_PENALTY
            let mut ties: Vec<usize> = Vec::new();
            // 2-ply: keep the three strongest first-ply candidates by
            // 1-ply value, then re-score them after the opponent's best
            // single reply (their strongest action by the same model).
            let mut scored: Vec<(f64, usize)> = Vec::new();
            for &i in &probe_list {
                let action = &actions[i];
                let mut probe = state.clone();
                if apply_action_mut(&mut probe, player_id, action).is_err() {
                    continue;
                }
                // Resolve queued pending decisions greedily.
                chain_resolve(&mut probe, player_id);
                let v = lookahead_value(&probe, player_id, 1.0, horizon, &mut memo) - base;
                scored.push((v, i));
            }
            scored.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            let two_ply: Vec<(f64, usize)> = scored
                .iter()
                .take(3)
                .map(|&(v, i)| {
                    let mut probe = state.clone();
                    if apply_action_mut(&mut probe, player_id, &actions[i]).is_err() {
                        return (v, i);
                    }
                    chain_resolve(&mut probe, player_id);
                    // Opponent's best reply, from their seat.
                    let opp = 1 - player_id;
                    let opp_actions = legal_actions(&probe, opp, 0);
                    let opp_base = lookahead_value(&probe, opp, 1.0, horizon, &mut memo);
                    let mut opp_best_v = 0.0f64;
                    let mut checked = 0usize;
                    for oa in opp_actions.iter() {
                        if matches!(
                            oa,
                            Action::Pass | Action::PassSecondAction | Action::SellPatents { .. }
                        ) {
                            continue;
                        }
                        if checked >= 12 {
                            break;
                        }
                        checked += 1;
                        let mut p2 = probe.clone();
                        if apply_action_mut(&mut p2, opp, oa).is_err() {
                            continue;
                        }
                        chain_resolve(&mut p2, opp);
                        let dv =
                            lookahead_value(&p2, opp, 1.0, horizon, &mut memo) - opp_base;
                        if dv > opp_best_v {
                            opp_best_v = dv;
                        }
                    }
                    (v - opp_best_v * 0.5, i)
                })
                .collect();
            let two_ply_map: std::collections::HashMap<usize, f64> = two_ply
                .into_iter()
                .map(|(v, i)| (i, v))
                .collect();
            for &i in &probe_list {
                let action = &actions[i];
                let mut probe = state.clone();
                if apply_action_mut(&mut probe, player_id, action).is_err() {
                    continue;
                }
                // Resolve queued pending decisions greedily.
                chain_resolve(&mut probe, player_id);
                let v = match two_ply_map.get(&i) {
                    Some(&tv) => tv,
                    None => lookahead_value(&probe, player_id, 1.0, horizon, &mut memo) - base,
                };
                if v > best_delta + 1e-9 {
                    best_delta = v;
                    ties.clear();
                    ties.push(i);
                } else if v > PASS_PENALTY + 1e-9 && (v - best_delta).abs() <= 1e-9 {
                    ties.push(i);
                }
            }
            if !ties.is_empty() {
                return actions[ties[self.rng.choose_index(ties.len())]].clone();
            }
            // Nothing beats passing in the lookahead.
            return Action::Pass;
        }
        // Greedy argmax with random tie-break (static fallback for
        // synthetic prompts not handled above).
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

/// Mid-game action scoring — the static fallback (synthetic prompts)
/// and the probe-ordering heuristic.
fn score(state: &GameState, player_id: usize, action: &Action) -> i64 {
    let player = state.player(player_id);
    let params = &state.global_params;
    match action {
        // The engine only enumerates milestones whose requirements are met.
        Action::ClaimMilestone { .. } => 12_000,
        Action::FundAward { .. } => 11_000,
        Action::FinalGreeneryPlacement => 10_000,
        // Free-ish TR: conversions use resources already owned.
        Action::ConvertPlants { .. } => 1_200,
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
            // Value model: VP + horizon-scaled effects vs. discounted
            // cost; junk plays (worth less than ~their liquidation
            // value) are skipped — cash flows to real actions instead.
            let tags: Vec<String> = card_data(*card_id)
                .and_then(|d| {
                    jarray(d, "tags")
                        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                })
                .unwrap_or_default();
            let cost = discounted_card_cost(card_cost_of(*card_id), player, &tags) as f64;
            let value = card_hold_value(*card_id, MID_HORIZON) - cost;
            if value < 6.0 {
                -5
            } else {
                200 + (value * 20.0) as i64
            }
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

fn card_cost_of(id: u32) -> i32 {
    card_data(id)
        .and_then(|d| jint(d, "cost"))
        .unwrap_or(0) as i32
}