//! CANDIDATE policy — greedy priority + terraform guards + opening scorer
//! + draft scoring.
//!
//! Experiment 4 (v2): score the research-draft prompts (champion left
//! them random). Each draft round picks the highest-value offered card;
//! worthwhile drafted cards are bought in one multi-select (3 MC each,
//! same value-minus-price rule as opening keeps). The purchase prompt
//! is a loop-with-sentinel: send new worthwhile indices once, then
//! terminate with the empty multi-select (tracked in policy state).
//! Mid-game behavior unchanged from the incumbent.

use tfm_engine_rs::actions::{Action, SpName};
use tfm_engine_rs::agents::{opening_choices, prelude_upfront_mc, PAIRS};
use tfm_engine_rs::data::{card_data, corporation_data, jint, jarray, jobj, jstr, prelude_data};
use tfm_engine_rs::payment::discounted_card_cost;
use tfm_engine_rs::rng::PythonRng;
use tfm_engine_rs::state::{GameState, MAX_OCEANS, MAX_OXYGEN, MAX_TEMPERATURE};

use crate::Policy;

pub struct TfmPolicy {
    rng: PythonRng,
    /// Indices already sent into the current research-purchase loop
    /// (mirrors the engine's accumulated set; reset when it ends).
    purchase_sent: Vec<usize>,
}

impl TfmPolicy {
    pub fn new(seed: u64, seat: usize) -> Self {
        // Distinct stream per seat, so both seats can run this policy
        // in the same game without producing identical choices.
        Self {
            rng: PythonRng::new(seed ^ (seat as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            purchase_sent: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------
// MC-equivalent value model (1 VP ~= 5 MC).
// ---------------------------------------------------------------------

/// Generations of production income the opening stage can expect.
const HORIZON: f64 = 15.0;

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
        "microbes" | "animals" => 1.5,
        "science" => 2.0,
        _ => 1.0,
    }
}

/// Score a single card/corp/prelude effect dict.
fn effect_value_of(ty: &str, amt: f64, res: &str) -> f64 {
    match ty {
        "prod" => HORIZON * prod_unit_value(res),
        "any_prod" => 20.0,
        "gain_resource" => amt * gain_value(res),
        "place_ocean" => 20.0,
        "raise_temperature" | "raise_oxygen" => 14.0,
        "place_greenery" => 20.0,
        "place_city" => 12.0,
        "place_capital" | "place_tile" => 14.0,
        "draw_cards" => 3.2 * amt,
        "gain_tr" => 20.0 * amt,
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
    ($data:expr, $key:expr) => {{
        let mut s = 0.0f64;
        if let Some(effs) = jarray($data, $key) {
            for e in effs {
                let ty = jstr(e, "type").unwrap_or("");
                let amt = jint(e, "amount").unwrap_or(0) as f64;
                let res = jstr(e, "resource").unwrap_or("");
                s += effect_value_of(ty, amt, res);
            }
        }
        s
    }};
}

/// How much holding this card is worth (MC-equivalents), before any
/// price. Used for opening keeps and draft picks/purchases.
fn card_hold_value(card_id: u32) -> f64 {
    let Some(d) = card_data(card_id) else { return 0.0 };
    let mut v = jint(d, "vp").unwrap_or(0) as f64 * 15.0;
    v += eff_sum!(d, "immediate_effects");
    if jstr(d, "type") == Some("active") {
        v += 6.0;
    }
    if let Some(acts) = jarray(d, "card_actions") {
        v += acts.len() as f64 * 3.0;
    }
    v
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "greedy + terraform guards + opening scorer + draft scoring (value model)".to_string()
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
                            let mut best_v = card_hold_value(offer.card_ids[*index]);
                            for i in 0..offer.card_ids.len() {
                                let v = card_hold_value(offer.card_ids[i]);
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
        // Research purchase (loop-with-sentinel): send the worthwhile
        // cards not yet sent, then terminate with the empty multi-select.
        for action in actions {
            if let Action::MultiSelectOption { kind, .. } = action {
                if kind == "research_purchase" {
                    if let Some(offer) = state.current_offer.as_ref() {
                        let new_indices: Vec<usize> = (0..offer.card_ids.len())
                            .filter(|&i| {
                                card_hold_value(offer.card_ids[i]) - 3.0 > 0.0
                                    && !self.purchase_sent.contains(&i)
                            })
                            .collect();
                        if !new_indices.is_empty() {
                            self.purchase_sent.extend_from_slice(&new_indices);
                            return Action::MultiSelectOption {
                                kind: kind.clone(),
                                indices: new_indices,
                            };
                        }
                    }
                    // Nothing left to buy: terminate the loop (and reset
                    // the tracker for the next generation's draft).
                    self.purchase_sent.clear();
                    return Action::MultiSelectOption {
                        kind: kind.clone(),
                        indices: Vec::new(),
                    };
                }
            }
        }
        // Greedy argmax with random tie-break (mid-game: unchanged from
        // the incumbent).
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
            s += eff_sum!(d, "effects");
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
            s += eff_sum!(d, "immediate_effects");
            pre_upfront.push(prelude_upfront_mc(pid));
            pre_score.push(s);
        }
        // Cards: value of holding each (kept at a flat 3 MC).
        let card_delta: Vec<f64> = offer
            .card_ids
            .iter()
            .map(|&id| card_hold_value(id) - 3.0)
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

/// Mid-game action scoring — unchanged from the incumbent.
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
            let vp = card_data(*card_id)
                .and_then(|d| jint(d, "vp"))
                .unwrap_or(0) as i64;
            let tags: Vec<String> = card_data(*card_id)
                .and_then(|d| {
                    jarray(d, "tags")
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