//! `tfm_eval` — the evaluation harness. FROZEN — do not modify.
//!
//! Plays two named policies against each other with the tfm-engine
//! rules engine and reports win rates and game statistics.
//!
//! Usage:
//!   tfm_eval --policy-a <name> --policy-b <name> [--games N]
//!
//! With the default N=10000, seeds 1..=5000 are each played in BOTH seat
//! directions (policy A in seat 0, then policy A in seat 1) and the
//! results are pooled. The double direction cancels the engine's seat-0
//! advantage (~55% between identical policies) and pairs every seed
//! across directions.
//!
//! Decision rule (fixed): policy A is kept iff its pooled winrate over
//! all N games is strictly greater than 0.50.

use rayon::prelude::*;
use tfm_engine_rs::actions::Action;
use tfm_engine_rs::game_loop::run_game_observed;
use tfm_engine_rs::observer::GameObserver;
use tfm_engine_rs::outcome::{game_outcome, player_total_vp};

use tfm_autoresearch::policies;
use tfm_autoresearch::PolicyBridge;

const MAX_GENERATIONS: Option<i32> = Some(50);

#[derive(Default, Clone, Copy)]
struct SeatCounts {
    cards: i64,
    sps: i64,
    passes: i64,
}

struct CountingObserver {
    counts: [SeatCounts; 2],
}

impl CountingObserver {
    fn new() -> Self {
        Self {
            counts: [SeatCounts::default(); 2],
        }
    }
}

impl GameObserver for CountingObserver {
    fn on_pick(&mut self, player_id: usize, action: &Action) {
        //   cards:  PlayCard / PerformCardAction
        //   sps:    StandardProject
        //   passes: Pass / PassSecondAction
        if player_id > 1 {
            return;
        }
        let seat = &mut self.counts[player_id];
        match action {
            Action::PlayCard { .. } | Action::PerformCardAction { .. } => seat.cards += 1,
            Action::StandardProject { .. } => seat.sps += 1,
            Action::Pass | Action::PassSecondAction => seat.passes += 1,
            _ => {}
        }
    }
}

struct GameRecord {
    a_win: bool,
    b_win: bool,
    draw: bool,
    dir: u8, // 0: A sat in seat 0; 1: A sat in seat 1
    gens: i32,
    a_vp: i32,
    b_vp: i32,
    a_counts: SeatCounts,
    b_counts: SeatCounts,
}

fn play_game(name_a: &str, name_b: &str, seed: u64, dir: u8) -> GameRecord {
    let (seat0_name, seat1_name, a_seat) = if dir == 0 {
        (name_a, name_b, 0usize)
    } else {
        (name_b, name_a, 1usize)
    };
    // Fresh agents per game (each game derives everything from its seed).
    let mut agent_seat0 = PolicyBridge::by_name(seat0_name, seed, 0);
    let mut agent_seat1 = PolicyBridge::by_name(seat1_name, seed, 1);
    let mut observer = CountingObserver::new();
    let state = run_game_observed(
        &mut agent_seat0,
        &mut agent_seat1,
        seed,
        MAX_GENERATIONS,
        &mut observer,
    );
    let winner = game_outcome(&state);
    let b_seat = 1 - a_seat;
    GameRecord {
        a_win: winner == Some(a_seat),
        b_win: winner == Some(b_seat),
        draw: winner.is_none(),
        dir,
        gens: state.generation,
        a_vp: player_total_vp(&state, a_seat),
        b_vp: player_total_vp(&state, b_seat),
        a_counts: observer.counts[a_seat],
        b_counts: observer.counts[b_seat],
    }
}

fn avg(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let Some(name_a) = flag("--policy-a") else {
        eprintln!("usage: tfm_eval --policy-a <name> --policy-b <name> [--games N]");
        std::process::exit(2);
    };
    let Some(name_b) = flag("--policy-b") else {
        eprintln!("--policy-b missing");
        std::process::exit(2);
    };
    let games: usize = flag("--games")
        .unwrap_or_else(|| "10000".to_string())
        .parse()
        .expect("--games must be an integer");
    let per_direction = games / 2;
    if per_direction < 1 {
        eprintln!("--games must be at least 2");
        std::process::exit(2);
    }

    // (seed, dir) task list: every seed in both seat directions.
    let tasks: Vec<(u64, u8)> = (1..=per_direction as u64)
        .flat_map(|seed| [(seed, 0u8), (seed, 1u8)])
        .collect();

    let records: Vec<GameRecord> = tasks
        .par_iter()
        .map(|&(seed, dir)| play_game(&name_a, &name_b, seed, dir))
        .collect();

    let n = records.len();
    let a_wins = records.iter().filter(|r| r.a_win).count();
    let b_wins = records.iter().filter(|r| r.b_win).count();
    let draws = records.iter().filter(|r| r.draw).count();
    let winrate_a = a_wins as f64 / n as f64;

    let dir_winrate = |dir: u8| -> f64 {
        let sub: Vec<&GameRecord> = records.iter().filter(|r| r.dir == dir).collect();
        sub.iter().filter(|r| r.a_win).count() as f64 / sub.len() as f64
    };

    let a_vps: Vec<f64> = records.iter().map(|r| r.a_vp as f64).collect();
    let b_vps: Vec<f64> = records.iter().map(|r| r.b_vp as f64).collect();

    println!("policy A  : {name_a} ({})", policies::describe(&name_a));
    println!("policy B  : {name_b} ({})", policies::describe(&name_b));
    println!("games     : {n} (seeds 1..{per_direction}, both seat directions pooled)");
    println!();
    println!("A wins : {a_wins:5}  (winrate {winrate_a:.5})");
    println!("B wins : {b_wins:5}  (winrate {:.5})", b_wins as f64 / n as f64);
    println!("draws  : {draws:5}");
    println!();
    println!("A winrate as seat 0 : {:.5}", dir_winrate(0));
    println!("A winrate as seat 1 : {:.5}", dir_winrate(1));
    println!();
    println!("avg generation   : {:.3}", avg(&records.iter().map(|r| r.gens as f64).collect::<Vec<_>>()));
    println!("avg VP A        : {:.3}", avg(&a_vps));
    println!("avg VP B        : {:.3}", avg(&b_vps));
    println!("avg VP margin A-B: {:+.3}", avg(&a_vps) - avg(&b_vps));
    println!();

    let counts_line = |c: &SeatCounts| -> String {
        format!(
            "cards {:7.2}   sps {:6.2}   passes {:6.2}",
            c.cards as f64,
            c.sps as f64,
            c.passes as f64
        )
    };
    let a_avg = SeatCounts {
        cards: records.iter().map(|r| r.a_counts.cards).sum::<i64>() / n as i64,
        sps: records.iter().map(|r| r.a_counts.sps).sum::<i64>() / n as i64,
        passes: records.iter().map(|r| r.a_counts.passes).sum::<i64>() / n as i64,
    };
    let b_avg = SeatCounts {
        cards: records.iter().map(|r| r.b_counts.cards).sum::<i64>() / n as i64,
        sps: records.iter().map(|r| r.b_counts.sps).sum::<i64>() / n as i64,
        passes: records.iter().map(|r| r.b_counts.passes).sum::<i64>() / n as i64,
    };
    println!("avg moves per game:");
    println!("  A : {}", counts_line(&a_avg));
    println!("  B : {}", counts_line(&b_avg));
    println!();

    let verdict = if winrate_a > 0.5 { "KEEP" } else { "DISCARD" };
    println!(
        "VERDICT: A winrate {winrate_a:.5} vs threshold 0.50000 -> {verdict}"
    );
}