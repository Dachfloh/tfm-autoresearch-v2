# tfm-autoresearch — Terraforming Mars policy autoresearch loop

You are an AI agent searching for the optimal policy for the board game terraforming mars.

## Situation

`../tfm-engine/` (the sibling checkout) is a **frozen Rust game-rules engine** — a
library crate this repo consumes at build time (`Cargo.toml` path dependency); it is
never modified. It plays the supported 2-player simulator game and always enumerates
the complete list of legal actions.

A **policy** is a Rust type in this crate implementing the one schema
(`src/lib.rs`):

```rust
fn generate_action(&mut self, state: &mut GameState, player_id: usize, actions: &[Action]) -> Action
```

plus `fn description(&self) -> String` (one line, used in commit messages and logs).
The engine hands the policy the game state and the full legal-action list; the policy
returns one of them. **What happens inside the policy is of no concern to the
engine** — any logic, any data structures, maximum freedom. Policies run at native
Rust speed (the whole loop is one compiled binary; no interpreter in the path).

Named policies are resolved per game through the registry in `src/policies/mod.rs`:

- `incumbent` (`src/policies/incumbent.rs`) — the current champion
- `candidate` (`src/policies/candidate.rs`) — the experiment
- `random` (`src/policies/random.rs`) — the **frozen baseline** (uniform random
  legal action; never edit this file)

Incumbent and candidate both start as copies of the random baseline.

**Rules reference:** the official rulebook is available as markdown in
`TMRULESFINAL.md` (converted from the PDF). Read it to understand the game.
When the rulebook and the engine disagree, the **engine is authoritative** —
it plays a fixed variant (2 players, Prelude ON, Corporate Era ON, drafting
ON, Colonies OFF, Tharsis board) and deliberately replicates some quirky
behaviors (`../tfm-engine/docs/python-engine-bugs.md`).

## Setup (once)

- Build (from this directory): `cargo build --release` → `target/release/tfm_eval`.
- Frozen parts: `src/lib.rs` (schema + bridge), `src/bin/tfm_eval.rs` (harness),
  `Cargo.toml` / `.cargo/` (packages/build flags), `../tfm-engine/` (engine, rules,
  tests, goldens).
- Editable surface: `src/policies/**` — `candidate.rs` always, extra helper modules
  and registry names as needed (`incumbent` and `candidate` must keep resolving).
- This directory is a **fresh git repo**; `results.tsv` is gitignored. Every
  experiment is committed **before** it is evaluated; a DISCARD is then reverted
  (`git revert`), a KEEP is promoted and committed. The `results.tsv` log stays
  untracked so that it never dirties the tree for those commits/reverts.

## Run setup (at the start of every experiment run)

1. **Read user ideas:** if `user-ideas.md` was changed by the user, read it —
   the user's ideas take priority in this run's experiment planning.
2. **Create the run branch** — always *before* running and logging the
   baseline:
   ```bash
   git checkout -b autoresearch/<date>
   ```
   `<date>` is the current date as lowercase 3-letter month + day without a
   leading zero — `nov2`, `nov10`, `jan9`. Create the branch from the current
   HEAD (the previous run's branch tip, or `main` on the first run) so the
   champion lineage continues; branches are never merged back. If a branch with
   today's name already exists, append `-2`, `-3`, …
3. **Commit the user ideas, if changed**, as the FIRST commit of the new
   branch:
   ```bash
   git add user-ideas.md
   git commit -m "user ideas <date>"
   ```
   If `user-ideas.md` is unchanged, skip this commit.
4. **Initialize log:** if results.tsv is missing or is missing a header, create/initialize
   it with: date	commit	status	winrate	avg_gen	avg_vp	avg_sps	avg_cards	description
5. **Run and log the baseline** (see Baseline) to verify the setup before any
   experiments.

## Evaluation

```bash
./target/release/tfm_eval --policy-a candidate --policy-b incumbent
```

- Plays **10000 games**: seeds 1–5000 in *both* seat directions, pooled (the engine's
  seat 0 has a structural advantage, so each seed is played with the candidate in
  seat 0 and in seat 1).
- Prints winrates, draws, per-direction winrates, average generation, average VP,
  VP margin, and move counts.
- Fixed decision rule: **keep iff candidate winrate > 50%** over all 10000 games.

## Baseline

Run the frozen random policy **against itself** — this happens at the START of
every run, right after creating the run branch:

```bash
./target/release/tfm_eval --policy-a random --policy-b random
```

Reference numbers (this machine, 10000 games): winrate ≈ 0.4996 for both sides,
draws ≈ 0.1%, average generation ≈ 17.1, average VP ≈ 74.5 for both sides,
VP margin exactly 0.000, identical move counts. Any deviation from symmetric
results means the setup (engine build, harness) is broken — fix before
experimenting.

Log the baseline as the first `results.tsv` row of the run (it is **not** an
experiment: no commit, no revert). `results.tsv` columns: date, commit,
status, winrate, avg_gen, avg_vp, avg_sps, avg_cards, description — the stats
are for the **new policy** only (harness output side A; for the baseline row
that is `random`):

```bash
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%F)" \
  "$(git rev-parse --short HEAD)" "BASELINE" "<winrate>" "<avg generation>" \
  "<avg VP A>" "<avg SPs A>" "<avg cards A>" \
  "baseline: random vs random" >> results.tsv
```

## Experiment loop (per experiment)

1. Start from the current champion:
   `cp src/policies/incumbent.rs src/policies/candidate.rs`
2. Edit `src/policies/candidate.rs` — one idea per experiment; update `description`.
   Keep the frozen `TfmPolicy` shape: `pub struct TfmPolicy` with
   `pub fn new(seed: u64, seat: usize) -> Self` — that is what makes promotion by
   `cp` work (`seed` = game seed, `seat` = 0/1; ignore them if unused).
3. **Commit the experiment BEFORE evaluating it** — the evaluation runs on a
   clean tree, and this is the commit hash you log later:
   ```bash
   git add -A
   git commit -m "exp: <short description>"
   ```
   `results.tsv` is untracked precisely so that logging never dirties the tree
   — commits and reverts below stay clean.
4. Run the experiment **under the bash `time` wrapper** (build + evaluation):
   ```bash
   time bash -c 'cargo build --release && ./target/release/tfm_eval --policy-a candidate --policy-b incumbent'
   ```
   **2-minute limit:** if `real` exceeds 2:00, the experiment is void → treat as
   DISCARD.
5. Verdict:
   - candidate winrate > 50% → **KEEP** — promote the candidate and commit the
     promotion:
     ```bash
     cp src/policies/candidate.rs src/policies/incumbent.rs
     git add -A
     git commit -m "promote: <short description> (winrate <W>)"
     ```
   - otherwise → **DISCARD** — revert the experiment commit (the incumbent is
     untouched and the tree returns to the champion state):
     ```bash
     git revert --no-edit HEAD
     ```
6. Log the experiment in the **untracked** `results.tsv` (same column schema
   as the baseline row: date, commit, status, winrate, avg_gen, avg_vp,
   avg_sps, avg_cards, description — the stats are for the **new policy**
   only, i.e. harness output side A = the candidate). The commit is the
   *experiment* commit from step 3 — not the promotion/revert commit made
   afterwards:
   ```bash
   printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%F)" \
     "<experiment commit hash>" "<KEEP|DISCARD>" "<winrate>" "<avg generation>" \
     "<avg VP A>" "<avg SPs A>" "<avg cards A>" "<short description>" >> results.tsv
   ```

## Hard rules

- **Never modify**: `../tfm-engine/` (engine, rules, tests, goldens), `src/lib.rs`,
  `src/bin/tfm_eval.rs`, `Cargo.toml`, `.cargo/`, `src/policies/random.rs` (the frozen
  baseline), `TMRULESFINAL.md` (the rules reference), `user-ideas.md` (the user's
  input file — read-only for the agent; commit it, never edit it), or any
  packages/tooling. The only files you may change are `src/policies/candidate.rs`,
  helper modules registered in `src/policies/mod.rs` (plus, on KEEP, the `cp` into
  `incumbent.rs`).
- **No new dependencies** — randomness comes from the engine's
  `tfm_engine_rs::rng::PythonRng`; anything else you need, write in the policy.
- Every experiment is timed with the bash `time` wrapper and **limited to 2 minutes**
  wall clock; over the limit = void.
- Always evaluate with the full **10000 games**; the keep threshold is strictly > 50%.
- `results.tsv` is never committed — it is appended after commits/reverts,
  so it must never show up as a tracked modification.
- **Do not check sibling branches:** Do not cheat by checking the results or commit histories
  of other autoresearch branches, unless explicitly told to do so. You are an independent
  researcher.


## Never Stop

Do not stop until you are interrupted. The user might be away from the computer or asleep
so DO NOT ask for permission clarification etc. Continue until you are stopped.
