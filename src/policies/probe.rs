//! PROBE policy (temporary, diagnostics only) — delegates every decision
//! to the `incumbent` module (identical play) and logs each prompt/choice
//! to stderr for a decision-kind census. NOT an experiment.

use tfm_engine_rs::actions::Action;
use tfm_engine_rs::state::GameState;

use crate::Policy;

pub struct TfmPolicy {
    inner: crate::policies::incumbent::TfmPolicy,
}

impl TfmPolicy {
    pub fn new(seed: u64, seat: usize) -> Self {
        Self {
            inner: crate::policies::incumbent::TfmPolicy::new(seed, seat),
        }
    }
}

impl Policy for TfmPolicy {
    fn description(&self) -> String {
        "probe: incumbent clone with stderr logging".to_string()
    }

    fn generate_action(
        &mut self,
        state: &mut GameState,
        player_id: usize,
        actions: &[Action],
    ) -> Action {
        let picked = self.inner.generate_action(state, player_id, actions);
        let kind = match &picked {
            Action::CompletePlayerDecision { decision, .. } => format!("dec:{decision}"),
            Action::SelectOption { kind, .. } => format!("sel:{kind}"),
            Action::MultiSelectOption { kind, .. } => format!("msel:{kind}"),
            Action::PerformCardAction { card_id, .. } => {
                format!("cardaction:{}", tfm_engine_rs::data::name_of(*card_id))
            }
            Action::PerformCorporationAction { .. } => "corpaction".to_string(),
            Action::StandardProject { name, .. } => format!("sp:{name:?}"),
            Action::PlayCard { .. } => "playcard".to_string(),
            Action::SellPatents { .. } => "sell".to_string(),
            other => format!("other:{}", other.label()),
        };
        eprintln!("PROBE\tseat={player_id}\t{kind}");
        picked
    }
}
