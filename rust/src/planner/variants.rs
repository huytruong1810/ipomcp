//! The domains with other sensor numbers or start cells, for programs under development, and problem files that name them. States, actions,
//! observations, rewards, horizon and discount are the study's, but for the larger squares of `uav-gN`. The reasons for the numbers stand in
//! VARIANTS.md beside the made problems.

use std::path::Path;
use std::rc::Rc;

use serde_json::{Map, Value as J};

use crate::domains::{pe_goals, Joint, Native, PursuitEvasion, Pose, RunnerChaser, Tiger, Uav, Wumpus, WumpusState};
use crate::physics::{make_physics, Physics, Tables};
use crate::pyval::{s, V};
use crate::run::Problem;

/// The physics of a problem file: a variant of this list, or a domain of the study.
pub fn physics(name: &str) -> Result<Rc<dyn Physics>, String> {
    let tiger = |growl, creak| tables(Tiger { growl: [growl, growl], creak, ..Tiger::joint(40.0) }, name);
    let uav = |start, uav_accuracy, target_accuracy| tables(Uav { start, uav_accuracy, target_accuracy, ..Uav::default() }, name);
    let chase = |layout, runner, chaser| tables(RunnerChaser { start: (runner, chaser), ..RunnerChaser::new(layout).unwrap() }, name);
    Ok(match name {
        "tiger-joint-v1" => tiger(0.80, 0.90),
        "tiger-joint-v2" => tiger(0.90, 0.90),
        "tiger-joint-v3" => tiger(0.85, 0.80),
        "tiger-joint-v4" => tiger(0.75, 0.85),
        "uav-v1" => uav((2, 0), 0.75, 0.65),
        "uav-v2" => uav((2, 0), 0.85, 0.55),
        "uav-v3" => uav((2, 1), 0.80, 0.60),
        "uav-v4" => uav((1, 0), 0.80, 0.60),
        "wumpus3-v1" => tables(WumpusFrom { start: (1, 0) }, name),
        "wumpus3-v2" => tables(WumpusFrom { start: (1, 1) }, name),
        "rc-cap4-v1" => chase("cap4", 13, 2),
        "rc-cap4-v2" => chase("cap4", 14, 3),
        "rc-cap7-v1" => chase("cap7", 44, 4),
        "rc-cap7-v2" => chase("cap7", 46, 4),
        "rc-cap7-v3" => chase("cap7", 45, 3),
        "rc-cap7-v4" => chase("cap7", 45, 5),
        "rc-cap7-v5" => chase("cap7", 44, 3),
        "rc-cap7-v6" => chase("cap7", 44, 5),
        "rc-cap7-v7" => chase("cap7", 46, 3),
        "rc-cap7-v8" => chase("cap7", 46, 5),
        _ => {
            // uav-g3, uav-g4 ...: the UAV game on a square of this side.
            if let Some(side) = name.strip_prefix("uav-g") {
                let side = side.parse().ok().filter(|side| (3..=9).contains(side)).ok_or_else(|| format!("unknown side {name:?}"))?;
                return Ok(tables(Uav { rows: side, cols: side, start: (side - 1, 0), uav_accuracy: 0.80, target_accuracy: 0.65, ..Uav::default() }, name));
            }
            // pe-r2-v1 ... pe-r59-v2: the study's six starts of the runner, another start of the chaser.
            let Some((runner, variant)) = name.strip_prefix("pe-r").and_then(|x| x.split_once("-v")) else { return make_physics(name) };
            let chaser = match variant {
                "1" => 27,
                "2" => 28,
                _ => return Err(format!("unknown variant {name:?}")),
            };
            let made = runner.parse().ok().and_then(|r| PursuitEvasion::new(r, 26)).ok_or_else(|| format!("unknown start {name:?}"))?;
            let goals = pe_goals(made.runner_start).to_vec();
            tables(PursuitEvasion { chaser_start: chaser, goals, ..made }, name)
        }
    })
}

fn tables<D: Native + 'static>(domain: D, name: &str) -> Rc<dyn Physics> {
    Rc::new(Tables::new(domain, name))
}

/// The 3 x 3 Wumpus world with one pit, the human starting at another cell than the corner (0, 0).
struct WumpusFrom {
    start: (i8, i8),
}

const WORLD: Wumpus = Wumpus { width: 3, height: 3, n_pits: 1 };

impl Native for WumpusFrom {
    type S = WumpusState;
    fn identity(&self) -> (&'static str, &'static str, V) {
        let (module, class, attributes) = WORLD.identity();
        let start = (s("human_start"), V::Seq(vec![V::Int(self.start.0 as i64), V::Int(self.start.1 as i64)]));
        let V::Dict(mut attributes) = attributes else { unreachable!() };
        attributes.push(start);
        (module, class, V::Dict(attributes))
    }
    /// As `Wumpus::initial`, uniform over the other cells for the Wumpus (any direction), the gold and the pit.
    fn initial(&self) -> Vec<(WumpusState, f64)> {
        let cells: Vec<(i8, i8)> = (0..3).flat_map(|x| (0..3).map(move |y| (x, y))).collect();
        let shift = |c: (i8, i8)| cells.iter().copied().filter(|&c| c != self.start).nth(cells.iter().filter(|&&c| c != (0, 0)).position(|&x| x == c).unwrap()).unwrap();
        let mut out = WORLD.initial();
        for (state, _) in &mut out {
            state.human = Pose { x: self.start.0, y: self.start.1, ..state.human };
            let cell = shift((state.wumpus.x, state.wumpus.y));
            state.wumpus = Pose { x: cell.0, y: cell.1, ..state.wumpus };
            state.gold = shift(state.gold);
            state.pits = state.pits.iter().map(|&c| shift(c)).collect();
        }
        out
    }
    fn actions(&self, agent: usize) -> &'static [&'static str] {
        WORLD.actions(agent)
    }
    fn transition(&self, state: &WumpusState, joint: Joint) -> Vec<(WumpusState, f64)> {
        WORLD.transition(state, joint)
    }
    fn observation(&self, following: &WumpusState, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        WORLD.observation(following, joint, agent)
    }
    fn reward(&self, state: &WumpusState, joint: Joint, following: &WumpusState, agent: usize) -> f64 {
        WORLD.reward(state, joint, following, agent)
    }
    fn terminal(&self, state: &WumpusState) -> bool {
        WORLD.terminal(state)
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        WORLD.reward_bounds(agent)
    }
    fn all_observations(&self, agent: usize) -> Vec<V> {
        WORLD.all_observations(agent)
    }
    fn value(&self, state: &WumpusState) -> V {
        WORLD.value(state)
    }
}

/// `Problem::load` for the names of this list.
pub fn load(path: &Path) -> Result<Problem, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: Map<String, J> = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let field = |key: &str| json.get(key).ok_or_else(|| format!("{}: no {key}", path.display()));
    let physics = physics(field("domain")?.as_str().ok_or("a name of a domain")?)?;
    let mut history = Vec::new();
    for step in field("history")?.as_array().ok_or("a history")? {
        let name = step[0].as_str().ok_or("an action")?;
        let a = physics.action_index(0, name).ok_or_else(|| format!("unknown action {name:?}"))?;
        history.push((a, physics.obs_id(&V::from_json(&step[1]))));
    }
    let number = |key: &str| field(key)?.as_u64().map(|x| x as usize).ok_or_else(|| format!("{}: {key}", path.display()));
    let q = json.get("q").and_then(J::as_object).map(|q| q.iter().map(|(a, x)| (a.clone(), x.as_f64().unwrap())).collect());
    Ok(Problem { level: number("level")?, horizon: number("horizon")?, physics, q, history, json })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing lies on the human's start cell, and every other place is as likely as in the study's world.
    #[test]
    fn another_start_cell_is_free() {
        for start in [(1, 0), (1, 1)] {
            let states = WumpusFrom { start }.initial();
            let mut places = [[0; 9]; 3];
            for (state, p) in &states {
                assert_eq!(*p, 1.0 / 2048.0);
                assert_eq!((state.human.x, state.human.y), start);
                assert_eq!(state.pits.len(), 1);
                for (count, cell) in places.iter_mut().zip([(state.wumpus.x, state.wumpus.y), state.gold, state.pits[0]]) {
                    count[(cell.0 * 3 + cell.1) as usize] += 1;
                }
            }
            for count in places {
                assert!((0..9).all(|c| count[c] == if (c / 3, c % 3) == (start.0 as usize, start.1 as usize) { 0 } else { 256 }), "{count:?}");
            }
        }
    }
}
