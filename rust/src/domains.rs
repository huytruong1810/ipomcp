//! The five domains as kernels on their natural states, exactly as `src/ipomdp/domains/` writes them. Agent 0 is "i", agent 1 is "j";
//! an action is an index into the agent's action list. `physics::Tables` turns these into integer tables.

use crate::pyval::{s, V};

pub type Joint = [usize; 2];

pub trait Native {
    type S: Clone + Eq + std::hash::Hash;
    /// `[module, qualname, stable_value(vars(physics))]` before encoding: (module, qualname, attributes).
    fn identity(&self) -> (&'static str, &'static str, V);
    fn actions(&self, agent: usize) -> &'static [&'static str];
    fn initial(&self) -> Vec<(Self::S, f64)>;
    fn transition(&self, state: &Self::S, joint: Joint) -> Vec<(Self::S, f64)>;
    fn observation(&self, following: &Self::S, joint: Joint, agent: usize) -> Vec<(V, f64)>;
    fn reward(&self, state: &Self::S, joint: Joint, following: &Self::S, agent: usize) -> f64;
    fn terminal(&self, state: &Self::S) -> bool;
    fn reward_bounds(&self, agent: usize) -> (f64, f64);
    fn all_observations(&self, agent: usize) -> Vec<V>;
    fn value(&self, state: &Self::S) -> V;
}

fn seq(items: Vec<V>) -> V {
    V::Seq(items)
}

fn dict(items: Vec<(&str, V)>) -> V {
    V::Dict(items.into_iter().map(|(k, v)| (s(k), v)).collect())
}

// ---------------------------------------------------------------- tiger

pub const TIGER_ACTIONS: &[&str] = &["L", "OL", "OR"];
const GROWLS: [&str; 2] = ["GL", "GR"];
const CREAKS: [&str; 3] = ["CL", "CR", "S"];

/// `JointTigerModel(together_safe=40.0)`: states 0 = "TL", 1 = "TR".
pub struct Tiger {
    pub growl: [f64; 2],
    pub creak: f64,
    pub together_safe: f64,
    pub solo_penalty: f64,
}

impl Tiger {
    pub fn joint(together_safe: f64) -> Self {
        Tiger { growl: [0.85, 0.85], creak: 0.9, together_safe, solo_penalty: 0.0 }
    }
    fn tiger_obs(g: usize, c: usize) -> V {
        seq(vec![s(GROWLS[g]), s(CREAKS[c])])
    }
}

impl Native for Tiger {
    type S = u8;
    fn identity(&self) -> (&'static str, &'static str, V) {
        let attrs = dict(vec![
            ("growl_acc", dict(vec![("i", V::Float(self.growl[0])), ("j", V::Float(self.growl[1]))])),
            ("creak_acc", V::Float(self.creak)),
            ("together_safe", V::Float(self.together_safe)),
            ("solo_penalty", V::Float(self.solo_penalty)),
        ]);
        ("ipomdp.domains.tiger", "JointTigerModel", attrs)
    }
    fn actions(&self, _agent: usize) -> &'static [&'static str] {
        TIGER_ACTIONS
    }
    fn initial(&self) -> Vec<(u8, f64)> {
        vec![(0, 0.5), (1, 0.5)]
    }
    fn transition(&self, state: &u8, joint: Joint) -> Vec<(u8, f64)> {
        if joint.iter().any(|&a| a != 0) { vec![(0, 0.5), (1, 0.5)] } else { vec![(*state, 1.0)] }
    }
    fn observation(&self, following: &u8, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let (own, other) = (joint[agent], joint[1 - agent]);
        let mut law = Vec::new();
        if own != 0 {
            for g in 0..2 {
                for c in 0..3 {
                    law.push((Tiger::tiger_obs(g, c), 1.0 / 6.0));
                }
            }
            return law;
        }
        let growl = self.growl[agent];
        let true_growl = *following as usize;
        // _TRUE_CREAK: listen -> S, open left -> CL, open right -> CR
        let true_creak = [2, 0, 1][other];
        for g in 0..2 {
            for c in 0..3 {
                let p_growl = if g == true_growl { growl } else { 1.0 - growl };
                let p_creak = if c == true_creak { self.creak } else { (1.0 - self.creak) / 2.0 };
                if p_growl * p_creak > 0.0 {
                    law.push((Tiger::tiger_obs(g, c), p_growl * p_creak));
                }
            }
        }
        law
    }
    fn reward(&self, state: &u8, joint: Joint, _following: &u8, agent: usize) -> f64 {
        let (action, other) = (joint[agent], joint[1 - agent]);
        if action == 0 {
            return -1.0;
        }
        let tiger_door = if *state == 0 { 1 } else { 2 };
        let mut reward = if action == tiger_door { -100.0 } else { 10.0 };
        if action != tiger_door && other == action {
            reward = self.together_safe;
        }
        if other == 0 { reward - self.solo_penalty } else { reward }
    }
    fn terminal(&self, _state: &u8) -> bool {
        false
    }
    fn reward_bounds(&self, _agent: usize) -> (f64, f64) {
        let low = crate::num::min(-100.0 - self.solo_penalty, self.together_safe);
        (low, crate::num::max(10.0, self.together_safe))
    }
    fn all_observations(&self, _agent: usize) -> Vec<V> {
        (0..2).flat_map(|g| (0..3).map(move |c| Tiger::tiger_obs(g, c))).collect()
    }
    fn value(&self, state: &u8) -> V {
        s(["TL", "TR"][*state as usize])
    }
}

// ---------------------------------------------------------------- UAV

pub const UAV_ACTIONS: &[&str] = &["N", "S", "E", "W", "listen"];
const UAV_DELTAS: [(i64, i64); 5] = [(-1, 0), (1, 0), (0, 1), (0, -1), (0, 0)];

pub struct Uav {
    pub rows: i64,
    pub cols: i64,
    pub start: (i64, i64),
    pub uav_accuracy: f64,
    pub target_accuracy: f64,
    pub spot_reward: f64,
    pub step_cost: f64,
}

impl Default for Uav {
    fn default() -> Self {
        Uav { rows: 3, cols: 3, start: (2, 0), uav_accuracy: 0.8, target_accuracy: 0.6, spot_reward: 50.0, step_cost: 5.0 }
    }
}

type Cell = (i64, i64);

impl Uav {
    fn cells(&self) -> Vec<Cell> {
        (0..self.rows).flat_map(|r| (0..self.cols).map(move |c| (r, c))).collect()
    }
    fn mv(&self, cell: Cell, action: usize) -> Cell {
        let (dr, dc) = UAV_DELTAS[action];
        ((cell.0 + dr).max(0).min(self.rows - 1), (cell.1 + dc).max(0).min(self.cols - 1))
    }
    fn row_report(&self, true_row: i64, accuracy: Option<f64>) -> Vec<(i64, f64)> {
        match accuracy {
            None => (0..self.rows).map(|r| (r, 1.0 / self.rows as f64)).collect(),
            Some(acc) => {
                let wrong = (1.0 - acc) / (self.rows - 1) as f64;
                (0..self.rows).map(|r| (r, if r == true_row { acc } else { wrong })).filter(|&(_, p)| p > 0.0).collect()
            }
        }
    }
}

fn cell_v(c: Cell) -> V {
    seq(vec![V::Int(c.0), V::Int(c.1)])
}

impl Native for Uav {
    type S = (Cell, Cell);
    fn identity(&self) -> (&'static str, &'static str, V) {
        let attrs = dict(vec![
            ("rows", V::Int(self.rows)),
            ("cols", V::Int(self.cols)),
            ("uav_start", cell_v(self.start)),
            ("uav_accuracy", V::Float(self.uav_accuracy)),
            ("target_accuracy", V::Float(self.target_accuracy)),
            ("spot_reward", V::Float(self.spot_reward)),
            ("step_cost", V::Float(self.step_cost)),
        ]);
        ("ipomdp.domains.uav", "UAVModel", attrs)
    }
    fn actions(&self, _agent: usize) -> &'static [&'static str] {
        UAV_ACTIONS
    }
    fn initial(&self) -> Vec<(Self::S, f64)> {
        let targets: Vec<Cell> = self.cells().into_iter().filter(|&c| c != self.start).collect();
        let p = 1.0 / targets.len() as f64;
        targets.into_iter().map(|t| ((self.start, t), p)).collect()
    }
    fn transition(&self, state: &Self::S, joint: Joint) -> Vec<(Self::S, f64)> {
        vec![((self.mv(state.0, joint[0]), self.mv(state.1, joint[1])), 1.0)]
    }
    fn observation(&self, following: &Self::S, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let (uav, target) = *following;
        if agent == 0 {
            let acc = if joint[0] == 4 { Some(self.uav_accuracy) } else { None };
            return self.row_report(target.0, acc).into_iter().map(|(r, p)| (V::Int(r), p)).collect();
        }
        let acc = if joint[1] == 4 { Some(self.target_accuracy) } else { None };
        self.row_report(uav.0, acc).into_iter().map(|(r, p)| (seq(vec![cell_v(target), V::Int(r)]), p)).collect()
    }
    fn reward(&self, _state: &Self::S, _joint: Joint, following: &Self::S, agent: usize) -> f64 {
        let spotted = self.terminal(following);
        if agent == 0 {
            if spotted { self.spot_reward } else { -self.step_cost }
        } else if spotted {
            -self.spot_reward
        } else {
            0.0
        }
    }
    fn terminal(&self, state: &Self::S) -> bool {
        state.0 == state.1
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        use crate::num::{max, min};
        if agent == 0 {
            (min(-self.step_cost, self.spot_reward), max(-self.step_cost, self.spot_reward))
        } else {
            (-self.spot_reward, 0.0)
        }
    }
    fn all_observations(&self, agent: usize) -> Vec<V> {
        if agent == 0 {
            return (0..self.rows).map(V::Int).collect();
        }
        self.cells().into_iter().flat_map(|c| (0..self.rows).map(move |r| seq(vec![cell_v(c), V::Int(r)]))).collect()
    }
    fn value(&self, state: &Self::S) -> V {
        seq(vec![cell_v(state.0), cell_v(state.1)])
    }
}

// ---------------------------------------------------------------- Runner-Chaser

pub const GRID_ACTIONS: &[&str] = &["N", "S", "E", "W"];

/// `RunnerChaserModel(layout, runner_id="i", chaser_id="j")`: the runner is agent 0.
pub struct RunnerChaser {
    pub layout: &'static str,
    pub height: i64,
    pub width: i64,
    pub blocked: Vec<i64>,
    pub safe: Vec<i64>,
    pub start: (i64, i64),
}

impl RunnerChaser {
    pub fn new(layout: &str) -> Option<Self> {
        let (layout, height, width, blocked, safe, runner, chaser): (&'static str, i64, i64, &[i64], &[i64], i64, i64) = match layout {
            "cap3" => ("cap3", 3, 3, &[4], &[0, 5], 7, 1),
            "cap4" => ("cap4", 4, 4, &[5, 6, 9, 15], &[0, 7], 14, 2),
            "cap7" => (
                "cap7",
                7,
                7,
                &[8, 9, 10, 11, 12, 15, 16, 17, 18, 23, 24, 25, 27, 28, 30, 31, 32, 34, 35, 38, 41, 42, 43, 47, 48],
                &[0, 20],
                45,
                4,
            ),
            _ => return None,
        };
        Some(RunnerChaser { layout, height, width, blocked: blocked.to_vec(), safe: safe.to_vec(), start: (runner, chaser) })
    }
    fn mv(&self, loc: i64, action: usize) -> i64 {
        grid_move(loc, action, self.height, self.width, &self.blocked)
    }
    fn neighbours(&self, loc: i64) -> Vec<i64> {
        let (w, h) = (self.width, self.height);
        let mut out = Vec::new();
        if loc >= w {
            out.push(loc - w);
        }
        if loc < (h - 1) * w {
            out.push(loc + w);
        }
        if loc % w < w - 1 {
            out.push(loc + 1);
        }
        if loc % w > 0 {
            out.push(loc - 1);
        }
        out
    }
    fn surroundings(&self, loc: i64, opponent: i64) -> V {
        let (w, h) = (self.width, self.height);
        let cells = [
            if loc >= w { loc - w } else { -1 },
            if loc < (h - 1) * w { loc + w } else { -1 },
            if loc % w < w - 1 { loc + 1 } else { -1 },
            if loc % w > 0 { loc - 1 } else { -1 },
        ];
        seq(cells
            .iter()
            .map(|&c| s(if c == opponent { "X" } else if c == -1 || self.blocked.contains(&c) { "#" } else { "0" }))
            .collect())
    }
    fn outcome(&self, state: &(i64, i64)) -> i32 {
        let (runner, chaser) = *state;
        if self.safe.contains(&runner) {
            return 1;
        }
        if runner == chaser || self.neighbours(chaser).contains(&runner) {
            return -1;
        }
        0
    }
}

pub fn grid_move(loc: i64, action: usize, height: i64, width: i64, blocked: &[i64]) -> i64 {
    let (mut row, mut col) = (loc / width, loc % width);
    match action {
        0 => row = (row - 1).max(0),
        1 => row = (row + 1).min(height - 1),
        2 => col = (col + 1).min(width - 1),
        _ => col = (col - 1).max(0),
    }
    let following = row * width + col;
    if blocked.contains(&following) { loc } else { following }
}

fn int_set(items: &[i64]) -> V {
    V::Set(items.iter().map(|&x| V::Int(x)).collect())
}

impl Native for RunnerChaser {
    type S = (i64, i64);
    fn identity(&self) -> (&'static str, &'static str, V) {
        let attrs = dict(vec![
            ("layout", s(self.layout)),
            ("height", V::Int(self.height)),
            ("width", V::Int(self.width)),
            ("blocked", int_set(&self.blocked)),
            ("safe", int_set(&self.safe)),
            ("start", seq(vec![V::Int(self.start.0), V::Int(self.start.1)])),
            ("runner_id", s("i")),
            ("chaser_id", s("j")),
        ]);
        ("ipomdp.domains.runner_chaser", "RunnerChaserModel", attrs)
    }
    fn actions(&self, _agent: usize) -> &'static [&'static str] {
        GRID_ACTIONS
    }
    fn initial(&self) -> Vec<(Self::S, f64)> {
        vec![(self.start, 1.0)]
    }
    fn transition(&self, state: &Self::S, joint: Joint) -> Vec<(Self::S, f64)> {
        let (runner, chaser) = *state;
        let chaser_next = self.mv(chaser, joint[1]);
        let runner_next = if chaser_next == runner { runner } else { self.mv(runner, joint[0]) };
        vec![((runner_next, chaser_next), 1.0)]
    }
    fn observation(&self, following: &Self::S, _joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let (runner, chaser) = *following;
        if agent == 0 { vec![(self.surroundings(runner, chaser), 1.0)] } else { vec![(self.surroundings(chaser, runner), 1.0)] }
    }
    fn reward(&self, _state: &Self::S, _joint: Joint, following: &Self::S, agent: usize) -> f64 {
        let outcome = self.outcome(following);
        if outcome == 0 {
            return -1.0;
        }
        let runner_reward = if outcome == 1 { 100.0 } else { -100.0 };
        if agent == 0 { runner_reward } else { -runner_reward }
    }
    fn terminal(&self, state: &Self::S) -> bool {
        self.outcome(state) != 0
    }
    fn reward_bounds(&self, _agent: usize) -> (f64, f64) {
        (-100.0, 100.0)
    }
    fn all_observations(&self, _agent: usize) -> Vec<V> {
        let tokens = ["X", "#", "0"];
        let mut out = Vec::new();
        for n in tokens {
            for so in tokens {
                for e in tokens {
                    for w in tokens {
                        out.push(seq(vec![s(n), s(so), s(e), s(w)]));
                    }
                }
            }
        }
        out
    }
    fn value(&self, state: &Self::S) -> V {
        seq(vec![V::Int(state.0), V::Int(state.1)])
    }
}

// ---------------------------------------------------------------- Wumpus

pub const HUMAN_ACTIONS: &[&str] = &["Forward", "TurnLeft", "TurnRight", "Grab", "Shoot"];
pub const WUMPUS_ACTIONS: &[&str] = &["Forward", "TurnLeft", "TurnRight"];
const FORWARD: usize = 0;
const GRAB: usize = 3;
const SHOOT: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Pose {
    pub x: i8,
    pub y: i8,
    pub o: i8,
}

impl Pose {
    fn pos(self) -> (i8, i8) {
        (self.x, self.y)
    }
    fn value(self) -> V {
        V::Obj("ipomdp.domains.wumpus.state", "AgentPose", vec![("x", V::Int(self.x as i64)), ("y", V::Int(self.y as i64)), ("orientation", V::Int(self.o as i64))])
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct WumpusState {
    pub human: Pose,
    pub wumpus: Pose,
    pub human_alive: bool,
    pub wumpus_alive: bool,
    pub has_gold: bool,
    pub gold: (i8, i8),
    pub has_arrow: bool,
    /// The pit cells, in no particular order (a frozenset): kept sorted, so that equal sets are equal vectors.
    pub pits: Vec<(i8, i8)>,
    pub human_bumped: bool,
    pub wumpus_bumped: bool,
    pub screamed: bool,
}

pub struct Wumpus {
    pub width: i8,
    pub height: i8,
    pub n_pits: usize,
}

fn adjacent(a: (i8, i8), b: (i8, i8)) -> bool {
    (a.0 - b.0).abs() + (a.1 - b.1).abs() == 1
}

fn in_line_of_fire(shooter: Pose, target: Pose) -> bool {
    let ((sx, sy), (tx, ty)) = (shooter.pos(), target.pos());
    match shooter.o {
        0 => tx == sx && ty > sy,
        2 => tx == sx && ty < sy,
        1 => ty == sy && tx > sx,
        3 => ty == sy && tx < sx,
        _ => false,
    }
}

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if k > n {
        return out;
    }
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        out.push(idx.clone());
        let mut i = k;
        while i > 0 && idx[i - 1] == i - 1 + n - k {
            i -= 1;
        }
        if i == 0 {
            return out;
        }
        idx[i - 1] += 1;
        for j in i..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
}

impl Wumpus {
    fn mv(&self, pose: Pose, action: usize) -> Pose {
        match action {
            0 => {
                let (mut dx, mut dy) = (0, 0);
                match pose.o {
                    0 => dy = 1,
                    2 => dy = -1,
                    1 => dx = 1,
                    3 => dx = -1,
                    _ => {}
                }
                Pose { x: (pose.x + dx).min(self.width - 1).max(0), y: (pose.y + dy).min(self.height - 1).max(0), o: pose.o }
            }
            1 => Pose { o: (pose.o - 1).rem_euclid(4), ..pose },
            2 => Pose { o: (pose.o + 1).rem_euclid(4), ..pose },
            _ => pose,
        }
    }
}

const HUMAN_TOKENS: [&str; 5] = ["Bump", "Stench", "Breeze", "Glitter", "Scream"];
const WUMPUS_TOKENS: [&str; 4] = ["Bump", "Breeze", "Glitter", "Footstep"];

fn sorted_tokens(mut tokens: Vec<&str>) -> V {
    tokens.sort();
    seq(tokens.into_iter().map(s).collect())
}

impl Native for Wumpus {
    type S = WumpusState;
    fn identity(&self) -> (&'static str, &'static str, V) {
        let attrs = dict(vec![("width", V::Int(self.width as i64)), ("height", V::Int(self.height as i64)), ("n_pits", V::Int(self.n_pits as i64))]);
        ("ipomdp.domains.wumpus.model", "WumpusModel", attrs)
    }
    fn actions(&self, agent: usize) -> &'static [&'static str] {
        if agent == 0 { HUMAN_ACTIONS } else { WUMPUS_ACTIONS }
    }
    fn initial(&self) -> Vec<(WumpusState, f64)> {
        let hazards: Vec<(i8, i8)> = (0..self.width).flat_map(|x| (0..self.height).map(move |y| (x, y))).filter(|&c| c != (0, 0)).collect();
        let human = Pose { x: 0, y: 0, o: 1 };
        let mut states = Vec::new();
        let pit_sets = combinations(hazards.len(), self.n_pits);
        for &wc in &hazards {
            for o in 0..4 {
                for &gold in &hazards {
                    for pits in &pit_sets {
                        let mut pits: Vec<(i8, i8)> = pits.iter().map(|&k| hazards[k]).collect();
                        pits.sort();
                        states.push(WumpusState {
                            human,
                            wumpus: Pose { x: wc.0, y: wc.1, o },
                            human_alive: true,
                            wumpus_alive: true,
                            has_gold: false,
                            gold,
                            has_arrow: true,
                            pits,
                            human_bumped: false,
                            wumpus_bumped: false,
                            screamed: false,
                        });
                    }
                }
            }
        }
        let p = 1.0 / states.len() as f64;
        states.into_iter().map(|st| (st, p)).collect()
    }
    fn transition(&self, state: &WumpusState, joint: Joint) -> Vec<(WumpusState, f64)> {
        if self.terminal(state) {
            return vec![(state.clone(), 1.0)];
        }
        let (ha, wa) = (joint[0], joint[1]);
        let human = self.mv(state.human, ha);
        let wumpus = if state.wumpus_alive { self.mv(state.wumpus, wa) } else { state.wumpus };
        let has_gold = ha == GRAB && human.pos() == state.gold;
        let (mut has_arrow, mut wumpus_alive) = (state.has_arrow, state.wumpus_alive);
        if ha == SHOOT && has_arrow {
            has_arrow = false;
            if wumpus_alive && in_line_of_fire(state.human, state.wumpus) {
                wumpus_alive = false;
            }
        }
        let mut human_alive = !state.pits.contains(&human.pos());
        if wumpus_alive {
            let swapped = human.pos() == state.wumpus.pos() && wumpus.pos() == state.human.pos();
            if human.pos() == wumpus.pos() || swapped {
                human_alive = false;
            }
        }
        let next = WumpusState {
            human,
            wumpus,
            human_alive,
            wumpus_alive,
            has_gold,
            gold: state.gold,
            has_arrow,
            pits: state.pits.clone(),
            human_bumped: ha == FORWARD && human.pos() == state.human.pos(),
            wumpus_bumped: state.wumpus_alive && wa == FORWARD && wumpus.pos() == state.wumpus.pos(),
            screamed: state.wumpus_alive && !wumpus_alive,
        };
        vec![(next, 1.0)]
    }
    fn observation(&self, st: &WumpusState, _joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let mut percepts = Vec::new();
        if agent == 0 {
            let here = st.human.pos();
            if st.human_bumped {
                percepts.push("Bump");
            }
            if st.wumpus_alive && adjacent(here, st.wumpus.pos()) {
                percepts.push("Stench");
            }
            if st.pits.iter().any(|&p| adjacent(here, p)) {
                percepts.push("Breeze");
            }
            if here == st.gold && !st.has_gold {
                percepts.push("Glitter");
            }
            if st.screamed {
                percepts.push("Scream");
            }
        } else {
            let here = st.wumpus.pos();
            if st.wumpus_bumped {
                percepts.push("Bump");
            }
            if st.pits.iter().any(|&p| adjacent(here, p)) {
                percepts.push("Breeze");
            }
            if here == st.gold {
                percepts.push("Glitter");
            }
            let human = st.human.pos();
            if st.human_alive && (human.0 - here.0).abs() + (human.1 - here.1).abs() <= 2 {
                percepts.push("Footstep");
            }
        }
        vec![(sorted_tokens(percepts), 1.0)]
    }
    fn reward(&self, state: &WumpusState, joint: Joint, next: &WumpusState, agent: usize) -> f64 {
        if self.terminal(state) {
            return 0.0;
        }
        if agent == 0 {
            if !next.human_alive {
                return -1000.0;
            }
            if next.has_gold {
                return 1000.0;
            }
            return if joint[0] == SHOOT { -10.0 } else { -1.0 };
        }
        if state.human_alive && !next.human_alive && next.wumpus_alive {
            let (human, wumpus) = (next.human.pos(), next.wumpus.pos());
            let swapped = human == state.wumpus.pos() && wumpus == state.human.pos();
            if human == wumpus || swapped {
                return 1000.0;
            }
        }
        if state.wumpus_alive && !next.wumpus_alive {
            return -1000.0;
        }
        -1.0
    }
    fn terminal(&self, state: &WumpusState) -> bool {
        !state.human_alive || state.has_gold
    }
    fn reward_bounds(&self, _agent: usize) -> (f64, f64) {
        (-1000.0, 1000.0)
    }
    fn all_observations(&self, agent: usize) -> Vec<V> {
        let tokens: &[&str] = if agent == 1 { &WUMPUS_TOKENS } else { &HUMAN_TOKENS };
        let mut out = Vec::new();
        for size in 0..=tokens.len() {
            for combo in combinations(tokens.len(), size) {
                out.push(sorted_tokens(combo.iter().map(|&k| tokens[k]).collect()));
            }
        }
        out
    }
    fn value(&self, st: &WumpusState) -> V {
        let pair = |c: (i8, i8)| seq(vec![V::Int(c.0 as i64), V::Int(c.1 as i64)]);
        V::Obj(
            "ipomdp.domains.wumpus.state",
            "WumpusState",
            vec![
                ("human_pose", st.human.value()),
                ("wumpus_pose", st.wumpus.value()),
                ("human_alive", V::Bool(st.human_alive)),
                ("wumpus_alive", V::Bool(st.wumpus_alive)),
                ("has_gold", V::Bool(st.has_gold)),
                ("gold_location", pair(st.gold)),
                ("has_arrow", V::Bool(st.has_arrow)),
                ("pit_locations", V::Set(st.pits.iter().map(|&p| pair(p)).collect())),
                ("grid_size", pair((self.width, self.height))),
                ("human_bumped", V::Bool(st.human_bumped)),
                ("wumpus_bumped", V::Bool(st.wumpus_bumped)),
                ("screamed", V::Bool(st.screamed)),
            ],
        )
    }
}

// ---------------------------------------------------------------- Pursuit-Evasion

pub const PE_HEIGHT: i64 = 8;
pub const PE_WIDTH: i64 = 8;
pub const PE_BLOCKED: [i64; 21] = [4, 7, 8, 10, 15, 16, 18, 19, 21, 30, 32, 34, 36, 38, 43, 48, 53, 58, 60, 61, 62];
pub const PE_RUNNER_STARTS: [i64; 6] = [2, 5, 23, 54, 56, 59];
pub const PE_CHASER_STARTS: [i64; 2] = [26, 35];
const PE_AHEAD: [(i64, i64); 4] = [(-1, 0), (1, 0), (0, 1), (0, -1)];

pub fn pe_goals(runner_start: i64) -> &'static [i64] {
    match runner_start {
        2 | 5 => &[56, 59, 54],
        23 => &[56, 59],
        54 => &[5, 2],
        _ => &[23, 5, 2],
    }
}

/// A Pursuit-Evasion state: (runner, chaser, runner direction, chaser direction, goal); a direction is an action index, or
/// `NO_DIR` in a briefing state.
pub type PeState = (i64, i64, u8, u8, i64);
pub const NO_DIR: u8 = 255;

/// `PursuitEvasionModel(runner, chaser, briefing=True, runner_id="j", chaser_id="i")`: the chaser is agent 0, the runner agent 1.
pub struct PursuitEvasion {
    pub runner_start: i64,
    pub chaser_start: i64,
    pub goals: Vec<i64>,
    /// How far the agents hear each other (Manhattan distance; 2 in the authors' game).
    pub hearing: i64,
    /// Field of view per (cell, direction), as a 64-bit mask of cells.
    pub fov: Vec<u64>,
    pub walls: Vec<[bool; 4]>,
}

fn pe_blocked(cell: i64) -> bool {
    PE_BLOCKED.contains(&cell)
}

fn pe_ahead(cell: (i64, i64), d: usize) -> Option<(i64, i64)> {
    let (row, col) = (cell.0 + PE_AHEAD[d].0, cell.1 + PE_AHEAD[d].1);
    if !(0..PE_HEIGHT).contains(&row) || !(0..PE_WIDTH).contains(&col) || pe_blocked(row * PE_WIDTH + col) {
        return None;
    }
    Some((row, col))
}

fn pe_fov_successors(ego: (i64, i64), d: usize, cell: (i64, i64)) -> Vec<(i64, i64)> {
    let Some(ahead) = pe_ahead(cell, d) else { return vec![] };
    let mut successors = vec![ahead];
    let distance = (ego.0 - cell.0).abs().max((ego.1 - cell.1).abs());
    if !(distance == 1 || (distance > 1 && distance % 3 == 0)) {
        return successors;
    }
    let (row, col) = cell;
    let mut sides = Vec::new();
    if d < 2 {
        if 0 < col && col <= ego.1 {
            sides.push((row, col - 1));
        }
        if ego.1 <= col && col < PE_WIDTH - 1 {
            sides.push((row, col + 1));
        }
    } else if 0 < row && row <= ego.0 {
        sides.push((row - 1, col));
    } else if ego.0 <= row && row < PE_HEIGHT - 1 {
        sides.push((row + 1, col));
    }
    for side in sides {
        if pe_blocked(side.0 * PE_WIDTH + side.1) {
            continue;
        }
        if let Some(beyond) = pe_ahead(side, d) {
            successors.push(beyond);
        }
    }
    successors
}

fn pe_field_of_view(loc: i64, d: usize) -> u64 {
    let ego = (loc / PE_WIDTH, loc % PE_WIDTH);
    let mut visited = vec![ego];
    let mut frontier = vec![ego];
    while let Some(cell) = frontier.pop() {
        for following in pe_fov_successors(ego, d, cell) {
            if !visited.contains(&following) {
                visited.push(following);
                frontier.push(following);
            }
        }
    }
    visited.iter().fold(0u64, |mask, &(r, c)| mask | 1 << (r * PE_WIDTH + c))
}

pub fn pe_walls(loc: i64) -> [bool; 4] {
    let (w, h) = (PE_WIDTH, PE_HEIGHT);
    let cells = [
        if loc >= w { loc - w } else { -1 },
        if loc < (h - 1) * w { loc + w } else { -1 },
        if loc % w < w - 1 { loc + 1 } else { -1 },
        if loc % w > 0 { loc - 1 } else { -1 },
    ];
    cells.map(|c| c == -1 || pe_blocked(c))
}

impl PursuitEvasion {
    pub fn new(runner_start: i64, chaser_start: i64) -> Option<Self> {
        if !PE_RUNNER_STARTS.contains(&runner_start) || !PE_CHASER_STARTS.contains(&chaser_start) {
            return None;
        }
        Some(Self::changed(runner_start, chaser_start, pe_goals(runner_start).to_vec(), 2))
    }
    /// The same map with any start cells, goals and hearing distance (made problems).
    pub fn changed(runner_start: i64, chaser_start: i64, goals: Vec<i64>, hearing: i64) -> Self {
        let goals = goals.into_iter().filter(|&g| g != runner_start && g != chaser_start).collect();
        let fov = (0..PE_HEIGHT * PE_WIDTH).flat_map(|loc| (0..4).map(move |d| pe_field_of_view(loc, d))).collect();
        let walls = (0..PE_HEIGHT * PE_WIDTH).map(pe_walls).collect();
        PursuitEvasion { runner_start, chaser_start, goals, hearing, fov, walls }
    }
    pub fn sees(&self, loc: i64, d: u8, other: i64) -> bool {
        self.fov[(loc * 4) as usize + d as usize] >> other & 1 == 1
    }
    pub fn hears(&self, loc: i64, opponent: i64) -> bool {
        (loc / PE_WIDTH - opponent / PE_WIDTH).abs() + (loc % PE_WIDTH - opponent % PE_WIDTH).abs() <= self.hearing
    }
    fn outcome(&self, st: &PeState) -> i32 {
        let (runner, chaser, _, chaser_dir, goal) = *st;
        if chaser_dir == NO_DIR {
            return 0;
        }
        if runner == chaser || self.sees(chaser, chaser_dir, runner) {
            return -1;
        }
        if runner == goal {
            return 1;
        }
        0
    }
    fn walls_v(w: [bool; 4]) -> V {
        seq(w.iter().map(|&b| V::Bool(b)).collect())
    }
}

impl Native for PursuitEvasion {
    type S = PeState;
    fn identity(&self) -> (&'static str, &'static str, V) {
        let mut attrs = vec![
            ("briefing", V::Bool(true)),
            ("runner_id", s("j")),
            ("chaser_id", s("i")),
            ("height", V::Int(PE_HEIGHT)),
            ("width", V::Int(PE_WIDTH)),
            ("blocked", int_set(&PE_BLOCKED)),
            ("runner_start", V::Int(self.runner_start)),
            ("chaser_start", V::Int(self.chaser_start)),
            ("goals", seq(self.goals.iter().map(|&g| V::Int(g)).collect())),
        ];
        if self.hearing != 2 {
            attrs.push(("hearing", V::Int(self.hearing)));
        }
        ("ipomdp.domains.pursuit_evasion", "PursuitEvasionModel", dict(attrs))
    }
    fn actions(&self, _agent: usize) -> &'static [&'static str] {
        GRID_ACTIONS
    }
    fn initial(&self) -> Vec<(PeState, f64)> {
        let p = 1.0 / self.goals.len() as f64;
        self.goals.iter().map(|&g| ((self.runner_start, self.chaser_start, NO_DIR, NO_DIR, g), p)).collect()
    }
    fn transition(&self, st: &PeState, joint: Joint) -> Vec<(PeState, f64)> {
        let (runner, chaser, runner_dir, _, goal) = *st;
        if runner_dir == NO_DIR {
            return vec![((runner, chaser, 0, 0, goal), 1.0)];
        }
        let (a_r, a_c) = (joint[1], joint[0]);
        let chaser_next = grid_move(chaser, a_c, PE_HEIGHT, PE_WIDTH, &PE_BLOCKED);
        let runner_next = if chaser_next == runner { runner } else { grid_move(runner, a_r, PE_HEIGHT, PE_WIDTH, &PE_BLOCKED) };
        vec![((runner_next, chaser_next, a_r as u8, a_c as u8, goal), 1.0)]
    }
    fn observation(&self, st: &PeState, _joint: Joint, agent: usize) -> Vec<(V, f64)> {
        let (runner, chaser, runner_dir, chaser_dir, goal) = *st;
        assert!(runner_dir != NO_DIR, "A briefing state is never the result of a step and has no observation");
        if agent == 1 {
            let seen = self.sees(runner, runner_dir, chaser);
            let o = seq(vec![Self::walls_v(self.walls[runner as usize]), V::Bool(seen), V::Bool(self.hears(runner, chaser)), V::Int(goal)]);
            return vec![(o, 1.0)];
        }
        let seen = self.sees(chaser, chaser_dir, runner);
        vec![(seq(vec![Self::walls_v(self.walls[chaser as usize]), V::Bool(seen), V::Bool(self.hears(chaser, runner))]), 1.0)]
    }
    fn reward(&self, st: &PeState, _joint: Joint, next: &PeState, agent: usize) -> f64 {
        if st.2 == NO_DIR {
            return 0.0;
        }
        let outcome = self.outcome(next);
        if outcome == 0 {
            return -1.0;
        }
        let runner_reward = if outcome == 1 { 100.0 } else { -100.0 };
        if agent == 1 { runner_reward } else { -runner_reward }
    }
    fn terminal(&self, st: &PeState) -> bool {
        self.outcome(st) != 0
    }
    fn reward_bounds(&self, _agent: usize) -> (f64, f64) {
        (-100.0, 100.0)
    }
    fn all_observations(&self, agent: usize) -> Vec<V> {
        let mut walls: Vec<[bool; 4]> = (0..PE_HEIGHT * PE_WIDTH).filter(|&l| !pe_blocked(l)).map(|l| self.walls[l as usize]).collect();
        walls.sort();
        walls.dedup();
        let mut out = Vec::new();
        for w in walls {
            for seen in [false, true] {
                for heard in [false, true] {
                    if agent == 1 {
                        for &g in &self.goals {
                            out.push(seq(vec![Self::walls_v(w), V::Bool(seen), V::Bool(heard), V::Int(g)]));
                        }
                    } else {
                        out.push(seq(vec![Self::walls_v(w), V::Bool(seen), V::Bool(heard)]));
                    }
                }
            }
        }
        out
    }
    fn value(&self, st: &PeState) -> V {
        let dir = |d: u8| if d == NO_DIR { V::None } else { s(GRID_ACTIONS[d as usize]) };
        seq(vec![V::Int(st.0), V::Int(st.1), dir(st.2), dir(st.3), V::Int(st.4)])
    }
}
