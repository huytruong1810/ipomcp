//! The generative models on which `nested.rs` plans: our kernels, or the authors' Pursuit-Evasion model with the shortest-path knowledge
//! of its runner. A state is an integer, an observation too.

use std::cell::RefCell;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use crate::intmcp::NULL_OBS;
use crate::intmcp_pe::{PeModel, CHASER, RUNNER};
use crate::nested::{pick, planted};
use crate::physics::Physics;
use crate::rng::PyRandom;

/// One outcome of a step: next state, observation and reward of each agent, whether the episode is over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Out {
    pub to: u32,
    pub obs: [u32; 2],
    pub r: [f64; 2],
    pub done: bool,
}

pub enum Game {
    Kernels(Kernels),
    Pursuit(Box<Pursuit>),
}

/// Values with their cumulative probabilities.
struct Law {
    ids: Vec<u32>,
    cumulative: Vec<f64>,
}

impl Law {
    fn new(items: &[(u32, f64)]) -> Law {
        let mut total = 0.0;
        let cumulative = items.iter().map(|&(_, p)| { total += p; total }).collect();
        Law { ids: items.iter().map(|x| x.0).collect(), cumulative }
    }
    /// No draw for a single value.
    fn draw(&self, rng: &mut PyRandom) -> u32 {
        if self.ids.len() == 1 { self.ids[0] } else { self.ids[pick(rng, &self.cumulative)] }
    }
}

/// The outcomes of a state and a joint action: (next state, rewards, end, laws of the observations).
struct Row {
    next: Law,
    outs: Vec<(u32, [f64; 2], bool, [Law; 2])>,
}

pub struct Kernels {
    physics: Rc<dyn Physics>,
    actions: [usize; 2],
    initial: Law,
    rows: Vec<Vec<Option<Box<Row>>>>,
}

impl Kernels {
    pub fn new(physics: Rc<dyn Physics>) -> Kernels {
        let actions = [physics.n_actions(0), physics.n_actions(1)];
        let initial = Law::new(&physics.initial());
        Kernels { physics, actions, initial, rows: vec![] }
    }

    pub fn physics(&self) -> Rc<dyn Physics> {
        self.physics.clone()
    }

    fn step(&mut self, state: u32, joint: [usize; 2], rng: &mut PyRandom) -> Out {
        let slot = joint[0] * self.actions[1] + joint[1];
        let state = state as usize;
        if self.rows.len() <= state {
            self.rows.resize_with(state + 1, Vec::new);
        }
        if self.rows[state].is_empty() {
            self.rows[state].resize_with(self.actions[0] * self.actions[1], || None);
        }
        let physics = &self.physics;
        let row = self.rows[state][slot].get_or_insert_with(|| {
            let law = physics.transition(state as u32, joint);
            let next = Law::new(&law.iter().enumerate().map(|(i, t)| (i as u32, t.p)).collect::<Vec<_>>());
            let outs = law.iter().map(|t| (t.to, t.r, physics.terminal(t.to), [0, 1].map(|agent| Law::new(&physics.observe(t.to, joint, agent))))).collect();
            Box::new(Row { next, outs })
        });
        let (to, r, done, laws) = &row.outs[row.next.draw(rng) as usize];
        let first = laws[0].draw(rng);
        Out { to: *to, obs: [first, laws[1].draw(rng)], r: *r, done: *done }
    }
}

/// The authors' model (`intmcp_pe.rs`), its steps from tables.
pub struct Pursuit {
    pub model: PeModel,
    next: Vec<[u8; 4]>,
    /// The four walls of a cell as bits.
    walls: Vec<u32>,
    /// Cumulative weights of the shortest-path policy by (cell, cell before, goal).
    paths: RefCell<FxHashMap<(i64, i64, i64), [f64; 4]>>,
}

const NO_CELL: u32 = 64;

impl Pursuit {
    pub fn new(model: PeModel) -> Pursuit {
        let next = (0..64).map(|cell| std::array::from_fn(|a| model.next_loc(a, cell) as u8)).collect();
        let walls = (0..64).map(crate::intmcp_pe::walls_bits).collect();
        Pursuit { model, next, walls, paths: RefCell::default() }
    }

    /// `PeModel::step`, tested against it.
    fn step(&self, state: u32, joint: [usize; 2]) -> Out {
        let (runner, chaser, goal) = ((state & 63) as usize, (state >> 6 & 63) as usize, (state >> 16 & 63) as usize);
        let (runner_a, chaser_a) = (joint[RUNNER], joint[CHASER]);
        let chaser_to = self.next[chaser][chaser_a] as usize;
        let runner_to = if chaser_to != runner { self.next[runner][runner_a] as usize } else { runner };
        let grid = &self.model.grid;
        let to = (runner_to | chaser_to << 6 | runner_a << 12 | chaser_a << 14 | goal << 16) as u32;
        let (r, c) = (runner_to as i64, chaser_to as i64);
        let caught = grid.sees(c, chaser_a as u8, r);
        let near = grid.hears(r, c) as u32;
        let runner_obs = self.walls[runner_to] | (grid.sees(r, runner_a as u8, c) as u32) << 4 | near << 5 | (goal as u32) << 6 | 1 << 12;
        let chaser_obs = self.walls[chaser_to] | (caught as u32) << 4 | near << 5;
        let over = runner_to == chaser_to || caught;
        let home = runner_to == goal;
        let r = if over { [-100.0, 100.0] } else if home { [100.0, -100.0] } else { [-1.0, -1.0] };
        Out { to, obs: [runner_obs, chaser_obs], r, done: over || home }
    }
}

impl Game {
    pub fn actions(&self, agent: usize) -> usize {
        match self {
            Game::Kernels(k) => k.actions[agent],
            Game::Pursuit(_) => 4,
        }
    }

    /// The range of one step's reward over both agents (the public code's default for c).
    pub fn step_range(&self) -> f64 {
        match self {
            Game::Kernels(k) => {
                let (a, b) = (k.physics.reward_bounds(0), k.physics.reward_bounds(1));
                (crate::num::max(a.1, b.1) - crate::num::min(a.0, b.0)).abs()
            }
            Game::Pursuit(_) => 200.0,
        }
    }

    /// Whether `intmcp.rs` keeps a stream of its own for this game.
    pub fn draws(&self) -> bool {
        matches!(self, Game::Kernels(_))
    }

    /// The tree's stream of `intmcp.rs`.
    pub fn code_stream(&self, seed: i64) -> PyRandom {
        let mut rng = PyRandom::from_int(seed);
        if let Game::Pursuit(_) = self {
            crate::intmcp_pe::starts_drawn(&mut rng);
        }
        rng
    }

    /// A state of b0 given the first observation of agent `ego`, and the first observation of the other agent.
    pub fn first(&mut self, ego: usize, obs: u32, rng: &mut PyRandom) -> (u32, u32) {
        match self {
            Game::Kernels(k) => (k.initial.draw(rng), NULL_OBS),
            Game::Pursuit(p) => {
                let (state, obs) = p.model.initial_particle(ego, obs, rng);
                (state, obs[1 - ego])
            }
        }
    }

    pub fn step(&mut self, state: u32, joint: [usize; 2], rng: &mut PyRandom) -> Out {
        match self {
            Game::Kernels(k) => k.step(state, joint, rng),
            Game::Pursuit(p) => p.step(state, joint),
        }
    }

    // ------------------------------------------------------------ the runner's knowledge in Pursuit-Evasion

    /// Whether an agent has the knowledge of the shortest path.
    pub fn knows(&self, agent: usize) -> bool {
        matches!(self, Game::Pursuit(_)) && agent == RUNNER
    }

    pub fn start_of(&self, agent: usize) -> i64 {
        let Game::Pursuit(p) = self else { unreachable!() };
        p.model.start_of(agent)
    }

    pub fn moved(&self, cell: i64, action: usize) -> i64 {
        let Game::Pursuit(p) = self else { unreachable!() };
        p.next[cell as usize][action] as i64
    }

    /// A note on a history of agent `ego`: the runner's cell and the one before. `start`: the first observation, no move yet.
    pub fn tag(&self, ego: usize, parent: u32, action: u8, start: bool) -> u32 {
        if !self.knows(ego) {
            0
        } else if start {
            self.start_of(ego) as u32 | NO_CELL << 8
        } else {
            let cell = parent & 63;
            self.moved(cell as i64, action as usize) as u32 | cell << 8
        }
    }

    /// (cell, cell before) from the note on a history.
    pub fn walk(&self, agent: usize, tag: u32) -> Option<(i64, i64)> {
        let before = tag >> 8;
        self.knows(agent).then_some(((tag & 63) as i64, if before == NO_CELL { -1 } else { before as i64 }))
    }

    /// (V_init, N_init) of each action at a history, from its note and its last observation.
    pub fn known(&self, ego: usize, tag: u32, obs: u32) -> Option<Vec<(f64, u32)>> {
        let (cell, before) = self.walk(ego, tag)?;
        let Game::Pursuit(p) = self else { unreachable!() };
        Some(p.model.init_values(cell, before, p.model.goal_of(obs)).into_iter().map(|(v, n)| (v, n as u32)).collect())
    }

    /// The runner's goal, which it sees in each of its observations.
    pub fn goal_seen(&self, obs: u32) -> i64 {
        let Game::Pursuit(p) = self else { unreachable!() };
        p.model.goal_of(obs)
    }

    /// Whether the runner can walk from a cell to a goal within so many steps. The last of them may be the one that reaches the goal; the
    /// chaser is left aside.
    pub fn in_reach(&self, cell: i64, goal: i64, steps: i64) -> bool {
        let Game::Pursuit(p) = self else { unreachable!() };
        let goal = if planted(33) { p.model.grid.goals[0] } else { goal };
        let moves = p.model.moves_to(cell, goal);
        if planted(29) { moves < steps as f64 } else { moves <= steps as f64 }
    }

    /// The cumulative weights of the runner's shortest-path policy; its goal stands in the state.
    pub fn shortest(&self, cell: i64, before: i64, state: u32) -> [f64; 4] {
        let Game::Pursuit(p) = self else { unreachable!() };
        let goal = (state >> 16 & 63) as i64;
        *p.paths.borrow_mut().entry((cell, before, goal)).or_insert_with(|| p.model.sp_cumulative(cell, before, goal).try_into().unwrap())
    }
}
