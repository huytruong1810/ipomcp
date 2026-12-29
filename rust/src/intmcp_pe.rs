//! I-NTMCP on the authors' Pursuit-Evasion model (`baselines/intmcp_pe.py`; the authors' `envs/pe/model.py`, `policies.py`, `grid.py`):
//! their deterministic model, their initial beliefs, and their shortest-path rollout policy for the runner (`PESPPolicy`).
//!
//! The authors number the runner 0 and the chaser 1. A state is packed into an integer (runner, chaser, their directions, goal), and an
//! observation too (walls, seen, heard, and the goal for the runner).

use std::collections::VecDeque;

use serde_json::{Map, Value as J};

use crate::domains::{grid_move, PursuitEvasion, PE_BLOCKED, PE_HEIGHT, PE_WIDTH};
use crate::intmcp::{Agent, Model, Rollout};
use crate::pyval::V;
use crate::rng::PyRandom;
use crate::run::{action_map, cpu_seconds, finish_intmcp, greedy_policy, row_head, Args, Problem, GAMMA};

pub const RUNNER: usize = 0;
pub const CHASER: usize = 1;
/// `runner_start_locs` and `chaser_start_locs` of the authors' "8by8" grid: only their lengths matter (two draws at construction).
const RUNNER_START_LOCS: usize = 6;
const CHASER_START_LOCS: usize = 2;
/// `list(set(runner_start_locs + runner_goal_locs))[0]`, the initial `_loc` of `PESPPolicy` (CPython's set order).
pub const FIRST_END_LOC: i64 = 2;
const R_HI: f64 = 90.0;
const R_LO: f64 = -138.0;
const SP_N_INIT: f64 = 10.0;

pub struct PeModel {
    pub grid: PursuitEvasion,
    runner_start: i64,
    chaser_start: i64,
    goals: Vec<i64>,
    /// Shortest-path distances from every cell (`all_shortest_paths`; integers held as floats).
    dists: Vec<Vec<f64>>,
}

fn pack(runner: i64, chaser: i64, rdir: usize, cdir: usize, goal: i64) -> u32 {
    (runner | chaser << 6 | (rdir as i64) << 12 | (cdir as i64) << 14 | goal << 16) as u32
}

fn unpack(s: u32) -> (i64, i64, usize, usize, i64) {
    let s = s as i64;
    (s & 63, s >> 6 & 63, (s >> 12 & 3) as usize, (s >> 14 & 3) as usize, s >> 16 & 63)
}

pub fn walls_bits(loc: i64) -> u32 {
    crate::domains::pe_walls(loc).iter().enumerate().fold(0, |bits, (k, &w)| bits | (w as u32) << k)
}

/// `get_neighbour(loc, dir, include_blocks=False)`
fn neighbour(loc: i64, dir: usize) -> Option<i64> {
    let (w, h) = (PE_WIDTH, PE_HEIGHT);
    let n = match dir {
        0 if loc >= w => loc - w,
        1 if loc < (h - 1) * w => loc + w,
        2 if loc % w < w - 1 => loc + 1,
        3 if loc % w > 0 => loc - 1,
        _ => return None,
    };
    if PE_BLOCKED.contains(&n) { None } else { Some(n) }
}

impl PeModel {
    pub fn new(runner_start: i64, chaser_start: i64) -> PeModel {
        PeModel::of(PursuitEvasion::new(runner_start, chaser_start).expect("a pair of the authors' start cells"))
    }

    pub fn of(grid: PursuitEvasion) -> PeModel {
        let (runner_start, chaser_start) = (grid.runner_start, grid.chaser_start);
        let goals = grid.goals.clone();
        let dists = (0..PE_HEIGHT * PE_WIDTH).map(bfs).collect();
        PeModel { grid, runner_start, chaser_start, goals, dists }
    }

    pub fn start_of(&self, agent: usize) -> i64 {
        if agent == RUNNER { self.runner_start } else { self.chaser_start }
    }

    pub fn next_loc(&self, action: usize, loc: i64) -> i64 {
        grid_move(loc, action, PE_HEIGHT, PE_WIDTH, &PE_BLOCKED)
    }

    /// Steps on the shortest way from a cell to a goal, by the table from which the rollout policy is made.
    pub fn moves_to(&self, from: i64, goal: i64) -> f64 {
        self.dists[goal as usize][from as usize]
    }

    pub fn goal_of(&self, runner_obs: u32) -> i64 {
        assert!(runner_obs >> 12 & 1 == 1, "the goal of an observation that is not the runner's");
        (runner_obs >> 6 & 63) as i64
    }

    pub fn observations(&self, state: u32) -> [u32; 2] {
        let (runner, chaser, rdir, cdir, goal) = unpack(state);
        let r_seen = self.grid.sees(runner, rdir as u8, chaser);
        let c_seen = self.grid.sees(chaser, cdir as u8, runner);
        let runner_obs = walls_bits(runner) | (r_seen as u32) << 4 | (self.grid.hears(runner, chaser) as u32) << 5 | (goal as u32) << 6 | 1 << 12;
        let chaser_obs = walls_bits(chaser) | (c_seen as u32) << 4 | (self.grid.hears(chaser, runner) as u32) << 5;
        [runner_obs, chaser_obs]
    }

    /// `PEModel.step`: deterministic.
    pub fn step(&self, state: u32, joint: [usize; 2]) -> (u32, [u32; 2], [f64; 2], bool) {
        let (runner, chaser, _, _, goal) = unpack(state);
        let (runner_a, chaser_a) = (joint[RUNNER], joint[CHASER]);
        let chaser_next = self.next_loc(chaser_a, chaser);
        let runner_next = if chaser_next != runner { self.next_loc(runner_a, runner) } else { runner };
        let next = pack(runner_next, chaser_next, runner_a, chaser_a, goal);
        let obs = self.observations(next);
        let runner_seen = obs[CHASER] >> 4 & 1 == 1;
        let rewards = if runner_next == chaser_next || runner_seen {
            [-100.0, 100.0]
        } else if runner_next == goal {
            [100.0, -100.0]
        } else {
            [-1.0, -1.0]
        };
        let done = runner_next == chaser_next || runner_next == goal || runner_seen;
        (next, obs, rewards, done)
    }

    /// One particle of `get_init_belief(ego, obs)` with `sample_initial_obs`.
    pub fn initial_particle(&self, ego: usize, init_obs: u32, module: &mut PyRandom) -> (u32, [u32; 2]) {
        let goal = if ego == RUNNER { self.goal_of(init_obs) } else { self.goals[module.choice(self.goals.len())] };
        let state = pack(self.runner_start, self.chaser_start, 0, 0, goal);
        (state, self.observations(state))
    }

    fn sp_dists(&self, loc: i64, prev: i64, goal: i64) -> [f64; 4] {
        let sp = |l: i64| {
            let d = self.dists[goal as usize][l as usize];
            assert!(d.is_finite(), "KeyError: no shortest path");
            d
        };
        std::array::from_fn(|a| match neighbour(loc, a) {
            Some(n) if n != prev => sp(n),
            _ => sp(loc) + 2.0,
        })
    }

    fn weights(dists: &[f64; 4]) -> [f64; 4] {
        let max = dists.iter().copied().fold(f64::NEG_INFINITY, crate::num::max);
        let min = dists.iter().copied().fold(f64::INFINITY, crate::num::min);
        let gap = if max - min > 1.0 { max - min } else { 1.0 };
        dists.map(|d| 1.0 - ((d - min) / gap))
    }

    /// `_sample_sp_action`'s cumulative weights.
    pub fn sp_cumulative(&self, loc: i64, prev: i64, goal: i64) -> Vec<f64> {
        let weights = Self::weights(&self.sp_dists(loc, prev, goal));
        let mut pi = Vec::with_capacity(4);
        let mut sum = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            pi.push(if i == 0 { w } else { pi[i - 1] + w });
            sum += w;
        }
        pi.iter().map(|p| p / sum).collect()
    }

    /// `get_action_init_values`: (v_init, n_init) per action.
    pub fn init_values(&self, loc: i64, prev: i64, goal: i64) -> Vec<(f64, f64)> {
        let weights = Self::weights(&self.sp_dists(loc, prev, goal));
        weights.iter().map(|&w| (R_HI - (1.0 - w) * (R_HI - R_LO), (w * SP_N_INIT).trunc())).collect()
    }
}

/// The two draws with which the authors' model picks start cells at its construction.
pub fn starts_drawn(module: &mut PyRandom) {
    module.choice(RUNNER_START_LOCS);
    module.choice(CHASER_START_LOCS);
}

/// Distances from `src` over free neighbours (`dijkstra`, unit steps), infinite where unreachable.
fn bfs(src: i64) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; (PE_HEIGHT * PE_WIDTH) as usize];
    dist[src as usize] = 0.0;
    let mut queue = VecDeque::from([src]);
    while let Some(loc) = queue.pop_front() {
        for dir in 0..4 {
            if let Some(n) = neighbour(loc, dir)
                && dist[n as usize].is_infinite()
            {
                dist[n as usize] = dist[loc as usize] + 1.0;
                queue.push_back(n);
            }
        }
    }
    dist
}

/// The kernels' chaser observation (walls, seen, heard) as the authors' `PEChaserObs`.
pub fn chaser_observation(value: &V) -> u32 {
    let V::Seq(items) = value else { panic!("a chaser observation") };
    let V::Seq(walls) = &items[0] else { panic!("walls") };
    let bit = |v: &V| matches!(v, V::Bool(true)) as u32;
    walls.iter().enumerate().fold(0, |bits, (k, w)| bits | bit(w) << k) | bit(&items[1]) << 4 | bit(&items[2]) << 5
}

/// `INTMCPPursuitAgent`: the authors' planner for the chaser i, fed the kernels' history. The briefing step gives the initial observation;
/// no search runs before it.
pub struct PursuitAgent {
    pub agent: Agent,
    physics: std::rc::Rc<dyn crate::physics::Physics>,
    initial: Option<u32>,
}

impl PursuitAgent {
    /// `pursuit_agent(physics, level, budget, horizon, gamma, seed, variant="rejection", rollouts)`
    pub fn new(physics: std::rc::Rc<dyn crate::physics::Physics>, level: usize, budget: usize, horizon: usize, seed: i64, rollouts: &str) -> Result<PursuitAgent, String> {
        let domain = physics.name().to_string();
        let parts: Vec<&str> = domain.split('-').collect();
        let (runner, chaser) = match parts[..] {
            ["pe", r, c] => (r[1..].parse::<i64>().map_err(|e| e.to_string())?, c[1..].parse::<i64>().map_err(|e| e.to_string())?),
            _ => return Err(format!("unimplemented: I-NTMCP on the authors' model for {domain}")),
        };
        let mut module = PyRandom::from_int(seed);
        starts_drawn(&mut module);
        let pe = PeModel::new(runner, chaser);
        let policies = match rollouts {
            "published" => [Rollout::Pesp { hist: 0, loc: FIRST_END_LOC, prev: -1, updates: 0 }, Rollout::Random],
            "random" => [Rollout::Random, Rollout::Random],
            other => return Err(format!("unknown rollouts {other}")),
        };
        let agent = Agent::with_model(Model::Authors(pe), module, [4, 4], CHASER, policies, -100.0, 100.0, level, budget, horizon, GAMMA, false);
        Ok(PursuitAgent { agent, physics, initial: None })
    }

    /// `search()`: the action it returns, None before the briefing.
    pub fn search(&mut self) -> Option<usize> {
        let initial = self.initial?;
        self.agent.search_from(initial);
        self.agent.returned
    }

    pub fn update_root(&mut self, action: usize, observation: u32) {
        let obs = chaser_observation(&self.physics.obs_value(observation));
        if self.initial.is_none() {
            self.initial = Some(obs);
        } else {
            self.agent.update_root(action, obs);
        }
    }
}

/// `decide` with `--intmcp-model authors` (i the chaser).
pub fn decide(problem: &Problem, args: &Args) -> Result<Map<String, J>, String> {
    let budget = args.int("budget", 0);
    let seed = args.int("seed", 0);
    let rollouts = args.str_or("intmcp-rollouts", "random");
    let mut row = row_head(problem, "intmcp", budget, seed, args.int("modeled", 0), args.int("particles", 0));
    row.insert("intmcp_variant".into(), J::from("rejection"));
    if args.has("cold") {
        return Err("ValueError: I-NTMCP stores no solutions that a cold decision could drop".into());
    }
    row.insert("intmcp_model".into(), J::from("authors"));
    if rollouts != "random" {
        row.insert("intmcp_rollouts".into(), J::from(rollouts));
    }
    let started = cpu_seconds();
    let mut agent = PursuitAgent::new(problem.physics.clone(), problem.level, budget as usize, problem.horizon, seed, rollouts)?;
    if let Some(c) = crate::run::uct_c(args, &mut row)? {
        agent.agent.set_uct_c(c);
    }
    crate::run::start_refill(&mut row, &mut agent.agent, args, seed)?;
    let mut returned = agent.search();
    for &(a, o) in &problem.history {
        agent.update_root(a, o);
        returned = agent.search();
    }
    crate::run::end_refill(&mut row, &agent.agent);
    let total = cpu_seconds() - started;
    if agent.initial.is_none() {
        return Err("ValueError: A policy requires finite action values (no step after the briefing)".into());
    }
    let values = agent.agent.values.clone();
    let policy = greedy_policy(&values, 0.0);
    let _ = action_map;
    let returned = returned.map(|a| problem.physics.action_name(0, a).to_string());
    finish_intmcp(&mut row, problem, &policy, &values, returned, agent.agent.search_cpu_seconds, total, &agent.agent.forced_shares);
    Ok(row)
}
