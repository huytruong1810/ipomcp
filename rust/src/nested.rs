//! I-NTMCP as its paper describes it (Schwartz, Zhou and Kurniawati, IROS 2022). Every point on which the paper, the public code and
//! `intmcp.rs` differ is a named choice (`Points`), so that one point at a time can be changed. With every point as in the public code
//! the draws are those of `intmcp.rs`, one by one.
//!
//! There is one tree per level, the top one first. A node is a history of the tree's own agent. A grain (the paper's particle) lies in a
//! node and holds a physical state and the history of the other agent, which is a node of the tree below. No clock is read here; the measuring
//! of memory (`measure`) is taken out of the clocks of the row (`run::aside`).

use rustc_hash::FxHashMap;

use crate::intmcp::{ENDED_OBS, NULL_ACTION, NULL_OBS};
use crate::nested_games::{Game, Out};
use crate::num::{pow, py_sum};
use crate::rng::PyRandom;
use crate::run::{aside, tick};

macro_rules! points {
    ($($(#[$doc:meta])* $field:ident: $kind:ident { $($value:ident = $name:literal),+ } paper $paper:ident code $code:ident;)+) => {
        $($(#[$doc])* #[derive(Clone, Copy, PartialEq, Eq, Debug)] pub enum $kind { $($value),+ }
        impl $kind {
            fn parse(text: &str) -> Option<Self> {
                match text { $($name => Some($kind::$value),)+ _ => None }
            }
            pub fn name(self) -> &'static str {
                match self { $($kind::$value => $name),+ }
            }
        })+

        /// One reading of the algorithm.
        #[derive(Clone, Copy, PartialEq, Debug)]
        pub struct Points {
            $(pub $field: $kind,)+
            /// K = M / k new particles per tree.
            pub k: f64,
            pub c: C,
        }

        impl Points {
            pub fn paper() -> Points {
                Points { $($field: $kind::$paper,)+ k: 16.0, c: C::Missing }
            }
            pub fn code() -> Points {
                Points { $($field: $kind::$code,)+ k: 16.0, c: C::Step }
            }
            fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
                match key {
                    $(stringify!($field) => self.$field = $kind::parse(value).ok_or_else(|| format!("{key}: no value {value:?}"))?,)+
                    "k" => self.k = value.parse().ok().filter(|k: &f64| *k > 0.0).ok_or_else(|| format!("k: {value:?}"))?,
                    "c" => self.c = C::parse(value)?,
                    _ => return Err(format!("no point {key:?}")),
                }
                Ok(())
            }
            /// Every point with its value, in a fixed order.
            pub fn text(&self) -> String {
                let mut out = String::new();
                $(out.push_str(concat!(stringify!($field), "=")); out.push_str(self.$field.name()); out.push(',');)+
                out + &format!("k={},c={}", self.k, self.c.text())
            }
        }
    };
}

points! {
    /// The other agent's action while new particles are made: the paper's one softmax, or the code's root of the visits.
    law: Law { One = "one", Root = "root" } paper One code Root;
    /// New particles for a node of weight X: K X more; up to (M + K) X; or that with the size subtracted twice.
    count: Count { Add = "add", Fill = "fill", Twice = "twice" } paper Add code Twice;
    /// No draw fits: evolve from further back, at last from b0; or fill up with draws that contradict the observation.
    misfit: Misfit { Back = "back", Force = "force" } paper Back code Force;
    /// Particles whose own episode is over: dropped; kept; or given an observation of their own.
    ended: Ended { Drop = "drop", Keep = "keep", Token = "token" } paper Drop code Keep;
    /// The belief at the start: b0 itself, or M stored draws from it.
    start: Start { Prior = "prior", Stored = "stored" } paper Prior code Stored;
    /// Untried actions and equal values: at random, or the first of the list.
    order: Order { Random = "random", List = "list" } paper Random code List;
    /// A node that only the tree above has met: a leaf, or already inside with one action.
    leaf: Leaf { Leaf = "leaf", Marked = "marked" } paper Leaf code Marked;
    /// Statistics of the search before: kept, or every search counts anew (particles stay).
    old: Old { Keep = "keep", Fresh = "fresh" } paper Keep code Keep;
    /// Lower trees: stop with the top tree, or give every node the return of its own next H steps.
    look: Look { Shared = "shared", Own = "own" } paper Shared code Shared;
    /// Shortest-path knowledge of the runner: none; from its history; the same, but only where its goal can still be reached within the steps
    /// that are left in the search; or from the code's stale cell.
    know: Know { None = "none", Right = "right", Reach = "reach", Stale = "stale" } paper Right code None;
    /// Whether the initial counts of preferred actions enter N(h).
    prior: Prior { Counted = "counted", Apart = "apart" } paper Counted code Apart;
    /// Whether histories with X = 0 leave the trees.
    prune: Prune { Real = "real", Never = "never" } paper Real code Never;
    /// One stream of random numbers, or the code's two streams with one seed.
    streams: Streams { One = "one", Same = "same" } paper One code Same;
}

/// The exploration constant: the range of one step's reward (the code's default), or a number for each agent.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum C {
    Missing,
    Step,
    Given([f64; 2]),
}

impl C {
    fn parse(text: &str) -> Result<C, String> {
        if text == "step" {
            return Ok(C::Step);
        }
        let numbers: Option<Vec<f64>> = text.split(':').map(|x| x.parse().ok().filter(|c: &f64| c.is_finite() && *c >= 0.0)).collect();
        match numbers.as_deref() {
            Some(&[c]) => Ok(C::Given([c, c])),
            Some(&[a, b]) => Ok(C::Given([a, b])),
            _ => Err(format!("c: {text:?}")),
        }
    }
    fn text(self) -> String {
        match self {
            C::Missing => "missing".into(),
            C::Step => "step".into(),
            C::Given([a, b]) => format!("{a}:{b}"),
        }
    }
}

impl Points {
    /// `paper` or `code`, then `point=value` for each departure from it, separated by commas.
    pub fn parse(text: &str) -> Result<Points, String> {
        let mut words = text.split(',');
        let mut points = match words.next() {
            Some("paper") => Points::paper(),
            Some("code") => Points::code(),
            other => return Err(format!("starts with paper or code, not {other:?}")),
        };
        for word in words {
            let (key, value) = word.split_once('=').ok_or_else(|| format!("no value in {word:?}"))?;
            points.set(key, value)?;
        }
        if points.old == Old::Fresh && points.prune == Prune::Never {
            return Err("old=fresh needs prune=real".into());
        }
        if points.know == Know::Reach && points.look == Look::Own {
            return Err("know=reach needs look=shared, where a history has one number of steps left".into());
        }
        Ok(points)
    }
}

/// A mistake planted by a test; always false outside of tests.
#[inline(always)]
pub fn planted(_which: u32) -> bool {
    #[cfg(test)]
    return FAULT.with(|f| f.get()) == _which;
    #[cfg(not(test))]
    false
}

#[cfg(test)]
thread_local!(pub static FAULT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

/// `Nested::patience` of a new agent: `MISSES`, unless a test sets other limits.
fn patience() -> [u32; 2] {
    #[cfg(test)]
    if let Some(limits) = PATIENCE.with(|p| p.get()) {
        return limits;
    }
    MISSES
}

#[cfg(test)]
thread_local!(pub static PATIENCE: std::cell::Cell<Option<[u32; 2]>> = const { std::cell::Cell::new(None) });

pub const NONE: u32 = u32::MAX;
/// `Node::last` of a node whose grains lie in an array of their own.
const ROOTED: u32 = u32::MAX - 1;
/// Flag of a grain with an observation of its own agent that contradicts its node (`Misfit::Force` only).
const MISFIT: u32 = 1 << 31;
/// A stage of the refill gives up after so many misses in a row, the last stage (from b0) after more.
const MISSES: [u32; 2] = [10_000, 1_000_000];
/// The public code's limits (`SAMPLE_RETRY_LIMIT`; `intmcp.rs` scales the number of rounds with M).
const RETRY_LIMIT: usize = 1000;
const TUNED_REJECTIONS: f64 = 50.0;
const MOST_ACTIONS: usize = 7;

#[derive(Clone, Copy, Debug)]
pub struct Grain {
    pub state: u32,
    /// The other agent's history: a node of the tree below, NONE in the lowest tree.
    pub other: u32,
}

/// A history of the tree's own agent. Node 0 is the empty history, its children hold the first observation.
#[derive(Clone, Copy)]
pub struct Node {
    pub parent: u32,
    pub obs: u32,
    pub visits: u32,
    /// Its place among the statistics of actions, NONE while it is a leaf.
    block: u32,
    /// The actions present, in the order in which they were made: their number in the lowest 4 bits, then 4 bits each.
    order: u32,
    first: u32,
    last: u32,
    pub size: u32,
    pub tag: u32,
    pub action: u8,
    pub len: u8,
    marked: bool,
}

pub struct Tree {
    pub ego: usize,
    actions: usize,
    /// Steps of one simulation, and the steps that count for a node (`Look::Own`).
    steps: usize,
    window: Option<usize>,
    c: f64,
    pub nodes: Vec<Node>,
    /// Open hashing: (parent, action, observation) to its node.
    slots: Vec<u32>,
    tried: Vec<u32>,
    value: Vec<f64>,
    /// Lists of grains: the grain and the next one of its node.
    grains: Vec<(Grain, u32)>,
    beliefs: Vec<Vec<Grain>>,
    /// `Know::Stale`: the code's cell, the one before, and its number of updates.
    stale: (i64, i64, u32),
}

fn slot(parent: u32, action: u8, obs: u32) -> usize {
    let x = (parent as u64) ^ (obs as u64) << 32 ^ (action as u64) << 24;
    let x = (x ^ x >> 29).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x ^ x >> 32) as usize
}

impl Tree {
    fn new(ego: usize, actions: usize, steps: usize, window: Option<usize>, c: f64) -> Tree {
        assert!(actions <= MOST_ACTIONS);
        let empty = Node { parent: NONE, obs: NULL_OBS, visits: 0, block: NONE, order: 0, first: NONE, last: NONE, size: 0, tag: 0, action: NULL_ACTION, len: 0, marked: true };
        Tree {
            ego,
            actions,
            steps,
            window,
            c,
            nodes: vec![empty],
            slots: vec![NONE; 1024],
            tried: vec![],
            value: vec![],
            grains: vec![],
            beliefs: vec![],
            stale: (crate::intmcp_pe::FIRST_END_LOC, -1, 0),
        }
    }

    fn place(&self, parent: u32, action: u8, obs: u32) -> Result<u32, usize> {
        let mask = self.slots.len() - 1;
        let mut at = slot(parent, action, obs) & mask;
        loop {
            let k = self.slots[at];
            if k == NONE {
                return Err(at);
            }
            let n = &self.nodes[k as usize];
            if n.parent == parent && n.obs == obs && n.action == action {
                return Ok(k);
            }
            at = (at + 1) & mask;
        }
    }

    pub fn find(&self, parent: u32, action: u8, obs: u32) -> Option<u32> {
        self.place(parent, action, obs).ok()
    }

    /// The history `parent` extended by one step, made if it is new.
    fn child(&mut self, game: &Game, parent: u32, action: u8, obs: u32) -> u32 {
        let at = match self.place(parent, action, obs) {
            Ok(k) => return k,
            Err(at) => at,
        };
        let k = self.nodes.len() as u32;
        let p = &self.nodes[parent as usize];
        let tag = game.tag(self.ego, p.tag, action, p.len == 0);
        let len = p.len + 1;
        self.nodes.push(Node { parent, obs, visits: 0, block: NONE, order: 0, first: NONE, last: NONE, size: 0, tag, action, len, marked: false });
        self.slots[at] = k;
        if self.nodes.len() * 2 > self.slots.len() {
            self.index(self.slots.len() * 2);
        }
        k
    }

    fn index(&mut self, size: usize) {
        self.slots.clear();
        self.slots.resize(size, NONE);
        let mask = size - 1;
        for k in 1..self.nodes.len() {
            let n = &self.nodes[k];
            let mut at = slot(n.parent, n.action, n.obs) & mask;
            while self.slots[at] != NONE {
                at = (at + 1) & mask;
            }
            self.slots[at] = k as u32;
        }
    }

    /// The actions present at a node, in the order in which they were made.
    fn present(order: u32) -> impl Iterator<Item = usize> {
        (0..order & 15).map(move |i| (order >> (4 + 4 * i) & 15) as usize)
    }

    /// Adds one action to a node, with no visits.
    fn add_action(&mut self, node: u32, action: usize) {
        let n = &mut self.nodes[node as usize];
        if n.block == NONE {
            n.block = (self.tried.len() / self.actions) as u32;
            self.tried.resize(self.tried.len() + self.actions, 0);
            self.value.resize(self.value.len() + self.actions, 0.0);
        }
        let count = n.order & 15;
        n.order = (n.order | (action as u32) << (4 + 4 * count)) + 1;
    }

    /// `traverse` of the public code: the history and every one before it stand in the tree, each with the action taken there.
    fn mark(&mut self, node: u32) {
        if self.nodes[node as usize].marked {
            return;
        }
        let (parent, action) = (self.nodes[node as usize].parent, self.nodes[node as usize].action);
        self.nodes[node as usize].marked = true;
        self.mark(parent);
        if action != NULL_ACTION && !Self::present(self.nodes[parent as usize].order).any(|a| a == action as usize) {
            self.add_action(parent, action as usize);
        }
    }

    /// (visits, mean return) of an action.
    pub fn action(&self, node: u32, action: usize) -> (u32, f64) {
        let block = self.nodes[node as usize].block;
        if block == NONE {
            return (0, 0.0);
        }
        let at = block as usize * self.actions + action;
        (self.tried[at], self.value[at])
    }

    fn learn(&mut self, node: u32, action: usize, back: f64) {
        let at = self.nodes[node as usize].block as usize * self.actions + action;
        self.tried[at] += 1;
        self.value[at] += (back - self.value[at]) / self.tried[at] as f64;
    }

    fn push(&mut self, node: u32, grain: Grain) {
        let n = &mut self.nodes[node as usize];
        n.size += 1;
        if n.last == ROOTED {
            self.beliefs[n.first as usize].push(grain);
            return;
        }
        let at = self.grains.len() as u32;
        self.grains.push((grain, NONE));
        if n.last == NONE {
            n.first = at;
        } else {
            self.grains[n.last as usize].1 = at;
        }
        n.last = at;
    }

    /// The grains of a node as an array.
    pub fn belief(&mut self, node: u32) -> &mut Vec<Grain> {
        let n = &mut self.nodes[node as usize];
        if n.last != ROOTED {
            let mut list = Vec::with_capacity(n.size as usize);
            let mut at = n.first;
            while at != NONE {
                let (grain, next) = self.grains[at as usize];
                list.push(grain);
                at = next;
            }
            n.first = self.beliefs.len() as u32;
            n.last = ROOTED;
            self.beliefs.push(list);
        }
        &mut self.beliefs[self.nodes[node as usize].first as usize]
    }

    fn each_grain(&mut self, mut f: impl FnMut(&mut Grain)) {
        // A list that became an array has left its old entries behind; `compact` makes both anew, so every entry counts there.
        self.grains.iter_mut().for_each(|(g, _)| f(g));
        self.beliefs.iter_mut().flatten().for_each(f);
    }

    pub fn bytes(&self) -> usize {
        let beliefs: usize = self.beliefs.iter().map(|b| b.capacity() * size_of::<Grain>() + size_of::<Vec<Grain>>()).sum();
        self.nodes.capacity() * size_of::<Node>() + self.slots.capacity() * 4 + self.tried.capacity() * 4 + self.value.capacity() * 8 + self.grains.capacity() * size_of::<(Grain, u32)>() + beliefs
    }
}

/// What one search and the update before it did, per tree (the top one first). Steps are calls of the game.
#[derive(Clone, Default, Debug)]
pub struct Tally {
    pub search: Vec<u64>,
    pub refill: Vec<u64>,
    /// New particles that fitted, and draws of the refill that did not.
    pub made: Vec<u64>,
    pub misses: Vec<u64>,
    /// Histories with X > 0, and the particles in their nodes after the refill.
    pub nodes: Vec<u64>,
    pub grains: Vec<u64>,
    /// `Misfit::Back`: new particles that were asked for, and those of them that could not be made within the limits.
    pub asked: Vec<u64>,
    pub missing: Vec<u64>,
    /// New particles that had to be evolved from more than one step back, and nodes for which nothing fitted at all: then the belief is lost.
    pub back: u64,
    pub lost: u64,
    /// Forced draws and their number that contradict the observation (`Misfit::Force`).
    pub forced: u64,
    pub contradict: u64,
}

impl Tally {
    fn new(trees: usize) -> Tally {
        let zero = || vec![0; trees];
        Tally { search: zero(), refill: zero(), made: zero(), misses: zero(), nodes: zero(), grains: zero(), asked: zero(), missing: zero(), ..Default::default() }
    }
}

/// How the other agent acts while a grain is evolved.
#[derive(Clone, Copy, PartialEq)]
enum Act {
    /// The softmax of the tree below.
    Soft,
    /// The same with the root of the visits (the code's temperature 0.5).
    Rooted,
    /// Every action equally likely. No version does this; only a planted mistake of the tests.
    Flat,
}

pub struct Nested {
    pub points: Points,
    pub game: Game,
    pub trees: Vec<Tree>,
    rng: PyRandom,
    /// `Streams::Same`: the game's own stream.
    game_rng: Option<PyRandom>,
    gamma: f64,
    sims: usize,
    /// ceil(M / k)
    extra: usize,
    fail_limit: usize,
    /// The real history of the top agent.
    pub root: u32,
    started: bool,
    refilling: bool,
    /// `Misfit::Back`: how many misses in a row end a stage of the refill, and its last stage. Only tests change it.
    pub patience: [u32; 2],
    /// `Misfit::Back`: a history with X > 0 has no particle, and no more can be made. Nothing is searched after that.
    pub lost: bool,
    path: Vec<(u32, u8)>,
    /// The new histories of one simulation whose visits are not counted yet.
    reached: Vec<u32>,
    rewards: Vec<f64>,
    pub tally: Vec<Tally>,
    /// `--measure`: whether the largest size of the trees is worked out.
    pub measure: bool,
    pub most_bytes: usize,
}

impl Nested {
    /// `levels` trees, the top one for `ego`; every simulation looks `horizon` steps ahead (`Look::Own`: the lower ones further).
    #[allow(clippy::too_many_arguments)]
    pub fn new(points: Points, game: Game, ego: usize, levels: usize, sims: usize, horizon: usize, gamma: f64, seed: i64) -> Result<Nested, String> {
        assert!(levels >= 1 && horizon >= 1 && sims >= 1);
        let c = match points.c {
            C::Missing => return Err("c is missing: the paper takes the range of returns of sample runs (command `range`)".into()),
            C::Step => [game.step_range(); 2],
            C::Given(c) => c,
        };
        let trees = (0..levels)
            .map(|k| {
                let agent = (ego + k) % 2;
                let (steps, window) = match points.look {
                    Look::Shared => (horizon, None),
                    Look::Own if k == 0 => (horizon, None),
                    Look::Own => (horizon + k * (horizon - 1), Some(horizon)),
                };
                let steps = if planted(8) { steps + 1 } else { steps };
                Tree::new(agent, game.actions(agent), steps, window, c[if planted(19) { 1 - agent } else { agent }])
            })
            .collect();
        let (rng, game_rng) = match points.streams {
            Streams::One if !planted(37) => (PyRandom::from_text(&format!("nested/{seed}")), None),
            _ => (game.code_stream(seed), game.draws().then(|| PyRandom::from_int(seed))),
        };
        let target = (sims * 17) as f64 / 16.0;
        Ok(Nested {
            points,
            game,
            trees,
            rng,
            game_rng,
            gamma,
            sims,
            extra: (sims as f64 * (1.0 / points.k)).ceil() as usize,
            fail_limit: (TUNED_REJECTIONS * target / RETRY_LIMIT as f64).ceil() as usize,
            root: NONE,
            started: false,
            refilling: false,
            patience: patience(),
            lost: false,
            path: vec![],
            reached: vec![],
            rewards: vec![],
            tally: vec![Tally::new(levels)],
            measure: false,
            most_bytes: 0,
        })
    }

    fn now(&mut self) -> &mut Tally {
        self.tally.last_mut().unwrap()
    }

    // ------------------------------------------------------------ grains

    /// A grain of the belief at the start of the episode, given the own agent's first observation.
    fn first(&mut self, k: usize, obs: u32) -> Grain {
        let rng = self.game_rng.as_mut().unwrap_or(&mut self.rng);
        let (state, other_obs) = self.game.first(self.trees[k].ego, obs, rng);
        let other = match self.trees.get_mut(k + 1) {
            Some(below) => below.child(&self.game, 0, NULL_ACTION, other_obs),
            None => NONE,
        };
        Grain { state, other }
    }

    fn draws_prior(&self, k: usize, node: u32) -> bool {
        self.points.start == Start::Prior && self.trees[k].nodes[node as usize].len == 1
    }

    fn is_bare(&self, k: usize, node: u32) -> bool {
        self.trees[k].nodes[node as usize].size == 0 && !self.draws_prior(k, node)
    }

    fn draw(&mut self, k: usize, node: u32) -> Grain {
        if self.draws_prior(k, node) {
            return self.first(k, self.trees[k].nodes[node as usize].obs);
        }
        let belief = self.trees[k].belief(node);
        assert!(!belief.is_empty(), "a draw from an empty node");
        belief[self.rng.choice(belief.len())]
    }

    /// An action of the other agent, drawn from the visits at its history: exp(N(ha) / sqrt(N(h))), normalized.
    fn other_action(&mut self, k: usize, history: u32, act: Act) -> usize {
        let agent = 1 - self.trees[k].ego;
        if k + 1 == self.trees.len() || act == Act::Flat {
            return self.rng.choice(self.game.actions(agent));
        }
        let below = &mut self.trees[k + 1];
        if self.points.leaf == Leaf::Marked || planted(38) {
            below.mark(history);
        }
        let history = if planted(9) && below.nodes[history as usize].len > 1 { below.nodes[history as usize].parent } else { history };
        let node = below.nodes[history as usize];
        if node.visits == 0 || node.block == NONE {
            return self.rng.choice(below.actions);
        }
        let root = if planted(5) { node.visits as f64 } else { (node.visits as f64).sqrt() };
        let at = node.block as usize * below.actions;
        if self.points.leaf == Leaf::Marked {
            // The arithmetic of the public code; a marked node may hold only some of its actions.
            let temperature = if act == Act::Rooted { 0.5 } else { 1.0 };
            let present: Vec<usize> = Tree::present(node.order).collect();
            let weights: Vec<f64> = present.iter().map(|&a| (pow(below.tried[at + a] as f64, temperature) / root).exp()).collect();
            let total = py_sum(&weights);
            let weights: Vec<f64> = weights.iter().map(|p| p / total).collect();
            return present[self.rng.choices(&weights, 1)[0]];
        }
        let mut weights = [0.0; MOST_ACTIONS];
        let weights = &mut weights[..below.actions];
        soft(&below.tried[at..at + below.actions], root, act == Act::Rooted || planted(3) && self.refilling, weights);
        pick(&mut self.rng, weights)
    }

    /// One step of the game from a grain of tree k: the own action given, the other agent's drawn.
    fn step(&mut self, k: usize, grain: Grain, action: usize, act: Act) -> (Out, usize) {
        let ego = self.trees[k].ego;
        let other = self.other_action(k, grain.other, act);
        let mut joint = [0; 2];
        joint[ego] = action;
        joint[1 - ego] = other;
        (self.play(grain.state & !MISFIT, joint), other)
    }

    /// The generative model. Its calls are counted by those who make them (`Tally`), once for a whole simulation or a whole draw.
    fn play(&mut self, state: u32, joint: [usize; 2]) -> Out {
        tick(1);
        let rng = self.game_rng.as_mut().unwrap_or(&mut self.rng);
        let mut out = self.game.step(state, joint, rng);
        if out.done && self.points.ended == Ended::Token {
            out.obs = [ENDED_OBS; 2];
        }
        out
    }

    /// The grain after a step: the new state, and the other agent's history extended.
    fn successor(&mut self, k: usize, grain: Grain, other_action: usize, out: &Out) -> Grain {
        let other = match self.trees.get_mut(k + 1) {
            Some(below) => below.child(&self.game, grain.other, other_action as u8, out.obs[below.ego]),
            None => NONE,
        };
        Grain { state: out.to | if planted(44) { 0 } else { grain.state & MISFIT }, other }
    }

    // ------------------------------------------------------------ search

    /// `Know::Reach`: whether the agent of tree k can still reach its goal from one of its histories within the steps that are left there.
    /// These are the steps of a simulation without those that lie between the real present and the history.
    fn goal_in_reach(&self, k: usize, node: u32) -> bool {
        let tree = &self.trees[k];
        let n = &tree.nodes[node as usize];
        let present = if planted(30) { 1 } else { self.trees[0].nodes[self.root as usize].len as i64 };
        let left = tree.steps as i64 - (n.len as i64 - present);
        self.game.walk(tree.ego, n.tag).is_some_and(|(cell, _)| self.game.in_reach(cell, self.game.goal_seen(n.obs), left))
    }

    /// The actions that a node still lacks, with their initial values.
    fn expand(&mut self, k: usize, node: u32) {
        let n = self.trees[k].nodes[node as usize];
        let ego = self.trees[k].ego;
        let known = match self.points.know {
            Know::None => None,
            Know::Reach if !planted(32) && !self.goal_in_reach(k, node) => None,
            _ => self.game.known(ego, n.tag, n.obs),
        };
        let tree = &mut self.trees[k];
        let mut sum = 0;
        for a in 0..tree.actions {
            if Tree::present(tree.nodes[node as usize].order).any(|x| x == a) {
                continue;
            }
            tree.add_action(node, a);
            if let Some(known) = &known {
                let at = tree.nodes[node as usize].block as usize * tree.actions + a;
                (tree.value[at], tree.tried[at]) = known[a];
                sum += known[a].1;
            }
        }
        if self.points.prior == Prior::Counted && !planted(13) {
            tree.nodes[node as usize].visits += sum;
        }
    }

    /// UCB1. `best`: the decision, the largest mean return among the actions tried.
    fn choose(&mut self, k: usize, node: u32, best: bool) -> usize {
        if (self.trees[k].nodes[node as usize].order & 15) < self.trees[k].actions as u32 {
            self.expand(k, node);
        }
        let tree = &self.trees[k];
        let n = tree.nodes[node as usize];
        if n.visits == 0 {
            return self.rng.choice(tree.actions);
        }
        let at = n.block as usize * tree.actions;
        let (tried, value) = (&tree.tried[at..at + tree.actions], &tree.value[at..at + tree.actions]);
        let log_n = (n.visits as f64).ln();
        if self.points.order == Order::List || best || planted(6) {
            let mut max_v = f64::NEG_INFINITY;
            let mut max_action = Tree::present(n.order).next().unwrap();
            for a in Tree::present(n.order) {
                if tried[a] == 0 {
                    if best {
                        continue;
                    }
                    return a;
                }
                let v = if best { value[a] } else { value[a] + tree.c * (log_n / tried[a] as f64).sqrt() };
                if v > max_v {
                    max_v = v;
                    max_action = a;
                }
            }
            return max_action;
        }
        // Untried actions and equal bounds: one of them at random.
        let mut max_v = f64::NEG_INFINITY;
        let mut equal = [0; MOST_ACTIONS];
        let mut count = 0;
        for a in 0..tree.actions {
            let v = if tried[a] == 0 { f64::INFINITY } else { value[a] + tree.c * (log_n / tried[a] as f64).sqrt() };
            if v > max_v {
                max_v = v;
                count = 0;
            }
            if v == max_v {
                equal[count] = a;
                count += 1;
            }
        }
        if count == 1 { equal[0] } else { equal[self.rng.choice(count)] }
    }

    /// NESTEDSIMULATION: down the trees along the histories of the grains to tree `target`, and one SIMULATE there.
    fn simulation(&mut self, target: usize) {
        let marked = self.points.leaf == Leaf::Marked;
        let (mut k, mut node) = (0, self.root);
        let grain = loop {
            if marked {
                self.trees[k].mark(node);
            }
            // The code gives the starting history its actions here. The paper's SIMULATE does it itself and returns a rollout from there.
            if (marked || planted(55) && k == target) && self.trees[k].nodes[node as usize].block == NONE {
                self.expand(k, node);
            }
            if self.points.misfit == Misfit::Force {
                self.fill_depleted(k, node);
            }
            let grain = self.draw(k, node);
            if k == target {
                break grain;
            }
            node = grain.other;
            k += 1;
        };
        // The visit of the root counts after its simulation, as in the code; the paper's algorithm never counts it.
        let old = planted(54) && self.points.order == Order::Random;
        self.trees[k].nodes[node as usize].visits += old as u32;
        self.simulate(k, grain, node);
        self.trees[k].nodes[node as usize].visits += !old as u32;
    }

    /// SIMULATE. With `order=random` (the paper) a history gets its visit when its own SIMULATE has returned, so that UCB1 sees completed
    /// simulations only; with `order=list` (the code) as soon as it is reached.
    fn simulate(&mut self, k: usize, start: Grain, root: u32) {
        let (ego, limit) = (self.trees[k].ego, self.trees[k].steps);
        let (mut node, mut grain) = (root, start);
        self.path.clear();
        self.rewards.clear();
        self.reached.clear();
        let at_once = self.points.order == Order::List || planted(54);
        for depth in 0..limit {
            if self.trees[k].nodes[node as usize].block == NONE {
                self.expand(k, node);
                self.rollout(k, node, grain, depth);
                break;
            }
            let action = self.choose(k, node, false);
            let (out, other_action) = self.step(k, grain, action, Act::Soft);
            self.rewards.push(out.r[if planted(18) { 1 - ego } else { ego }]);
            self.path.push((node, action as u8));
            if out.done && self.points.ended == Ended::Drop && !planted(14) {
                break;
            }
            let child = self.trees[k].child(&self.game, node, action as u8, out.obs[ego]);
            let next = self.successor(k, grain, other_action, &out);
            if at_once {
                self.trees[k].nodes[child as usize].visits += 1;
            } else {
                self.reached.push(child);
            }
            self.trees[k].push(child, next);
            if out.done {
                break;
            }
            if self.points.know == Know::Stale {
                // The code moves the rollout policies along, that of the tree's own agent twice.
                let mut joint = [0; 2];
                joint[ego] = action;
                joint[1 - ego] = other_action;
                self.move_stale(k, joint);
                self.move_one(k, action);
            }
            (node, grain) = (child, next);
        }
        for &node in &self.reached {
            self.trees[k].nodes[node as usize].visits += 1;
        }
        self.backup(k);
        // One reward for each step of the game, those of the rollout included.
        let steps = self.rewards.len() as u64;
        self.now().search[k] += steps;
    }

    fn backup(&mut self, k: usize) {
        let gamma = if planted(7) { 1.0 } else { self.gamma };
        let tree = &mut self.trees[k];
        match tree.window {
            None => {
                let mut back = 0.0;
                for i in (0..self.rewards.len()).rev() {
                    back = self.rewards[i] + gamma * back;
                    if let Some(&(node, action)) = self.path.get(i) {
                        tree.learn(node, action as usize, back);
                    }
                }
            }
            Some(window) => {
                for (i, &(node, action)) in self.path.iter().enumerate() {
                    let end = (i + window).min(self.rewards.len());
                    let back = self.rewards[i..end].iter().rev().fold(0.0, |back, r| r + gamma * back);
                    tree.learn(node, action as usize, back);
                }
            }
        }
    }

    /// Both agents by their rollout policies until the episode or the simulation ends. Returns the last state.
    fn rollout(&mut self, k: usize, node: u32, grain: Grain, depth: usize) -> u32 {
        let (ego, limit) = (self.trees[k].ego, self.trees[k].steps);
        let mut state = grain.state & !MISFIT;
        // The runner's cell and the one before, from its own history.
        let mut walk = [None; 2];
        if matches!(self.points.know, Know::Right | Know::Reach) {
            let below = self.trees.get(k + 1).map(|t| t.nodes[grain.other as usize].tag);
            for agent in 0..2 {
                let tag = if agent == ego { Some(self.trees[k].nodes[node as usize].tag) } else { below };
                walk[agent] = tag.and_then(|tag| self.game.walk(agent, tag));
                if planted(12) && walk[agent].is_some() {
                    walk[agent] = self.game.walk(agent, self.game.tag(agent, 0, 0, true));
                }
            }
        }
        for step in depth..limit {
            let mut joint = [0; 2];
            for (agent, slot) in joint.iter_mut().enumerate() {
                let policy = if agent == ego { Some(k) } else { Some(k + 1).filter(|&b| b < self.trees.len()) };
                let at = match self.points.know {
                    Know::None => None,
                    Know::Right => walk[agent],
                    Know::Reach => {
                        // Asked anew at each step, this one counted among those that are left; out of reach the move is random.
                        let left = (limit - if planted(34) { depth } else { step }) as i64;
                        let goal = (state >> 16 & 63) as i64;
                        walk[agent].filter(|&(cell, _)| planted(31) || self.game.in_reach(cell, goal, left))
                    }
                    Know::Stale => policy.filter(|_| self.game.knows(agent)).map(|t| (self.trees[t].stale.0, self.trees[t].stale.1)),
                };
                *slot = match at {
                    Some((cell, before)) => {
                        let cumulative = self.game.shortest(cell, before, state);
                        pick(&mut self.rng, &cumulative)
                    }
                    None => self.rng.choice(self.game.actions(agent)),
                };
            }
            let out = self.play(state, joint);
            self.rewards.push(out.r[ego]);
            state = out.to;
            if out.done {
                break;
            }
            match self.points.know {
                Know::None => {}
                Know::Right | Know::Reach => {
                    for (agent, walk) in walk.iter_mut().enumerate() {
                        if let Some((cell, before)) = walk {
                            (*cell, *before) = (self.game.moved(*cell, joint[agent]), *cell);
                            if planted(35) {
                                (*cell, *before) = (self.game.moved(*cell, joint[agent]), *cell);
                            }
                        }
                    }
                }
                Know::Stale => self.move_stale(k, joint),
            }
        }
        state
    }

    /// `update_rollouts` of the code: the rollout policies of tree k and of the tree below.
    fn move_stale(&mut self, k: usize, joint: [usize; 2]) {
        for agent in 0..2 {
            if agent == self.trees[k].ego {
                self.move_one(k, joint[agent]);
            } else if k + 1 < self.trees.len() {
                self.move_one(k + 1, joint[agent]);
            }
        }
    }

    fn move_one(&mut self, k: usize, action: usize) {
        let ego = self.trees[k].ego;
        if !self.game.knows(ego) {
            return;
        }
        let (cell, before, updates) = &mut self.trees[k].stale;
        if *updates == 0 {
            *cell = self.game.start_of(ego);
        } else {
            *before = *cell;
            *cell = self.game.moved(*cell, action);
        }
        *updates += 1;
    }

    // ------------------------------------------------------------ new particles

    /// Whether a step fits a node: the node's observation, and an episode that goes on.
    fn fits(&self, k: usize, node: u32, out: &Out) -> bool {
        let n = &self.trees[k].nodes[node as usize];
        (out.obs[self.trees[k].ego] == n.obs || planted(1)) && !(out.done && self.points.ended == Ended::Drop && !planted(2))
    }

    /// A grain of `from` taken along the own actions and observations of `line` (the last node first); None when it leaves that line.
    fn follow(&mut self, k: usize, from: u32, line: &[u32], act: Act, check: bool) -> Option<Grain> {
        let mut grain = self.draw(k, from);
        for (before, &to) in line.iter().rev().enumerate() {
            let action = self.trees[k].nodes[to as usize].action as usize;
            let (out, other_action) = self.step(k, grain, action, act);
            let fits = self.fits(k, to, &out);
            if check && !fits {
                let tally = self.now();
                tally.refill[k] += before as u64 + 1;
                tally.misses[k] += 1;
                return None;
            }
            grain = self.successor(k, grain, other_action, &out);
            if !fits {
                grain.state |= MISFIT;
            }
        }
        self.now().refill[k] += line.len() as u64;
        Some(grain)
    }

    /// `wanted` new particles for a node, each of them fitting its whole history: from the belief one step back; if nothing there fits,
    /// from further back, at last from b0. The other agent always acts by the law of the tree below. What cannot be made within the limits is
    /// missing and counted; nothing takes its place. A node without any particle is a lost belief.
    fn refill_back(&mut self, k: usize, node: u32, wanted: usize) {
        let mut line = vec![node];
        while self.trees[k].nodes[*line.last().unwrap() as usize].len > 1 {
            line.push(self.trees[k].nodes[*line.last().unwrap() as usize].parent);
        }
        let last = line.len() - 1;
        self.now().asked[k] += wanted as u64;
        let mut made = 0;
        let stages = (1..=last).map(|back| (back, Act::Soft)).chain(planted(49).then_some((last, Act::Flat)));
        for (back, act) in stages {
            let from = line[back];
            if self.is_bare(k, from) {
                continue;
            }
            let limit = self.patience[(back == last) as usize];
            let mut misses = 0;
            while made < wanted && misses < limit {
                // `Law::Root`: the code's temperature until 1,000 draws have failed.
                let act = if act == Act::Soft && self.points.law == Law::Root && misses < RETRY_LIMIT as u32 { Act::Rooted } else { act };
                let Some(grain) = self.follow(k, from, &line[..back], act, true) else {
                    misses += 1;
                    continue;
                };
                self.trees[k].push(node, grain);
                made += 1;
                misses = 0;
                let tally = self.now();
                tally.made[k] += 1;
                tally.back += (back > 1) as u64;
            }
            if made == wanted {
                return;
            }
        }
        if !planted(51) {
            self.now().missing[k] += (wanted - made) as u64;
        }
        if self.trees[k].nodes[node as usize].size == 0 {
            if planted(50) {
                let back = (1..=last).find(|&back| !self.is_bare(k, line[back])).unwrap();
                let grain = self.follow(k, line[back], &line[..back], Act::Soft, false).unwrap();
                self.trees[k].push(node, grain);
                return;
            }
            self.now().lost += 1;
            self.lost = true;
        }
    }

    /// `_handle_depleted_node`
    fn fill_depleted(&mut self, k: usize, node: u32) {
        let size = self.trees[k].nodes[node as usize].size as usize;
        if !self.draws_prior(k, node) && (size == 0 || (size < self.extra && k == 0)) {
            self.refilling = true;
            self.refill_code(k, node, self.extra as i64, self.fail_limit, true);
            self.refilling = false;
        }
    }

    /// `_reinvigorate_belief`
    fn refill_code(&mut self, k: usize, node: u32, target: i64, fail_limit: usize, recurse: bool) {
        let n = self.trees[k].nodes[node as usize];
        if n.len == 0 || target < n.size as i64 {
            return;
        }
        if recurse && n.len > 1 && self.is_bare(k, n.parent) {
            self.refill_code(k, n.parent, target, 1, false);
        }
        self.reject(k, node, target - n.size as i64, fail_limit, false);
        let size = self.trees[k].nodes[node as usize].size as i64;
        if size < target {
            self.reject(k, node, target - size, fail_limit, true);
        }
    }

    /// `_rejection_sample`
    fn reject(&mut self, k: usize, node: u32, wanted: i64, fail_limit: usize, force: bool) {
        let parent = self.trees[k].nodes[node as usize].parent;
        let action = self.trees[k].nodes[node as usize].action as usize;
        let (mut made, mut retry, mut contradict) = (0, 0, 0);
        while made < wanted && retry < fail_limit * RETRY_LIMIT {
            let act = if self.points.law == Law::Root && retry < RETRY_LIMIT { Act::Rooted } else { Act::Soft };
            let grain = self.draw(k, parent);
            let (out, other_action) = self.step(k, grain, action, act);
            let fits = self.fits(k, node, &out);
            if !fits && !force {
                retry += 1;
                continue;
            }
            let mut next = self.successor(k, grain, other_action, &out);
            if out.obs[self.trees[k].ego] != self.trees[k].nodes[node as usize].obs {
                next.state |= MISFIT;
            }
            self.trees[k].push(node, next);
            contradict += !fits as u64;
            made += 1;
        }
        // One step of the game for each draw.
        let (made, misses) = (made as u64, retry as u64);
        let tally = self.now();
        tally.refill[k] += made + misses;
        tally.made[k] += made;
        tally.misses[k] += misses;
        tally.forced += if force { made } else { 0 };
        tally.contradict += contradict;
    }

    /// The new particles of the histories of one tree, each with its weight X.
    fn refill(&mut self, k: usize, histories: &[(u32, f64)]) {
        let full = (self.sims + self.extra) as f64;
        let extra = self.sims as f64 / self.points.k;
        self.refilling = true;
        for &(node, x) in histories {
            if self.points.leaf == Leaf::Marked {
                self.trees[k].mark(node);
            }
            let size = self.trees[k].nodes[node as usize].size as i64;
            let up_to = (x * full).ceil() as i64;
            // Sums of shares may exceed a whole number by a rounding error.
            let more = ((if planted(4) { 1.0 } else { x }) * extra - 1e-9).ceil() as i64;
            let new = match self.points.count {
                Count::Add => more,
                Count::Fill => up_to - if planted(36) { 2 * size } else { size },
                Count::Twice => up_to - 2 * size,
            };
            match self.points.misfit {
                Misfit::Force => self.refill_code(k, node, size + new, self.fail_limit, true),
                Misfit::Back => {
                    let new = if size == 0 { new.max(1) } else { new.max(0) };
                    if new > 0 {
                        self.refill_back(k, node, new as usize);
                    }
                }
            }
        }
        self.refilling = false;
        let grains = histories.iter().map(|&(node, _)| self.trees[k].nodes[node as usize].size as u64).sum();
        let tally = self.now();
        tally.nodes[k] = histories.len() as u64;
        tally.grains[k] = grains;
    }

    /// Eq. 1: the weights of the histories of the tree below, in the order in which they are first met.
    pub fn weights(&mut self, k: usize, histories: &[(u32, f64)]) -> Vec<(u32, f64)> {
        let mut out: Vec<(u32, f64)> = vec![];
        let mut index: FxHashMap<u32, usize> = FxHashMap::default();
        for &(node, x) in histories {
            let belief = self.trees[k].belief(node);
            let size = belief.len() as f64;
            let mut counts: Vec<(u32, f64)> = vec![];
            let mut place: FxHashMap<u32, usize> = FxHashMap::default();
            for grain in belief.iter() {
                let at = *place.entry(grain.other).or_insert_with(|| {
                    counts.push((grain.other, 0.0));
                    counts.len() - 1
                });
                counts[at].1 += 1.0;
            }
            for (history, count) in counts {
                let at = *index.entry(history).or_insert_with(|| {
                    out.push((history, 0.0));
                    out.len() - 1
                });
                out[at].1 += x * (count / size);
            }
        }
        if planted(11) {
            let n = out.len() as f64;
            out.iter_mut().for_each(|h| h.1 = 1.0 / n);
        }
        out
    }

    /// The code's `_prune` clears the particles of the histories two steps back, and no more.
    fn clear_old(&mut self, k: usize, len: u8) {
        if len < 4 {
            return;
        }
        let tree = &mut self.trees[k];
        for n in tree.nodes.iter_mut().filter(|n| n.len == len - 2) {
            if n.last == ROOTED {
                tree.beliefs[n.first as usize].clear();
            } else {
                (n.first, n.last) = (NONE, NONE);
            }
            n.size = 0;
        }
    }

    /// Removes the histories that can no longer be met: in each tree stay the histories of `now` (X > 0) with what hangs below them,
    /// the histories that a grain above refers to, and all that lead to these.
    fn compact(&mut self, now: &[Vec<(u32, f64)>]) {
        let fresh = self.points.old == Old::Fresh;
        for k in 0..self.trees.len() {
            let count = self.trees[k].nodes.len();
            let mut stay = vec![false; count];
            if k > 0 {
                self.trees[k - 1].each_grain(|g| stay[g.other as usize] = true);
            }
            let mut below = vec![0u8; count];
            for &(node, _) in &now[k] {
                below[node as usize] = 2;
                stay[node as usize] = true;
            }
            let tree = &mut self.trees[k];
            for id in 1..count {
                let n = &tree.nodes[id];
                if below[id] == 0 && below[n.parent as usize] > 0 {
                    below[id] = 1;
                    // With `leaf=marked` a node without visits can stand inside the tree: its list of actions says so.
                    stay[id] |= !fresh && (n.visits > 0 || n.size > 0 || n.block != NONE && !planted(26));
                }
            }
            for id in (1..count).rev() {
                if stay[id] {
                    stay[tree.nodes[id].parent as usize] = true;
                }
            }
            stay[0] = true;
            let mut renamed = vec![NONE; count];
            let (mut tried, mut value, mut grains, mut beliefs) = (vec![], vec![], vec![], vec![]);
            let mut next = 0;
            for id in 0..count {
                if !stay[id] {
                    continue;
                }
                let mut n = tree.nodes[id];
                if id > 0 {
                    n.parent = renamed[n.parent as usize];
                }
                if fresh && below[id] == 2 {
                    (n.visits, n.block, n.order) = (0, NONE, 0);
                } else if n.block != NONE {
                    let at = n.block as usize * tree.actions;
                    n.block = (tried.len() / tree.actions) as u32;
                    tried.extend_from_slice(&tree.tried[at..at + tree.actions]);
                    value.extend_from_slice(&tree.value[at..at + tree.actions]);
                }
                if n.last == ROOTED {
                    beliefs.push(std::mem::take(&mut tree.beliefs[n.first as usize]));
                    n.first = beliefs.len() as u32 - 1;
                } else if n.last != NONE {
                    let mut at = n.first;
                    n.first = grains.len() as u32;
                    while at != NONE {
                        let (grain, after) = tree.grains[at as usize];
                        grains.push((grain, if after == NONE { NONE } else { grains.len() as u32 + 1 }));
                        at = after;
                    }
                    n.last = grains.len() as u32 - 1;
                }
                tree.nodes[next] = n;
                renamed[id] = next as u32;
                next += 1;
            }
            tree.nodes.truncate(next);
            (tree.tried, tree.value, tree.grains, tree.beliefs) = (tried, value, grains, beliefs);
            tree.index((next * 4).next_power_of_two().max(1024));
            if k == 0 {
                self.root = renamed[self.root as usize];
            } else if !planted(10) {
                self.trees[k - 1].each_grain(|g| g.other = renamed[g.other as usize]);
            }
        }
    }

    // ------------------------------------------------------------ the agent

    /// The start of the episode: the top agent's first observation (NULL_OBS where the game gives none).
    pub fn begin(&mut self, obs: u32) {
        assert!(!self.started);
        self.started = true;
        self.root = self.trees[0].child(&self.game, 0, NULL_ACTION, obs);
        if self.points.start == Start::Prior {
            return;
        }
        let mut now = vec![(self.root, 1.0)];
        for k in 0..self.trees.len() {
            for &(node, x) in &now {
                let obs = self.trees[k].nodes[node as usize].obs;
                for _ in 0..(x * self.sims as f64).ceil() as usize {
                    tick(1);
                    let grain = self.first(k, obs);
                    self.trees[k].push(node, grain);
                }
            }
            if k + 1 < self.trees.len() {
                now = self.weights(k, &now);
            }
        }
    }

    /// SEARCH: M simulations in each tree, the lowest first. Returns the action of the largest mean return. Never after a lost belief.
    pub fn search(&mut self) -> usize {
        assert!(self.started && !self.lost);
        for target in (0..self.trees.len()).rev() {
            for _ in 0..self.sims {
                self.simulation(target);
            }
        }
        self.note_bytes();
        self.choose(0, self.root, true)
    }

    /// (action, mean return) of the top agent's actions that were tried.
    pub fn values(&self) -> Vec<(usize, f64)> {
        let tree = &self.trees[0];
        let order = tree.nodes[self.root as usize].order;
        Tree::present(order).map(|a| (a, tree.action(self.root, a))).filter(|(_, (n, _))| *n > 0).map(|(a, (_, v))| (a, v)).collect()
    }

    /// After a real step: weights and new particles from the top tree down, then histories with X = 0 leave the trees. It ends at a lost belief
    /// (`lost`).
    pub fn update(&mut self, action: usize, obs: u32) {
        assert!(self.started);
        self.tally.push(Tally::new(self.trees.len()));
        self.root = self.trees[0].child(&self.game, self.root, action as u8, obs);
        let len = self.trees[0].nodes[self.root as usize].len;
        let mut now = vec![(self.root, 1.0)];
        let mut all = vec![];
        for k in 0..self.trees.len() {
            if self.points.prune == Prune::Never {
                self.clear_old(k, len);
            }
            let filled = now.iter().all(|&(node, _)| self.trees[k].nodes[node as usize].size > 0);
            let early = (planted(15) && k + 1 < self.trees.len() && filled).then(|| self.weights(k, &now));
            self.refill(k, &now);
            if self.lost {
                self.note_bytes();
                return;
            }
            let next = if k + 1 < self.trees.len() { early.unwrap_or_else(|| self.weights(k, &now)) } else { vec![] };
            all.push(std::mem::replace(&mut now, next));
        }
        self.note_bytes();
        if self.points.prune == Prune::Real {
            self.compact(&all);
        }
    }

    /// The share of the particles at the real history that contradict it (0 unless forced).
    pub fn contradicting_share(&mut self) -> f64 {
        let belief = self.trees[0].belief(self.root);
        if belief.is_empty() {
            return 1.0;
        }
        belief.iter().filter(|g| g.state & MISFIT != 0).count() as f64 / belief.len() as f64
    }

    fn note_bytes(&mut self) {
        if self.measure {
            let bytes: usize = aside(|| {
                tick(1 << 20);
                self.trees.iter().map(Tree::bytes).sum()
            });
            self.most_bytes = self.most_bytes.max(bytes);
        }
    }

    /// The law of the agent of tree k at one of its histories, as the tree above sees it.
    pub fn law(&self, k: usize, history: u32) -> Vec<f64> {
        let tree = &self.trees[k];
        let node = &tree.nodes[history as usize];
        if node.visits == 0 || node.block == NONE {
            return vec![1.0 / tree.actions as f64; tree.actions];
        }
        let at = node.block as usize * tree.actions;
        let mut out = vec![0.0; tree.actions];
        soft(&tree.tried[at..at + tree.actions], (node.visits as f64).sqrt(), false, &mut out);
        let total = out[tree.actions - 1];
        for a in (1..tree.actions).rev() {
            out[a] -= out[a - 1];
        }
        out.iter().map(|p| p / total).collect()
    }

    /// The grains of a node; at the start of the episode `count` draws from b0.
    pub fn grains(&mut self, k: usize, node: u32, count: usize) -> Vec<Grain> {
        if self.draws_prior(k, node) {
            return (0..count).map(|_| self.draw(k, node)).collect();
        }
        self.trees[k].belief(node).iter().map(|g| Grain { state: g.state & !MISFIT, other: g.other }).collect()
    }
}

/// Cumulative weights of exp(N(ha) / root), the largest exponent subtracted; with `flat` the public code's root of the visits.
fn soft(tried: &[u32], root: f64, flat: bool, out: &mut [f64]) {
    let mut max = f64::NEG_INFINITY;
    for (w, &n) in out.iter_mut().zip(tried) {
        *w = if flat { (n as f64).sqrt() / root } else { n as f64 / root };
        max = if *w > max { *w } else { max };
    }
    let mut total = 0.0;
    for w in out.iter_mut() {
        total += (*w - max).exp();
        *w = total;
    }
}

/// One draw by cumulative weights, as `random.choices(cum_weights=...)` makes it.
pub fn pick(rng: &mut PyRandom, cumulative: &[f64]) -> usize {
    let last = cumulative.len() - 1;
    let x = rng.random() * cumulative[last];
    cumulative[..last].iter().position(|&c| c > x).unwrap_or(last)
}

#[cfg(test)]
#[path = "nested_tests.rs"]
pub mod tests;
