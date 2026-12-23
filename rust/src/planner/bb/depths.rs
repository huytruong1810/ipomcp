//! The search of 2017 for an agent i that does not know how deep the other agent thinks: one level after the other.
//!
//! Agent i's belief gives the weight p_k to "the other agent thinks at level k", for k = 0, 1, 2, ... without an end. For K = 0, 1, 2, ... this search takes
//! the levels 0 to K, solves the models that it meets, and asks after agent i's move for these levels: does it stay the best one whatever the other agent
//! does if it thinks deeper than K? If so, the search ends, else the next level is added. Solved models stay solved; agent i's own search begins anew,
//! because every belief of it has changed.
//!
//! The question is asked as sharply as the bounds allow. For the move x and each rival b the lower end of value(x) - value(b) is
//!
//!     what x and then agent i's plan return against the levels 0 to K  -  the upper value of b against them
//!       +  weight of the deeper levels * the smallest (what the same plan returns  -  the most that b can return) for any behavior of the other agent,
//!
//! the other agent's first move being the same in both returns for each thing that it may have seen at the start. After steps of a game the behavior may
//! also choose how likely it is that agent i saw what it has seen.

use super::*;
use crate::planner::depth::{Prior, Problem, Start as Game};

/// In `Engine::inner`: a belief over models of all levels.
pub const ALL: usize = usize::MAX;
/// Bits of a number within its place.
const NUMBER: u32 = 26;
/// The deepest level that can be added: 63 places, of both agents at each level, and one for agent i's own beliefs.
pub const DEEPEST: usize = 30;

pub fn pack(m: Id) -> u32 {
    debug_assert!(m.k < 1 << NUMBER);
    (m.level as u32) << NUMBER | m.k
}

pub fn unpack(other: u32) -> Id {
    Id { level: (other >> NUMBER) as usize, k: other & ((1 << NUMBER) - 1) }
}

/// Where agent i's own search goes on: the largest upper value among the actions that are neither dropped nor closed; of equal ones the widest. None: 255.
pub fn next(plan: &Plan, h: &History) -> u8 {
    let open = bits(every(plan.n) & !h.dropped).filter(|&a| h.q[a].1 - h.q[a].0 > plan.epsilon);
    open.reduce(|x, a| if (h.q[a].1, h.q[a].1 - h.q[a].0) > (h.q[x].1, h.q[x].1 - h.q[x].0) { a } else { x }).map_or(255, |a| a as u8)
}

/// How this search goes about the levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// A level is given up as soon as its search has found the best action for the levels so far and the question has the answer no.
    Once,
    /// The search of a level goes on, also for the lead of the best action, as long as the answer may still become yes.
    On,
    /// The same, but the levels 0 to K are taken at once: what it would cost if somebody told how many levels are needed.
    Told(usize),
    /// The levels 0 to K by enumeration.
    Exact(usize),
    /// No question: the values of all actions for the levels 0 to k and for level k alone, for every k up to K. The measure of all other ways.
    Values(usize),
    /// No question: what the minds at the start do at the levels 1 to K, over this many steps.
    Repeats(usize, usize),
}

impl Way {
    pub fn named(name: &str) -> Option<Way> {
        let level = |text: &str| text.parse::<usize>().ok().filter(|&k| k <= DEEPEST);
        match name {
            "bb-once" => Some(Way::Once),
            "bb-on" => Some(Way::On),
            _ => {
                let (kind, number) = name.rsplit_once('-')?;
                match kind {
                    "bb-told" => level(number).map(Way::Told),
                    "exact" => level(number).map(Way::Exact),
                    "values" => level(number).map(Way::Values),
                    _ => kind.strip_prefix("repeats-").and_then(level).zip(level(number)).map(|(k, steps)| Way::Repeats(k, steps)),
                }
            }
        }
    }
}

/// The question at a root: by pair of own actions `[x * n + b]` the lower end of value(x) - value(b), and the largest that it can become.
struct Answer {
    least: Vec<f64>,
    most: Vec<f64>,
    /// The action that is best whatever the deeper levels do, or whether more of them have to be added before there can be one.
    proven: Option<usize>,
    hopeless: bool,
}

/// The behaviors met so far (`Judge::behavior`).
#[derive(Default)]
struct Behaviors {
    /// By place, model, steps and states its number.
    done: FxHashMap<(u32, u32, u32, Vec<u32>), u32>,
    /// (action, (observation, number afterwards)...) for each best action.
    numbers: FxHashMap<Vec<(usize, Vec<(u32, u32)>)>, u32>,
}

struct Levels<'a> {
    engine: Engine,
    problem: &'a Problem,
    prior: &'a Prior,
    /// The models at the start by agent, level and what the agent sees.
    minds: FxHashMap<(usize, usize, u32), u32>,
    /// By level the atoms of agent i's belief if the other agent is at this level for sure, times the probability of what agent i has seen.
    parts: Vec<Vec<Atom>>,
    /// By state at the start and own action the most that agent i can still get from there on, by the other agent's first action, times the probability.
    above: FxHashMap<(u32, usize), Rc<[f64]>>,
}

/// For one plan of agent i: by (history, own action, state) what it returns against each action now and the worst later.
type Worst = FxHashMap<(u32, u8, u32), Rc<[f64]>>;

impl Levels<'_> {
    fn new<'a>(problem: &'a Problem, prior: &'a Prior, rules: Rules, limit: u64) -> Levels<'a> {
        let physics = &problem.physics;
        let mut engine = Engine::new(physics.clone(), 2, problem.horizon, rules, limit);
        let places = 2 * DEEPEST + 3;
        engine.levels = (0..places).map(|place| Level::new(physics, place % 2, 0)).collect();
        // Level k of an agent holds level k - 1 of the other one.
        let inside = |place: usize| if place + 1 == places { ALL } else if place < 2 { 0 } else { 2 * (place / 2 - 1) + 1 - place % 2 };
        engine.inner = Some((0..places).map(inside).collect());
        engine.steps = [0, 1].map(|agent| Steps::new(physics, agent, true));
        engine.work = vec![Work::default(); places];
        engine.starts = vec![FxHashMap::default(); places];
        engine.values = vec![FxHashMap::default(); places];
        engine.graphs = (0..places).map(|_| Tree::default()).collect();
        engine.scratch = (0..places).map(|_| Scratch::default()).collect();
        engine.held = true;
        Levels { engine, problem, prior, minds: FxHashMap::default(), parts: Vec::new(), above: FxHashMap::default() }
    }

    fn top(&self) -> usize {
        self.engine.levels.len() - 1
    }

    /// The model of an agent at a level that sees `view` at the start.
    fn mind(&mut self, game: &Game, agent: usize, level: usize, view: u32) -> Id {
        let place = 2 * level + agent;
        if level == 0 {
            return Id { level: place, k: 0 };
        }
        if let Some(&k) = self.minds.get(&(agent, level, view)) {
            return Id { level: place, k };
        }
        let atoms: Vec<Atom> = game.belief(agent, view).into_iter().map(|(state, other, mass)| Atom { state, other: self.mind(game, 1 - agent, level - 1, other).k, mass }).collect();
        let k = self.engine.levels[place].one(&atoms, self.engine.rules.merge);
        self.minds.insert((agent, level, view), k);
        Id { level: place, k }
    }

    /// The belief after `a` and `o`, and the probability of `o`; none if it is impossible.
    fn stepped(&mut self, m: Id, a: usize, o: u32) -> Result<Option<(Id, f64)>, Error> {
        let e = &mut self.engine;
        let mut x = std::mem::take(&mut e.scratch[m.level]);
        let rows = e.pour(&mut x, m, a, Some(o))?;
        e.count(m.level, HISTORY, rows)?;
        let next = if x.seen.is_empty() { None } else { Some((x.belief(o, false)?, e.keep(m.level, &x, o, false))) };
        e.scratch[m.level] = x;
        Ok(next.map(|(p, k)| {
            e.formed(Id { level: m.level, k }, HISTORY);
            (Id { level: m.level, k }, p)
        }))
    }

    /// Adds the next level to `parts`.
    fn add(&mut self) -> Result<(), Error> {
        let (level, top, game) = (self.parts.len(), self.top(), self.problem.start.clone());
        let mut atoms = Vec::new();
        if self.prior.weight(level) > 0.0 {
            for (state, view, mass) in game.belief(0, self.problem.view) {
                atoms.push(Atom { state, other: pack(self.mind(&game, 1, level, view)), mass });
            }
        }
        if !atoms.is_empty() && !self.problem.history.is_empty() {
            let mut now = Some((Id { level: top, k: self.engine.levels[top].one(&atoms, self.engine.rules.merge) }, 1.0));
            for &(a, o) in &self.problem.history {
                let Some((m, p)) = now else { break };
                let o = self.engine.steps[0].place(o).expect("an observation of the agent");
                now = self.stepped(m, a, o)?.map(|(next, q)| (next, p * q));
            }
            atoms = now.map_or(Vec::new(), |(m, p)| self.engine.mind(m).atoms.iter().map(|x| Atom { mass: x.mass * p, ..*x }).collect());
        }
        self.parts.push(atoms);
        Ok(())
    }

    /// Agent i's belief over the levels so far, with their weights; not divided by anything.
    fn root(&mut self) -> Id {
        let (top, merge) = (self.top(), self.engine.rules.merge);
        let mut atoms: Vec<Atom> = Vec::new();
        for (level, part) in self.parts.iter().enumerate() {
            let weight = self.prior.weight(level);
            atoms.extend(part.iter().map(|x| Atom { mass: x.mass * weight, ..*x }));
        }
        // Models that turn random when they are refuted may meet level 0 or each other.
        let mut places: FxHashMap<(u32, u32), usize> = FxHashMap::default();
        let mut one: Vec<Atom> = Vec::new();
        for x in atoms {
            match places.get(&(x.state, x.other)) {
                Some(&k) => one[k].mass += x.mass,
                None => {
                    places.insert((x.state, x.other), one.len());
                    one.push(x);
                }
            }
        }
        Id { level: top, k: self.engine.levels[top].one(&one, merge) }
    }

    // ------------------------------------------------------------ the question

    fn look(&mut self, numbers: usize) {
        let top = self.top();
        self.engine.work[top].lookups += numbers as u64;
        self.engine.looks += numbers as u64;
    }

    /// What the plan that the search holds for `a` returns at least against the levels so far.
    fn planned(&mut self, t: &Tree, k: usize, a: usize, known: &mut FxHashMap<(u32, u8), f64>) -> Result<f64, Error> {
        let h = &t.nodes[k];
        if h.opened >> a & 1 == 0 {
            return Ok(h.q[a].0);
        }
        if let Some(&x) = known.get(&(k as u32, a as u8)) {
            return Ok(x);
        }
        let mut x = self.engine.reward(h.model, a)?;
        if h.r > 1 {
            for branch in h.branches[a].range() {
                let Branch { child, p, .. } = t.branches[branch];
                x += self.engine.gamma * p * self.planned(t, child as usize, act(&t.nodes[child as usize], self.engine.plans[0].n), known)?;
            }
            self.engine.read(h.model.level, h.branches[a].len());
        }
        known.insert((k as u32, a as u8), x);
        Ok(x)
    }

    /// What the same plan returns from a state, by the other agent's action now and against the worst later.
    fn worst(&mut self, t: &Tree, k: usize, a: usize, s: u32, known: &mut Worst) -> Rc<[f64]> {
        if let Some(x) = known.get(&(k as u32, a as u8, s)) {
            return x.clone();
        }
        let (h, others, names) = (&t.nodes[k], self.engine.side[0].others, self.engine.physics.all_observations(0));
        let x: Rc<[f64]> = if h.opened >> a & 1 == 0 {
            self.look(others);
            self.engine.side[0].pair(h.r, s).lo[a * others..(a + 1) * others].into()
        } else {
            let mut row = Vec::with_capacity(others);
            for b in 0..others {
                let event = self.engine.side[0].event(s, a, b);
                let mut later = 0.0;
                for x in event.next.iter().filter(|_| h.r > 1) {
                    for &(o, l) in x.own.iter().filter(|x| x.1 > 0.0) {
                        // Level 0 can do everything, so every observation that is possible at all has a history.
                        let branch = h.branches[a].range().find(|&branch| names[t.branches[branch].seen as usize] == o).expect("a history for every observation");
                        let child = t.branches[branch].child as usize;
                        let low = self.worst(t, child, act(&t.nodes[child], self.engine.plans[0].n), x.to, known);
                        self.look(1);
                        later += x.p * l * low.iter().copied().fold(f64::INFINITY, min);
                    }
                }
                self.look(1);
                row.push(event.reward + self.engine.gamma * later);
            }
            row.into()
        };
        known.insert((k as u32, a as u8, s), x.clone());
        x
    }

    /// The part of a deeper level in value(x) - value(b), for a weight of 1: the lower end for the plan of the search.
    fn gap(&mut self, t: &Tree, x: usize, b: usize, known: &mut Worst) -> f64 {
        let (start, others) = (self.problem.start.belief(0, self.problem.view), self.engine.side[0].others);
        let mut by_view: Vec<(u32, Vec<f64>)> = Vec::new();
        let mut ahead: FxHashMap<(usize, u32), f64> = FxHashMap::default();
        for (s, view, p) in start {
            let row = self.before(t, 0, s, x, b, known, &mut ahead);
            self.look(others);
            let k = by_view.iter().position(|v| v.0 == view).unwrap_or_else(|| {
                by_view.push((view, vec![0.0; others]));
                by_view.len() - 1
            });
            by_view[k].1.iter_mut().zip(row).for_each(|(sum, v)| *sum += p * v);
        }
        by_view.iter().map(|v| v.1.iter().copied().fold(f64::INFINITY, min)).sum()
    }

    /// The same from a state before the own step `step` on, by the other agent's action now: times the probability of what agent i has seen since.
    fn before(&mut self, t: &Tree, step: usize, s: u32, x: usize, b: usize, known: &mut Worst, ahead: &mut FxHashMap<(usize, u32), f64>) -> Vec<f64> {
        let others = self.engine.side[0].others;
        if step == self.problem.history.len() {
            let low = self.worst(t, t.root, x, s, known);
            let high = match self.above.get(&(s, b)) {
                Some(high) => high.clone(),
                None => {
                    self.look(others);
                    let high: Rc<[f64]> = self.engine.side[0].pair(self.problem.horizon, s).up[b * others..(b + 1) * others].into();
                    self.above.insert((s, b), high.clone());
                    high
                }
            };
            return low.iter().zip(high.iter()).map(|(low, high)| low - high).collect();
        }
        let (a, o) = self.problem.history[step];
        let mut row = Vec::with_capacity(others);
        for c in 0..others {
            let event = self.engine.side[0].event(s, a, c);
            let mut sum = 0.0;
            for next in event.next.iter() {
                let l = next.own.iter().find(|z| z.0 == o).map_or(0.0, |z| z.1);
                if l > 0.0 {
                    let later = match ahead.get(&(step + 1, next.to)) {
                        Some(&later) => later,
                        None => {
                            let later = self.before(t, step + 1, next.to, x, b, known, ahead).into_iter().fold(f64::INFINITY, min);
                            ahead.insert((step + 1, next.to), later);
                            later
                        }
                    };
                    self.look(1);
                    sum += next.p * l * later;
                }
            }
            row.push(sum);
        }
        row
    }

    /// The answer at the bounds of now for the weight `left` of the deeper levels. Actions that are beaten for sure are dropped.
    fn ask(&mut self, t: &mut Tree, left: f64) -> Result<Answer, Error> {
        let n = self.engine.plans[0].n;
        let (mut plans, mut known) = (FxHashMap::default(), Worst::default());
        let mut answer = Answer { least: vec![0.0; n * n], most: vec![0.0; n * n], proven: None, hopeless: false };
        for x in bits(every(n) & !t.nodes[t.root].dropped) {
            let low = self.planned(t, t.root, x, &mut plans)?;
            for b in (0..n).filter(|&b| b != x) {
                let gap = if left > 0.0 { left * self.gap(t, x, b, &mut known) } else { 0.0 };
                let q = &t.nodes[t.root].q;
                answer.least[x * n + b] = low - q[b].1 + gap;
                answer.most[x * n + b] = q[x].1 - q[b].0 + gap;
            }
        }
        // An action is out as soon as one that is left beats it whatever the deeper levels do. What beats that one later also beats all that it has beaten.
        let plan = self.engine.plans[0];
        let root = &mut t.nodes[t.root];
        // The exact solver takes actions as equally good within this; rounding is allowed for on the other side.
        let size = root.q[..n].iter().map(|q| max(q.0.abs(), q.1.abs())).fold(1.0, max);
        let sure = |x: f64| x >= -TIE_TOLERANCE * size + plan.rounding;
        for b in 0..n {
            let kept = every(n) & !root.dropped;
            if kept >> b & 1 == 1 && bits(kept).any(|x| x != b && sure(answer.least[x * n + b])) {
                root.dropped |= 1 << b;
            }
        }
        let kept = every(n) & !root.dropped;
        root.choice = next(&plan, root);
        answer.proven = (kept.count_ones() == 1).then(|| kept.trailing_zeros() as usize);
        // However the bounds of these levels close, none can still be proven better than all others.
        answer.hopeless = bits(kept).all(|x| bits(kept).any(|b| b != x && !sure(answer.most[x * n + b])));
        self.engine.read(self.top(), 2 * n * n);
        self.engine.check()?;
        Ok(answer)
    }

    /// Agent i's search over the levels so far, up to the answer.
    fn search(&mut self, left: f64, once: bool, last: &mut Option<Vec<(f64, f64)>>) -> Result<Answer, Error> {
        let m = self.root();
        let mut t = self.engine.plant(m, false)?;
        // Asking takes work too. It is asked when the best action for these levels is known, after 1, 2, 4, 8, ... rounds, and when all bounds are closed.
        let (mut ended_before, mut next_time) = (false, 1);
        let found = loop {
            let ended = self.engine.ended(&t)?;
            if ended && !ended_before || t.rounds >= next_time || t.nodes[t.root].choice == 255 {
                (ended_before, next_time) = (ended, 2 * t.rounds.max(1));
                let answer = self.ask(&mut t, left)?;
                if answer.proven.is_some() || ended && (once || answer.hopeless) || t.nodes[t.root].choice == 255 {
                    break answer;
                }
            }
            self.engine.round(&mut t)?;
        };
        self.engine.finish(&t)?;
        *last = Some(t.nodes[t.root].q[..self.engine.plans[0].n].to_vec());
        let top = self.top();
        self.engine.graphs[top] = t;
        Ok(found)
    }

    /// The bounds of all actions at a belief of agent i, each search going on until all of them are closed.
    fn closed(&mut self, m: Id) -> Result<J, Error> {
        let mut t = self.engine.plant(m, false)?;
        while t.nodes[t.root].choice != 255 {
            self.engine.round(&mut t)?;
        }
        self.engine.finish(&t)?;
        let (top, n) = (self.top(), self.engine.plans[0].n);
        let found = t.nodes[t.root].q[..n].iter().map(|q| 0.5 * (q.0 + q.1)).collect::<Vec<_>>();
        self.engine.graphs[top] = t;
        Ok(J::from(found))
    }

    /// `Way::Values`: rows by level; the values are not divided by the probability of what agent i has seen, which stands beside them by level.
    fn all_values(&mut self, last: usize, row: &mut Map<String, J>) -> Result<(), Error> {
        let (mut mixed, mut alone, mut seen) = (Vec::new(), Vec::new(), Vec::new());
        for level in 0..=last {
            self.add()?;
            let one = std::mem::take(&mut self.parts[level]);
            seen.push(one.iter().map(|x| x.mass).sum::<f64>());
            row.insert("seen_by_level".into(), J::from(seen.clone()));
            let (top, merge) = (self.top(), self.engine.rules.merge);
            let k = (!one.is_empty()).then(|| self.engine.levels[top].one(&one, merge));
            self.parts[level] = one;
            alone.push(k.map_or(Ok(J::Null), |k| self.closed(Id { level: top, k }))?);
            row.insert("values_by_level".into(), J::from(alone.clone()));
            let root = self.root();
            mixed.push(json!({"values": self.closed(root)?, "left": self.prior.from(level + 1), "work": self.engine.spent + self.engine.looks}));
            row.insert("mixed".into(), J::from(mixed.clone()));
        }
        Ok(())
    }

    /// `Judge::behavior` for a model of this engine.
    fn behavior(&mut self, known: &mut Behaviors, m: Id, states: &[u32], r: usize) -> Result<u32, Error> {
        if m.k == 0 || r == 0 {
            return Ok((r > 0) as u32);
        }
        if let Some(&id) = known.done.get(&(m.level as u32, m.k, r as u32, states.to_vec())) {
            return Ok(id);
        }
        let (physics, me) = (self.problem.physics.clone(), self.engine.agent(m));
        let (law, mut acts) = (self.engine.law(m)?, Vec::new());
        for b in bits(law) {
            // By what it may see, the states where it may then be.
            let mut then: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
            for &s in states.iter().filter(|_| r > 1) {
                for a in 0..physics.n_actions(1 - me) {
                    let joint = if me == 0 { [b, a] } else { [a, b] };
                    for t in physics.transition(s, joint).iter().filter(|t| t.p > 0.0 && !physics.terminal(t.to)) {
                        physics.observe(t.to, joint, me).iter().filter(|x| x.1 > 0.0).for_each(|x| then.entry(x.0).or_default().push(t.to));
                    }
                }
            }
            let mut seen = Vec::new();
            for (o, mut states) in then {
                states.sort_unstable();
                states.dedup();
                let place = self.engine.steps[me].place(o).expect("an observation of the agent");
                let next = match self.engine.successor(m, b, place, MODEL) {
                    Err(Error::Unsupported(_)) => 0,
                    next => next?,
                };
                seen.push((o, self.behavior(known, Id { level: m.level, k: next }, &states, r - 1)?));
            }
            acts.push((b, seen));
        }
        let next = known.numbers.len() as u32 + 2;
        let id = *known.numbers.entry(acts).or_insert(next);
        known.done.insert((m.level as u32, m.k, r as u32, states.to_vec()), id);
        Ok(id)
    }

    /// `Way::Repeats`: by level a number for what the minds of each agent do, one after the other by what they see at the start.
    fn behaviors(&mut self, last: usize, steps: usize, row: &mut Map<String, J>) -> Result<(), Error> {
        let (game, mut known) = (self.problem.start.clone(), Behaviors::default());
        row.insert("steps_compared".into(), J::from(steps));
        let mut by_level = [Vec::new(), Vec::new()];
        for level in 1..=last {
            for (agent, name) in [(1, "j"), (0, "i")] {
                let mut here = Vec::new();
                for view in game.views(agent) {
                    let states: Vec<u32> = game.belief(agent, view).iter().map(|x| x.0).collect();
                    let mind = self.mind(&game, agent, level, view);
                    here.push(self.behavior(&mut known, mind, &states, steps)?);
                }
                by_level[agent].push(here);
                row.insert(format!("behaviors_{name}"), J::from(by_level[agent].clone()));
            }
        }
        Ok(())
    }

    fn run(&mut self, way: Way, row: &mut Map<String, J>) -> Result<(), Error> {
        let (physics, n) = (self.problem.physics.clone(), self.engine.plans[0].n);
        let action = |a: usize| physics.action_name(0, a);
        let (first, last) = match way {
            Way::Values(last) => return self.all_values(last, row),
            Way::Repeats(last, steps) => return self.behaviors(last, steps, row),
            Way::Told(k) | Way::Exact(k) => (k, k),
            _ => (0, DEEPEST),
        };
        let mut by_level = Vec::new();
        for level in 0..=last {
            self.add()?;
            if level < first || self.parts.iter().all(|x| x.is_empty()) {
                continue;
            }
            row.insert("deepest".into(), J::from(level));
            let left = self.prior.from(level + 1);
            row.insert("unopened_weight".into(), J::from(left));
            if let Way::Exact(_) = way {
                let root = self.root();
                let q = self.engine.values(root, self.problem.horizon)?;
                let best = argmax(q[..n].iter().copied()).unwrap();
                row.insert("move".into(), J::from(action(best)));
                row.insert("values".into(), J::Object(q[..n].iter().enumerate().map(|(a, &x)| (action(a).to_string(), J::from(x))).collect()));
                return Ok(());
            }
            let mut bounds = None;
            let answer = self.search(left, way == Way::Once, &mut bounds)?;
            by_level.push(json!({"level": level, "work": self.engine.spent + self.engine.looks, "own": self.own(), "proven": answer.proven.is_some()}));
            row.insert("by_level".into(), J::from(by_level.clone()));
            let bounds: Map<String, J> = bounds.iter().flatten().enumerate().map(|(a, q)| (action(a).to_string(), json!([q.0, q.1]))).collect();
            row.insert("bounds".into(), J::Object(bounds));
            if let Some(x) = answer.proven {
                row.insert("proven".into(), J::Bool(true));
                row.insert("move".into(), J::from(action(x)));
                row.insert("proven_lead".into(), J::Object((0..n).filter(|&b| b != x).map(|b| (action(b).to_string(), J::from(answer.least[x * n + b]))).collect()));
                return Ok(());
            }
        }
        Err(Error::Budget(format!("levels, {last}")))
    }

    /// The products and look-ups of agent i's own searches, beside those inside the models.
    fn own(&self) -> u64 {
        let work = &self.engine.work[self.top()];
        work.rows.iter().sum::<u64>() + work.lookups
    }
}

/// The action of a plan at a history: the largest lower value among those that are not dropped.
fn act(h: &History, n: usize) -> usize {
    bits(every(n) & !h.dropped).reduce(|x, a| if h.q[a].0 > h.q[x].0 { a } else { x }).expect("an action that is left")
}

/// Decides `problem` one level after the other and tells what it took. A limit that was reached is a row without a proof.
pub fn decide(problem: &Problem, prior: &Prior, way: Way, products: u64, memory_kib: u64) -> Result<Map<String, J>, String> {
    let rules = Rules::named(if matches!(way, Way::Exact(_)) { "exact" } else { "bb-early" }).expect("a method");
    let mut levels = Levels::new(problem, prior, rules, products);
    levels.engine.memory = memory_kib;
    let mut row = Map::from_iter([("proven".to_string(), J::Bool(false))]);
    let end = match levels.run(way, &mut row) {
        Ok(()) => "decision".to_string(),
        Err(Error::Budget(what)) => format!("unfinished: {what}"),
        Err(e) => return Err(e.to_string()),
    };
    row.insert("end".into(), J::from(end));
    let e = &levels.engine;
    row.insert("work".into(), J::from(e.spent + e.looks));
    row.insert("products".into(), J::from(e.spent));
    row.insert("lookups".into(), J::from(e.looks));
    row.insert("own".into(), J::from(levels.own()));
    row.insert("tables".into(), J::from(e.table_making()));
    row.insert("bookkeeping".into(), J::from(e.work.iter().map(|w| w.bookkeeping.get()).sum::<u64>()));
    row.insert("rounds".into(), J::from(e.work[levels.top()].rounds));
    row.insert("refuted".into(), J::from(e.refuted));
    let minds = (2..levels.top()).filter(|&place| e.work[place].met + e.work[place].searched + e.work[place].by_tables > 0).map(|place| {
        let (w, agent) = (&e.work[place], ["i", "j"][place % 2]);
        let work = w.rows.iter().sum::<u64>() + w.lookups;
        json!({"agent": agent, "level": place / 2, "met": w.met, "settled": w.searched + w.by_tables, "searched": w.searched, "work": work})
    });
    row.insert("minds".into(), J::from(minds.collect::<Vec<_>>()));
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::depth::{problems::{problem, PROBLEMS}, Filling, Judge};

    /// The levels 0 to K: enumeration gives the values of the exact solver, and what is proven holds whatever the deeper levels do.
    #[test]
    fn levels_one_after_the_other() {
        let run = || {
            let (mut problems, mut too_deep, mut asked, mut repeats, mut wrong) = (0, 0, 0, 0, Vec::new());
            let priors = ["poisson-1.5", "geometric-0.5", "heavy"].map(|name| Prior::named(name).unwrap());
            for (domain, horizon, steps, seeds) in PROBLEMS {
                for seed in seeds {
                    belief::reset();
                    let Some(problem) = problem(domain, horizon, steps, seed) else { continue };
                    let prior = &priors[seed as usize % 3];
                    let mut judge = Judge::new(&problem);
                    // The deepest level that enumeration can take.
                    let last = (5 - steps) / (horizon - 1);
                    let actions = problem.physics.n_actions(0);
                    let mut say = |text: String| wrong.push(format!("{domain} H {horizon} steps {steps} seed {seed} {}: {text}", prior.name));
                    let name = |a: usize| problem.physics.action_name(0, a);
                    if std::env::var("DEPTH_LINES").is_ok() {
                        println!("{domain} H {horizon} steps {steps} seed {seed}");
                    }
                    let k = last.min(3);
                    let row = decide(&problem, prior, Way::Exact(k), u64::MAX, u64::MAX).unwrap();
                    let weights: Vec<(usize, f64)> = (0..=k).map(|level| (level, prior.weight(level))).collect();
                    let truth = judge.values(&weights).unwrap().unwrap();
                    for (a, x) in truth.iter().enumerate() {
                        let y = row["values"][name(a)].as_f64().unwrap();
                        if (x - y).abs() > 1e-9 * max(1.0, x.abs()) {
                            say(format!("levels 0 to {k}, action {a}: {y} and in truth {x}"));
                        }
                    }
                    let row = decide(&problem, prior, Way::Values(k), u64::MAX, u64::MAX).unwrap();
                    for level in 0..=k {
                        let weights: Vec<(usize, f64)> = (0..=level).map(|level| (level, prior.weight(level))).collect();
                        for (what, found, truth) in [("mixed", &row["mixed"][level]["values"], judge.values(&weights)), ("alone", &row["values_by_level"][level], judge.values(&[(level, 1.0)]))] {
                            match truth.unwrap() {
                                Some(truth) => {
                                    if truth.iter().enumerate().any(|(a, x)| (x - found[a].as_f64().unwrap()).abs() > 1e-8 * max(1.0, x.abs())) {
                                        say(format!("{what} {level}: {found} and in truth {truth:?}"));
                                    }
                                }
                                None => {
                                    if !found.is_null() {
                                        say(format!("{what} {level}: {found} and in truth nothing"));
                                    }
                                }
                            }
                        }
                    }
                    if steps == 0 {
                        let (row, mut known) = (decide(&problem, prior, Way::Repeats(k, horizon), u64::MAX, u64::MAX).unwrap(), Default::default());
                        for (agent, name) in [(1, "behaviors_j"), (0, "behaviors_i")] {
                            let truth: Vec<Vec<u32>> = (1..=k).map(|level| judge.behaviors(&mut known, agent, level, horizon).unwrap()).collect();
                            let found: Vec<Vec<u32>> = row.get(name).map_or(Vec::new(), |x| serde_json::from_value(x.clone()).unwrap());
                            let equal = |x: &[Vec<u32>]| (0..x.len()).flat_map(|a| (0..a).map(move |b| (a, b))).map(|(a, b)| x[a] == x[b]).collect::<Vec<_>>();
                            repeats += equal(&truth).iter().filter(|x| **x).count();
                            if found.len() != truth.len() || equal(&found) != equal(&truth) {
                                say(format!("{name}: {found:?} and in truth {truth:?}"));
                            }
                        }
                    }
                    for way in [Way::Once, Way::On] {
                        let row = decide(&problem, prior, way, 3_000_000, 1_000_000).unwrap();
                        let Some(level) = row.get("deepest").and_then(J::as_u64).map(|x| x as usize).filter(|_| row["proven"] == true) else {
                            too_deep += 1;
                            continue;
                        };
                        if level > last {
                            too_deep += 1;
                            continue;
                        }
                        problems += 1;
                        let best = (0..actions).find(|&a| row["move"] == name(a)).unwrap();
                        let deeper = (level + 1 <= last).then_some(Filling::Level(level + 1));
                        for filling in [Filling::Level(0)].into_iter().chain(deeper).chain((0..50).map(Filling::Drawn)) {
                            let q = judge.filled(prior, &|_| Some(level + 1), &filling).unwrap();
                            asked += 1;
                            for b in (0..actions).filter(|&b| b != best) {
                                // The leads over the actions that others have beaten are not claimed one by one.
                                if q[best] < q[b] - 1e-8 * max(1.0, q[b].abs()) {
                                    say(format!("{way:?} level {level} {filling:?}: {best} is proven and {b} is better: {q:?}"));
                                }
                            }
                        }
                    }
                }
            }
            println!("\n{problems} proofs, {too_deep} without a check, {asked} fillings, {repeats} pairs of equal levels, {} wrong", wrong.len());
            wrong.iter().take(5).for_each(|x| println!("  {x}"));
            assert!(problems > 100 && wrong.is_empty());
        };
        std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
    }
}
