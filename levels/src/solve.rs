//! Models, beliefs and plans (annex 2, sections 1 to 3, 5 and 6).
//!
//! For its own plan an agent x faces pairs (state, model of the other agent). What can follow a pair and an own action is worked out once, in whole numbers, and kept as a row: the reward,
//! the probability that the game ends, and for each observation of x the pairs that can come next. So one short function plans for every level.
//! A plan keeps no belief that it passes: weights are not scaled on the way, since a value is proportional to them.
//! Only models that occur within a belief are kept, each belief once. Two beliefs are the same if their probabilities are, which the remainders modulo 2^61 - 1 tell without rounding.

use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHasher};

use crate::fault::fault;
use crate::game::Game;
use crate::whole::{Int, PRIME, Sum, add_mod, inverse, mul_mod, sum};

/// The model that acts at random: noise, and every agent that is lost.
pub const NOISE: u32 = u32::MAX;
pub const DISCOUNT: f64 = 0.95;
/// Gaps from 0.9 to 1.1 times the limit of a tie are decided in whole numbers.
pub const BAND: (f64, f64) = (0.9, 1.1);
const MOST: usize = 5;

pub type Values = [f64; MOST];
/// Weights of pairs, by the number of the pair.
pub type Belief = Rc<[(u32, f64)]>;
/// For each class of observations the weights of the pairs that follow.
pub type Next = Vec<(u16, Vec<(u32, f64)>)>;

struct Entry {
    class: u16,
    to: u32,
    num: u64,
    p: f64,
}

/// What can follow a pair and an own action. `num` and `stop` are over `den`.
struct Row {
    den: u64,
    stop: u64,
    end: f64,
    /// The probability that the other agent gets lost in this step, in a game that goes on.
    lost: f64,
    to: Box<[Entry]>,
}

/// The expected reward of a pair for each own action, over `size` (the number of actions among which the other one draws) times `Game::turn` times `Game::unit`.
struct Pays {
    size: u64,
    num: [i64; MOST],
    pay: Values,
}

#[derive(Default)]
struct Pairs {
    list: Vec<(u32, u32)>,
    number: FxHashMap<(u32, u32), u32>,
    pays: Vec<Option<Box<Pays>>>,
    rows: Vec<[Option<Box<Row>>; MOST]>,
}

/// Where a belief comes from: the weights at the start, or an own action and an observation after another belief.
#[derive(Clone)]
pub enum From {
    Start(Rc<[(u32, u64)]>),
    After(u32, u8, u16),
}

struct Model {
    agent: usize,
    level: usize,
    belief: Belief,
    remainders: Rc<[u64]>,
    from: From,
    /// The set of best actions, bit a for action a; 0 before it is worked out.
    best: u8,
    /// The actions whose consequences stand in `next`.
    ready: u8,
    next: Vec<(u8, u16, u32)>,
}

/// A decision near the limit of a tie.
#[derive(Clone, Debug)]
pub struct Flag {
    pub agent: usize,
    /// The level as in the paper; 2 for a planner of agent 0.
    pub level: usize,
    pub steps: usize,
    /// The gap divided by the limit.
    pub ratio: f64,
    pub best: bool,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Counts {
    pub terms: u64,
    pub plans: u64,
    pub models: u64,
    pub widest: usize,
    /// The largest difference of a sum of probabilities from what it should be.
    pub drift: f64,
}

/// The states at the start with their weights, whole numbers.
pub struct Start {
    pub states: Vec<(u32, u64)>,
    /// What j knows of each state: it holds the states with the same number possible.
    pub known: Vec<u32>,
}

pub struct Solver {
    pub game: Rc<Game>,
    pub horizon: usize,
    pub counts: Counts,
    /// The program stops before the first term above this number.
    pub limit: u64,
    /// Called from time to time and at the limit; it ends the process then.
    pub watch: Box<dyn Fn(&Counts, bool)>,
    pub flags: Vec<Flag>,
    pairs: [Pairs; 2],
    models: Vec<Model>,
    known: FxHashMap<u64, Vec<u32>>,
    marks: Vec<Vec<u32>>,
    noted: u64,
}

/// The actions in a set.
pub fn members(set: u8) -> impl Iterator<Item = usize> + Clone {
    (0..MOST).filter(move |a| set >> a & 1 == 1)
}

fn all(n: usize) -> u8 {
    (1 << n) - 1
}

pub fn largest(q: &[f64]) -> f64 {
    q.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// The limit of a tie for the largest value V.
fn limit(top: f64) -> f64 {
    if fault("the limit of a tie does not grow with the value") {
        1e-9
    } else if fault("the limit of a tie shrinks with a small value") {
        1e-9 * top.abs()
    } else {
        1e-9 * top.abs().max(1.0)
    }
}

/// The best actions as far as doubles decide them, and the actions near the limit with their gap over the limit.
pub fn best_in_doubles(q: &[f64]) -> (u8, Vec<(usize, f64)>) {
    let top = largest(q);
    let (mut set, mut near) = (0, Vec::new());
    for (a, &v) in q.iter().enumerate() {
        let ratio = if v == top { 0.0 } else { (top - v) / limit(top) };
        if (BAND.0..=BAND.1).contains(&ratio) {
            near.push((a, ratio));
        } else if ratio < BAND.0 {
            set |= 1 << a;
        }
    }
    (set, near)
}

/// The best actions of whole values, of which `one` stands for 1.
pub fn best_in_whole_numbers(q: &[Int], one: Int) -> u8 {
    let top = *q.iter().max().unwrap();
    let size = if top.negative() { top.times(-1) } else { top };
    let limit = if fault("the limit of a tie does not grow with the value") {
        one
    } else if fault("the limit of a tie shrinks with a small value") {
        size
    } else {
        size.max(one)
    };
    let strict = fault("a value exactly at the limit of a tie is left out");
    (0..q.len()).filter(|&a| { let gap = top.minus(q[a]).times(1_000_000_000); gap < limit || (gap == limit && !strict) || q[a] == top }).fold(0, |set, a| set | 1 << a)
}

impl Solver {
    pub fn new(game: Rc<Game>, horizon: usize) -> Solver {
        Solver {
            game,
            horizon,
            counts: Counts::default(),
            limit: u64::MAX,
            watch: Box::new(|_, _| ()),
            flags: Vec::new(),
            pairs: Default::default(),
            models: Vec::new(),
            known: FxHashMap::default(),
            marks: Vec::new(),
            noted: 0,
        }
    }

    fn count(&mut self, terms: usize) {
        let terms = terms as u64;
        if self.counts.terms + terms > self.limit {
            (self.watch)(&self.counts, true);
            panic!("the limit of terms");
        }
        self.counts.terms += terms;
        if self.counts.terms >> 30 > self.noted {
            self.noted = self.counts.terms >> 30;
            (self.watch)(&self.counts, false);
        }
    }

    /// Two sums of probabilities that have to be equal (annex 3, check 1), measured against what they are parts of.
    fn same(&mut self, one: f64, other: f64, whole: f64) {
        let off = (one - other).abs() / whole;
        assert!(off <= 1e-9, "check 1: probabilities that do not add up, off by {off:e}");
        self.counts.drift = self.counts.drift.max(off);
    }

    /// The number of the pair (state, model of the other agent) for agent x.
    pub fn pair(&mut self, x: usize, state: u32, model: u32) -> u32 {
        let pairs = &mut self.pairs[x];
        *pairs.number.entry((state, model)).or_insert_with(|| {
            pairs.list.push((state, model));
            pairs.pays.push(None);
            pairs.rows.push(Default::default());
            pairs.list.len() as u32 - 1
        })
    }

    pub fn of_pair(&self, x: usize, pair: u32) -> (u32, u32) {
        self.pairs[x].list[pair as usize]
    }

    pub fn sizes(&self) -> [usize; 3] {
        [self.models.len(), self.pairs[0].list.len(), self.pairs[1].list.len()]
    }

    /// The level of a model as in the paper, None for noise.
    pub fn level(&self, model: u32) -> Option<usize> {
        (model != NOISE).then(|| self.models[model as usize].level)
    }

    pub fn belief(&self, model: u32) -> Belief {
        self.models[model as usize].belief.clone()
    }

    // ------------------------------------------------------------ rows

    fn need_pays(&mut self, x: usize, pair: u32) {
        if self.pairs[x].pays[pair as usize].is_some() {
            return;
        }
        let (state, model) = self.pairs[x].list[pair as usize];
        let set = self.policy(1 - x, model);
        let (game, size) = (self.game.clone(), set.count_ones() as u64);
        let mut num = [0i64; MOST];
        let mut terms = 0;
        for (a, sum) in num.iter_mut().enumerate().take(game.actions[x]) {
            for b in members(set) {
                for out in game.outs(state, if x == 0 { [a, b] } else { [b, a] }) {
                    *sum += out.num as i64 * out.pay[x];
                    terms += 1;
                }
            }
        }
        self.count(terms);
        let den = (size * game.turn) as f64 * game.unit as f64;
        self.pairs[x].pays[pair as usize] = Some(Box::new(Pays { size, num, pay: num.map(|n| n as f64 / den) }));
    }

    /// Works out what can follow a pair and an own action, unless that is known; the number of entries.
    fn need_row(&mut self, x: usize, pair: u32, own: usize) -> usize {
        if let Some(row) = &self.pairs[x].rows[pair as usize][own] {
            return row.to.len() + (row.stop > 0) as usize;
        }
        let (state, model) = self.pairs[x].list[pair as usize];
        let y = 1 - x;
        let set = self.policy(y, model);
        if model != NOISE {
            members(set).for_each(|b| self.advance(model, b));
        }
        let game = self.game.clone();
        let (mut stop, mut lost, mut terms) = (0, 0, 0);
        let mut sums: Vec<((u16, u32), u64)> = Vec::new();
        let mut place: FxHashMap<(u16, u32), usize> = FxHashMap::default();
        for b in members(set) {
            for out in game.outs(state, if x == 0 { [own, b] } else { [b, own] }) {
                if out.ended {
                    stop += out.num * game.sight[0] * game.sight[1];
                    terms += 1;
                    continue;
                }
                let mut add = |class: u16, to: u32, num: u64| {
                    let k = *place.entry((class, to)).or_insert_with(|| { sums.push(((class, to), 0)); sums.len() - 1 });
                    sums[k].1 += num;
                    terms += 1;
                };
                if model == NOISE {
                    let to = self.pair(x, out.to, NOISE);
                    game.sees(out.see[x]).iter().for_each(|mine| add(mine.class, to, out.num * mine.num * game.sight[y]));
                    continue;
                }
                for other in game.sees(out.see[y]) {
                    let next = self.after(model, b, other.class);
                    if next == NOISE {
                        lost += out.num * other.num * game.sight[x];
                    }
                    let to = self.pair(x, out.to, next);
                    game.sees(out.see[x]).iter().for_each(|mine| add(mine.class, to, out.num * mine.num * other.num));
                }
            }
        }
        self.count(terms);
        let den = set.count_ones() as u64 * game.turn * game.sight[0] * game.sight[1];
        assert_eq!(stop + sums.iter().map(|s| s.1).sum::<u64>(), den, "check 1: a row that does not add up");
        let to: Box<[Entry]> = sums.into_iter().map(|((class, to), num)| Entry { class, to, num, p: num as f64 / den as f64 }).collect();
        let size = to.len() + (stop > 0) as usize;
        self.pairs[x].rows[pair as usize][own] = Some(Box::new(Row { den, stop, end: stop as f64 / den as f64, lost: lost as f64 / den as f64, to }));
        size
    }

    /// The rewards of a pair for all own actions.
    pub fn pays(&mut self, x: usize, pair: u32) -> Values {
        self.need_pays(x, pair);
        self.pairs[x].pays[pair as usize].as_ref().unwrap().pay
    }

    /// The probability that the other agent gets lost in the step that follows.
    pub fn loses(&mut self, x: usize, pair: u32, own: usize) -> f64 {
        self.need_row(x, pair, own);
        self.pairs[x].rows[pair as usize][own].as_ref().unwrap().lost
    }

    // ------------------------------------------------------------ plans

    /// The weights that follow an own action, for each class of observations in a game that goes on, not scaled.
    pub fn step(&mut self, x: usize, belief: &[(u32, f64)], own: usize) -> Next {
        let mut terms = 0;
        for &(pair, _) in belief {
            terms += self.need_row(x, pair, own);
        }
        self.count(terms);
        let (pairs, marks) = (&self.pairs[x], &mut self.marks);
        let mut kids: Vec<(u16, Vec<(u32, Sum)>)> = Vec::new();
        let (mut before, mut end) = (Sum::default(), Sum::default());
        for &(pair, w) in belief {
            let row = pairs.rows[pair as usize][own].as_ref().unwrap();
            before.add(w);
            if row.stop > 0 {
                end.add(w * row.end);
            }
            let (mut class, mut k) = (u32::MAX, 0);
            for e in row.to.iter() {
                if e.class as u32 != class {
                    class = e.class as u32;
                    k = kids.iter().position(|kid| kid.0 == e.class).unwrap_or_else(|| { kids.push((e.class, Vec::new())); kids.len() - 1 });
                    if marks.len() <= k {
                        marks.push(Vec::new());
                    }
                    if marks[k].len() < pairs.list.len() {
                        marks[k].resize(pairs.list.len() + pairs.list.len() / 2, 0);
                    }
                }
                let (mark, list) = (&mut marks[k][e.to as usize], &mut kids[k].1);
                if *mark == 0 {
                    list.push((e.to, Sum::default()));
                    *mark = list.len() as u32;
                }
                list[*mark as usize - 1].1.add(w * e.p);
            }
        }
        let mut after = end;
        let mut out: Next = Vec::with_capacity(kids.len());
        for (k, (class, list)) in kids.into_iter().enumerate() {
            let list: Vec<(u32, f64)> = list.into_iter().map(|(pair, w)| { marks[k][pair as usize] = 0; (pair, w.get()) }).collect();
            list.iter().for_each(|e| after.add(e.1));
            self.counts.widest = self.counts.widest.max(list.len());
            out.push((class, list));
        }
        self.same(after.get(), before.get(), before.get());
        if fault("small probabilities are dropped") {
            out.iter_mut().for_each(|(_, list)| list.retain(|e| e.1 > 1e-9 * before.get()));
            out.retain(|kid| !kid.1.is_empty());
        }
        if fault("agent 0 does not learn") && x == 0 {
            for (_, list) in out.iter_mut() {
                let share = sum(list.iter().map(|e| e.1)) / before.get();
                *list = belief.iter().map(|&(pair, w)| (pair, w * share)).collect();
            }
        }
        out
    }

    /// The expected reward of every own action.
    pub fn now(&mut self, x: usize, belief: &[(u32, f64)]) -> Values {
        let n = self.game.actions[x];
        for &(pair, _) in belief {
            self.need_pays(x, pair);
        }
        self.count(belief.len() * n);
        let mut sums = [Sum::default(); MOST];
        for &(pair, w) in belief {
            let pays = self.pairs[x].pays[pair as usize].as_ref().unwrap();
            for a in 0..n {
                sums[a].add(w * pays.pay[a]);
            }
        }
        sums.map(Sum::get)
    }

    /// Q_h of every own action for a belief whose weights add up to any number: the values are proportional to it.
    pub fn plan(&mut self, x: usize, belief: &[(u32, f64)], steps: usize) -> Values {
        #[cfg(feature = "faults")]
        if fault("a model within a plan looks no further than the plan") {
            return self.short_sighted(x, belief, steps);
        }
        self.counts.plans += 1;
        let mut q = self.now(x, belief);
        if steps > 1 {
            for (own, value) in q.iter_mut().enumerate().take(self.game.actions[x]) {
                let mut later = Sum::default();
                for (_, kid) in self.step(x, belief, own) {
                    later.add(self.value(x, &kid, steps - 1));
                }
                *value += discount() * later.get();
            }
        }
        q
    }

    /// V_h, in proportion to the weights.
    pub fn value(&mut self, x: usize, belief: &[(u32, f64)], steps: usize) -> f64 {
        let n = self.game.actions[x];
        largest(&self.plan(x, belief, steps)[..n])
    }

    /// B_H of a model as a set: the actions that it draws from, each with the same probability.
    pub fn policy(&mut self, agent: usize, model: u32) -> u8 {
        let n = self.game.actions[agent];
        if model == NOISE {
            return all(n);
        }
        let m = &self.models[model as usize];
        assert_eq!(m.agent, agent);
        if m.best == 0 {
            let (belief, level, steps) = (m.belief.clone(), m.level, self.horizon);
            let q = self.plan(agent, &belief, steps);
            let mut set = self.decide(agent, level, &q[..n], steps, |s| s.whole_belief(model));
            if fault("j and all models take only the first") {
                set &= set.wrapping_neg();
            }
            self.models[model as usize].best = set;
        }
        self.models[model as usize].best
    }

    /// The best actions. What lies near the limit of a tie is decided in whole numbers, with the sets of all models below, which are decided already.
    pub fn decide(&mut self, agent: usize, level: usize, q: &[f64], steps: usize, belief: impl Fn(&mut Solver) -> Vec<(u32, Int)>) -> u8 {
        let (mut set, near) = best_in_doubles(q);
        if !near.is_empty() {
            let belief = belief(self);
            let (values, one) = self.whole_plan(agent, &belief, steps);
            let exact = best_in_whole_numbers(&values, one);
            for (a, ratio) in near {
                self.flags.push(Flag { agent, level, steps, ratio, best: exact >> a & 1 == 1 });
                set |= exact & 1 << a;
            }
            assert_eq!(set, exact, "check 10: whole numbers and doubles do not decide alike outside the band");
        }
        set
    }

    // ------------------------------------------------------------ models

    /// The model with these weights at the start, whole numbers.
    pub fn begin(&mut self, agent: usize, level: usize, weights: Vec<(u32, u64)>) -> u32 {
        let total: u64 = weights.iter().map(|w| w.1).sum();
        let scale = inverse(total);
        let atoms = weights.iter().map(|&(pair, w)| (pair, w as f64 / total as f64, mul_mod(w % PRIME, scale))).collect();
        self.enter(agent, level, atoms, From::Start(weights.into()))
    }

    fn enter(&mut self, agent: usize, level: usize, mut atoms: Vec<(u32, f64, u64)>, from: From) -> u32 {
        use std::hash::{Hash, Hasher};
        atoms.sort_unstable_by_key(|a| a.0);
        assert!(atoms.windows(2).all(|two| two[0].0 < two[1].0), "a pair that is there twice");
        assert_eq!(atoms.iter().fold(0, |sum, a| add_mod(sum, a.2)), 1, "check 1: a belief that does not add up to 1");
        self.same(sum(atoms.iter().map(|a| a.1)), 1.0, 1.0);
        let mut hasher = FxHasher::default();
        agent.hash(&mut hasher);
        atoms.iter().for_each(|a| (a.0, a.2).hash(&mut hasher));
        let key = hasher.finish();
        for &old in self.known.get(&key).map_or(&[][..], |list| list) {
            let m = &self.models[old as usize];
            if m.agent == agent && m.belief.len() == atoms.len() && atoms.iter().zip(m.belief.iter()).zip(m.remainders.iter()).all(|((a, b), r)| a.0 == b.0 && a.2 == *r) {
                assert!(atoms.iter().zip(m.belief.iter()).all(|(a, b)| (a.1 - b.1).abs() <= 1e-9 * b.1), "equal remainders, but not the same belief");
                return old;
            }
        }
        let model = self.models.len() as u32;
        let (belief, remainders) = (atoms.iter().map(|a| (a.0, a.1)).collect(), atoms.iter().map(|a| a.2).collect());
        self.models.push(Model { agent, level, belief, remainders, from, best: 0, ready: 0, next: Vec::new() });
        self.known.entry(key).or_default().push(model);
        self.counts.models += 1;
        model
    }

    /// Works out the models that can follow a model and its own action.
    fn advance(&mut self, model: u32, own: usize) {
        let m = &self.models[model as usize];
        if m.ready >> own & 1 == 1 {
            return;
        }
        let (x, level, belief, remainders) = (m.agent, m.level, m.belief.clone(), m.remainders.clone());
        let kids = self.step(x, &belief, own);
        // the same sums once more, in remainders
        let mut sums: FxHashMap<(u16, u32), u64> = FxHashMap::default();
        let (mut end, mut terms) = (0, 0);
        for (&(pair, _), &r) in belief.iter().zip(remainders.iter()) {
            let row = self.pairs[x].rows[pair as usize][own].as_ref().unwrap();
            let part = mul_mod(r, inverse(row.den));
            end = add_mod(end, mul_mod(part, row.stop % PRIME));
            for e in row.to.iter() {
                let s = sums.entry((e.class, e.to)).or_insert(0);
                *s = add_mod(*s, mul_mod(part, e.num % PRIME));
            }
            terms += row.to.len();
        }
        self.count(terms);
        assert_eq!(sums.values().fold(end, |sum, &r| add_mod(sum, r)), 1, "check 1: a step that does not add up");
        for (class, list) in kids {
            let mass = sum(list.iter().map(|e| e.1));
            let whole = list.iter().fold(0, |sum, e| add_mod(sum, sums.get(&(class, e.0)).copied().unwrap_or(0)));
            let dropped = fault("small probabilities are dropped") && list.len() < sums.keys().filter(|k| k.0 == class).count();
            let next = if x == 0 && fault("agent 0 does not learn") {
                model
            } else if dropped {
                self.begin(x, level, list.iter().map(|&(pair, w)| (pair, (w / mass * 2f64.powi(60)) as u64)).collect())
            } else {
                let scale = inverse(whole);
                let atoms = list.into_iter().map(|(pair, w)| (pair, w / mass, mul_mod(sums[&(class, pair)], scale))).collect();
                self.enter(x, level, atoms, From::After(model, own as u8, class))
            };
            self.models[model as usize].next.push((own as u8, class, next));
        }
        self.models[model as usize].ready |= 1 << own;
    }

    /// The model after an own action and an observation in a game that goes on: noise if the model holds that impossible.
    pub fn after(&mut self, model: u32, own: usize, class: u16) -> u32 {
        if model == NOISE {
            return NOISE;
        }
        self.advance(model, own);
        let found = self.models[model as usize].next.iter().find(|n| n.0 as usize == own && n.1 == class);
        found.map_or(if fault("a lost agent goes on with its old belief") { model } else { NOISE }, |n| n.2)
    }

    /// For each state at the start the model of agent x's opponent j of the three types: noise, level 0, level 1. With the variation a level-1 j holds agent 0 for noise with probability 2/5.
    pub fn types(&mut self, start: &Start, variation: bool) -> Vec<[u32; 3]> {
        let low: Vec<(u32, u64)> = start.states.iter().map(|&(s, w)| (self.pair(0, s, NOISE), w)).collect();
        let zero = self.begin(0, 0, low);
        let mut out = Vec::new();
        for &mine in &start.known {
            let same: Vec<(u32, u64)> = start.states.iter().zip(&start.known).filter(|(_, k)| **k == mine).map(|(s, _)| *s).collect();
            let first = same.iter().map(|&(s, w)| (self.pair(1, s, NOISE), w)).collect();
            let below: &[(u32, u64)] = if fault("a level-1 j holds agent 0 for noise") { &[(NOISE, 1)] } else if variation { &[(NOISE, 2), (zero, 3)] } else { &[(zero, 1)] };
            let second = same.iter().flat_map(|&(s, w)| below.iter().map(move |&(m, k)| (s, m, w * k))).map(|(s, m, w)| (self.pair(1, s, m), w)).collect();
            let models = [NOISE, self.begin(1, 0, first), self.begin(1, 1, second)];
            out.push(models);
        }
        out
    }

    // ------------------------------------------------------------ whole numbers

    /// A number that every `Row::den` divides, whatever the number of actions among which the other agent draws.
    fn common(&self) -> i64 {
        (60 * self.game.turn * self.game.sight[0] * self.game.sight[1]) as i64
    }

    /// The weights of a model's belief in whole numbers, not scaled.
    fn whole_belief(&mut self, model: u32) -> Vec<(u32, Int)> {
        let m = &self.models[model as usize];
        match (m.agent, m.from.clone()) {
            (_, From::Start(weights)) => weights.iter().map(|&(pair, w)| (pair, Int::new(w as i128))).collect(),
            (agent, From::After(before, own, class)) => {
                let belief = self.whole_belief(before);
                self.whole_step(agent, &belief, own as usize, Some(class)).pop().unwrap().1
            }
        }
    }

    /// `step` in whole numbers, times `common`.
    pub fn whole_step(&mut self, x: usize, belief: &[(u32, Int)], own: usize, only: Option<u16>) -> Vec<(u16, Vec<(u32, Int)>)> {
        let common = self.common();
        let mut out: Vec<(u16, Vec<(u32, Int)>, FxHashMap<u32, usize>)> = Vec::new();
        let mut terms = 0;
        for &(pair, w) in belief {
            self.need_row(x, pair, own);
            let row = self.pairs[x].rows[pair as usize][own].as_ref().unwrap();
            let scale = common / row.den as i64;
            for e in row.to.iter().filter(|e| only.is_none_or(|c| c == e.class)) {
                let k = out.iter().position(|kid| kid.0 == e.class).unwrap_or_else(|| { out.push((e.class, Vec::new(), FxHashMap::default())); out.len() - 1 });
                let (_, list, place) = &mut out[k];
                let at = *place.entry(e.to).or_insert_with(|| { list.push((e.to, Int::ZERO)); list.len() - 1 });
                list[at].1 = list[at].1.plus(w.times(e.num as i64 * scale));
                terms += 1;
            }
        }
        self.count(terms);
        out.into_iter().map(|(class, list, _)| (class, list)).collect()
    }

    /// `plan` in whole numbers, with the number that stands for 1. A value for h steps is V times the sum of the weights times (20 common)^(h-1) common unit.
    pub fn whole_plan(&mut self, x: usize, belief: &[(u32, Int)], steps: usize) -> (Vec<Int>, Int) {
        let (n, common, unit) = (self.game.actions[x], self.common(), self.game.unit);
        let rise = |mut value: Int| {
            for _ in 1..steps {
                value = value.times(20).times(common);
            }
            value
        };
        let mut q = vec![Int::ZERO; n];
        for &(pair, w) in belief {
            self.need_pays(x, pair);
            let pays = self.pairs[x].pays[pair as usize].as_ref().unwrap();
            let scale = common / (pays.size * self.game.turn) as i64;
            for a in 0..n {
                q[a] = q[a].plus(w.times(pays.num[a]).times(scale));
            }
        }
        self.count(belief.len() * n);
        q = q.into_iter().map(rise).collect();
        if steps > 1 {
            for (own, value) in q.iter_mut().enumerate() {
                for (_, kid) in self.whole_step(x, belief, own, None) {
                    let best = *self.whole_plan(x, &kid, steps - 1).0.iter().max().unwrap();
                    *value = value.plus(best.times(if fault("no reward is discounted") { 20 } else { 19 }));
                }
            }
        }
        let weight = belief.iter().fold(Int::ZERO, |sum, e| sum.plus(e.1));
        (q, rise(weight.times(common).times(unit)))
    }

    /// The values of a model for some steps in whole numbers, for the worked examples.
    pub fn whole_values(&mut self, model: u32, steps: usize) -> (Vec<Int>, Int) {
        let agent = self.models[model as usize].agent;
        let belief = self.whole_belief(model);
        self.whole_plan(agent, &belief, steps)
    }

    /// The largest difference between doubles and whole numbers over all models that have been planned for, and how many these are.
    pub fn doubles_against_whole_numbers(&mut self, most: usize) -> (f64, usize) {
        let (mut worst, mut n) = (0f64, 0);
        let models: Vec<u32> = (0..self.models.len() as u32).filter(|&m| self.models[m as usize].best != 0).collect();
        let stride = models.len().div_ceil(most).max(1);
        for &m in models.iter().step_by(stride) {
            let (agent, belief) = (self.models[m as usize].agent, self.belief(m));
            let q = self.plan(agent, &belief, self.horizon);
            let (values, one) = self.whole_values(m, self.horizon);
            for (a, v) in values.iter().enumerate() {
                worst = worst.max((q[a] - v.float() / one.float()).abs());
            }
            n += 1;
        }
        (worst, n)
    }
}

/// The discount, 0.95.
pub fn discount() -> f64 {
    if fault("no reward is discounted") { 1.0 } else { DISCOUNT }
}

#[cfg(feature = "faults")]
impl Solver {
    /// The consequences of an own action event by event, for faults that the rows cannot carry: the other agent draws from its best actions for LOOK steps, and with `keep` its model stays as it was.
    pub fn by_hand(&mut self, x: usize, belief: &[(u32, f64)], own: usize, look: usize, keep: bool) -> (f64, f64, Next) {
        let game = self.game.clone();
        let (mut pay, mut lost, mut out) = (0.0, 0.0, Next::new());
        for &(pair, w) in belief {
            let (state, model) = self.of_pair(x, pair);
            let y = 1 - x;
            let set = if model == NOISE {
                all(game.actions[y])
            } else {
                let q = self.plan(y, &self.belief(model), look);
                best_in_doubles(&q[..game.actions[y]]).0
            };
            for b in members(set) {
                for o in game.outs(state, if x == 0 { [own, b] } else { [b, own] }) {
                    let p = w / set.count_ones() as f64 * o.num as f64 / game.turn as f64;
                    pay += p * o.pay[x] as f64 / game.unit as f64;
                    if o.ended {
                        continue;
                    }
                    for other in game.sees(o.see[y]) {
                        let next = if keep { model } else { self.after(model, b, other.class) };
                        let to = self.pair(x, o.to, next);
                        for mine in game.sees(o.see[x]) {
                            let part = p * other.num as f64 / game.sight[y] as f64 * mine.num as f64 / game.sight[x] as f64;
                            lost += if next == NOISE && model != NOISE { part } else { 0.0 };
                            let k = out.iter().position(|kid| kid.0 == mine.class).unwrap_or_else(|| { out.push((mine.class, Vec::new())); out.len() - 1 });
                            match out[k].1.iter_mut().find(|e| e.0 == to) {
                                Some(e) => e.1 += part,
                                None => out[k].1.push((to, part)),
                            }
                        }
                    }
                }
            }
        }
        (pay, lost, out)
    }

    fn short_sighted(&mut self, x: usize, belief: &[(u32, f64)], steps: usize) -> Values {
        let mut q = [0.0; MOST];
        for (own, value) in q.iter_mut().enumerate().take(self.game.actions[x]) {
            let (pay, _, kids) = self.by_hand(x, belief, own, steps, false);
            *value = pay;
            if steps > 1 {
                for (_, kid) in kids {
                    let n = self.game.actions[x];
                    *value += discount() * largest(&self.short_sighted(x, &kid, steps - 1)[..n]);
                }
            }
        }
        q
    }
}
