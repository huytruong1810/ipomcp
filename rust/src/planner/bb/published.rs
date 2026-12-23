//! The tables of the published branch and bound over physical states (JAIR 59, section 5.1): the lower values of all fixed sequences of own actions,
//! and both tables as printed. They are made like those of `state_tables.rs`: every entry once, when it is first needed, and without products that
//! cannot change it. A table of sequences holds n^r entries for each state with r steps to go. What they take is counted by the rule of
//! `state_tables.rs`. A belief needs the best of them, and few have to be read to find it: `best_sequence`, `not_beaten`.

use std::rc::Rc;

use indexmap::IndexMap;
use rustc_hash::FxHashMap;

use super::super::state_tables::{largest, Later, Made, Side};
use super::minds::sum;
use crate::num::{fsum, max, min, pow};
use crate::physics::Physics;

/// Lower values of all sequences of own actions from one state. The first action has the highest place: entry `a * n^(r - 1) + rest` begins with `a`.
pub struct Lines {
    pub all: Rc<[f64]>,
    /// By first action the best of them: all that a mass at this state alone needs.
    pub best: Rc<[f64]>,
    /// For one, two and more first actions, but not for a whole sequence, by these actions: the best value of a sequence that begins with them, and the
    /// place of the first one with this value.
    beginnings: Vec<(Box<[f64]>, Box<[u32]>)>,
}

impl Lines {
    fn new(n: usize, all: Vec<f64>) -> Rc<Lines> {
        let mut beginnings: Vec<(Box<[f64]>, Box<[u32]>)> = Vec::new();
        let mut last: (Vec<f64>, Vec<u32>) = (all.clone(), (0..all.len() as u32).collect());
        while last.0.len() > n {
            let first = |x: &[f64]| (1..n).fold(0, |best, k| if x[k] > x[best] { k } else { best });
            let places: Vec<usize> = last.0.chunks_exact(n).enumerate().map(|(k, x)| k * n + first(x)).collect();
            last = (places.iter().map(|&k| last.0[k]).collect(), places.iter().map(|&k| last.1[k]).collect());
            beginnings.insert(0, (last.0.clone().into(), last.1.clone().into()));
        }
        Rc::new(Lines { best: beginnings.first().map_or(&*all, |x| &x.0).into(), all: all.into(), beginnings })
    }
}

/// What the sequences that begin alike are worth at most, the first one of them, and how many actions they have in common.
pub type Beginning = (f64, usize, usize);

/// The best sequence for a mass over several states, of those that begin with the action `a`, the first one of equal ones; and how many sums over the
/// states it takes to find it. They are searched by their beginnings. Every state has the best value that can follow a beginning; the sum of these over
/// the states bounds what any such sequence is worth. The beginning with the largest bound is prolonged by every action, until it is a whole sequence or
/// one sequence is the best of every state. `lines`: every state with its weight; `open` is room for the beginnings.
pub fn best_sequence(lines: &[(f64, Rc<Lines>)], n: usize, a: usize, open: &mut Vec<Beginning>) -> (usize, usize) {
    let depth = lines[0].1.beginnings.len();
    let mut width = lines[0].1.all.len() / n;
    let (mut from, mut length, mut sums) = (a * width, 1, 0);
    open.clear();
    while length <= depth {
        let of = |x: &(f64, Rc<Lines>)| x.1.beginnings[length - 1].1[from / width];
        let first = of(&lines[0]);
        if lines.iter().all(|x| of(x) == first) {
            // Its value is the bound. Of the first action alone this has not been worked out yet.
            return (first as usize, sums.max(1));
        }
        width /= n;
        for from in (0..n).map(|k| from + k * width) {
            let value = |x: &Lines| if length < depth { x.beginnings[length].0[from / width] } else { x.all[from] };
            open.push((lines.iter().fold(0.0, |sum, (w, x)| sum + w * value(x)), from, length + 1));
        }
        sums += n;
        let before = |x: &Beginning, y: &Beginning| x.0 > y.0 || x.0 == y.0 && x.1 < y.1;
        let next = (1..open.len()).fold(0, |best, x| if before(&open[x], &open[best]) { x } else { best });
        (_, from, length) = open.swap_remove(next);
        width = n.pow((depth + 1 - length) as u32);
    }
    (from, sums)
}

/// Of the sequences that begin with the action `a`, those that no other one beats: at every state it is worth as much, and it comes first if it is worth
/// the same everywhere. For no mass over these states any other one is worth more.
pub fn not_beaten(lines: &[Rc<Lines>], n: usize, a: usize) -> Vec<usize> {
    let rest = lines[0].all.len() / n;
    let mut all: Vec<(f64, usize)> = (a * rest..(a + 1) * rest).map(|k| (lines.iter().map(|x| x.all[k]).sum(), k)).collect();
    // By falling sum, equal ones in their order: then what beats a sequence comes before it.
    all.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    let mut kept: Vec<usize> = Vec::new();
    for (_, k) in all {
        if !kept.iter().any(|&other| lines.iter().all(|x| x.all[other] >= x.all[k])) {
            kept.push(k);
        }
    }
    kept.sort_unstable();
    kept
}

/// The two tables as printed, at one state: lower values of all sequences, upper values by first action and the best of them.
pub struct Printed {
    pub low: Rc<Lines>,
    pub high: Rc<[f64]>,
    best: f64,
}

/// One own action at one state as printed: the extremes of every single probability, each over all actions of the other agent. Those of the reward are
/// the smallest and the largest expected reward of `Side`.
struct Extremes {
    /// The smallest probabilities of the next states, where they are not zero, and their sum over states that end the episode.
    least: Vec<(u32, f64)>,
    least_ended: f64,
    /// The largest probabilities of the next states times the largest likelihoods of the observations there, and the sum over the end.
    most: Later,
    most_ended: f64,
}

pub struct Published {
    /// Taken off every reward, also off the zeros after the end of an episode, before the printed tables are made.
    pub shift: f64,
    lines: FxHashMap<(usize, u32, bool), Rc<Lines>>,
    extremes: FxHashMap<u32, Rc<Vec<Extremes>>>,
    printed: FxHashMap<(usize, u32), Rc<Printed>>,
    pub made: u64,
}

impl Published {
    pub fn new(shift: f64) -> Published {
        Published { shift, lines: Default::default(), extremes: Default::default(), printed: Default::default(), made: 0 }
    }

    /// All sequences of `r` own actions from `state`, against the worst action of the other agent at every step or, `known`, against level 0's law.
    pub fn lines(&mut self, side: &mut Side, r: usize, state: u32, known: bool) -> Rc<Lines> {
        let state = side.first(state);
        if let Some(x) = self.lines.get(&(r, state, known)) {
            return x.clone();
        }
        let n = side.n;
        let x = if r == 0 {
            Lines::new(n, vec![0.0])
        } else if r == 1 {
            let rewards = side.rewards(state, known);
            Lines::new(n, rewards.chunks(rewards.len() / n).map(|x| x.iter().copied().fold(f64::INFINITY, min)).collect())
        } else {
            let rest = n.pow(r as u32 - 1);
            let mut all = vec![f64::INFINITY; n * rest];
            for (a, row) in all.chunks_exact_mut(rest).enumerate() {
                for (reward, law) in side.moves(state, a, known) {
                    let next: Vec<(f64, Rc<Lines>)> = law.iter().map(|&(s, p)| (p, self.lines(side, r - 1, s, known))).collect();
                    // The reward is one of the numbers added up, unless every move ends the game.
                    self.made += if next.is_empty() { 0 } else { (rest * (1 + next.len())) as u64 };
                    let (reward, gamma) = (reward - side.pad(r), side.gamma);
                    // One loop for each number of next states: most entries of this table have one or two.
                    match &next[..] {
                        [(p, v)] => row.iter_mut().zip(v.all.iter()).for_each(|(x, v)| *x = min(*x, reward + gamma * (p * v))),
                        [(p, v), (q, w)] => {
                            row.iter_mut().zip(v.all.iter().zip(w.all.iter())).for_each(|(x, (v, w))| *x = min(*x, reward + gamma * (p * v + q * w + 0.0)));
                        }
                        _ => {
                            let mut terms = vec![0.0; next.len()];
                            for (k, x) in row.iter_mut().enumerate() {
                                terms.iter_mut().zip(&next).for_each(|(x, (p, v))| *x = p * v.all[k]);
                                *x = min(*x, reward + gamma * sum(&terms));
                            }
                        }
                    }
                }
            }
            Lines::new(n, all)
        };
        self.lines.insert((r, state, known), x.clone());
        x
    }

    fn extremes(&mut self, side: &Side, physics: &Rc<dyn Physics>, state: u32) -> Rc<Vec<Extremes>> {
        if let Some(x) = self.extremes.get(&state) {
            return x.clone();
        }
        let joint = |a: usize, b: usize| if side.agent == 0 { [a, b] } else { [b, a] };
        let each = (0..side.n).map(|a| {
            let mut to: IndexMap<u32, Vec<f64>> = IndexMap::new();
            for b in 0..side.others {
                for t in physics.transition(state, joint(a, b)).iter() {
                    to.entry(t.to).or_insert_with(|| vec![0.0; side.others])[b] += t.p;
                }
            }
            let (mut least, mut least_ended, mut most_ended, mut rows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (s, p) in to {
                let (smallest, most) = (p.iter().copied().fold(f64::INFINITY, min), largest(p.iter().copied()));
                if physics.terminal(s) {
                    least_ended.push(smallest);
                    most_ended.push(most);
                    continue;
                }
                if smallest > 0.0 {
                    least.push((s, smallest));
                }
                // The largest likelihood over all actions of the other agent, whether they lead to this state or not.
                let mut seen: IndexMap<u32, f64> = IndexMap::new();
                for b in 0..side.others {
                    for &(o, l) in physics.observe(s, joint(a, b), side.agent).iter() {
                        let x = seen.entry(o).or_insert(0.0);
                        *x = max(*x, l);
                    }
                }
                self.made += seen.len() as u64;
                rows.extend(seen.into_iter().map(|(o, l)| (o, s, most * l)));
            }
            let most = Later::new(rows, &[]);
            self.made += most.made.all();
            Extremes { least, least_ended: fsum(least_ended), most, most_ended: fsum(most_ended) }
        });
        let x = Rc::new(each.collect::<Vec<_>>());
        self.extremes.insert(state, x.clone());
        x
    }

    pub fn printed(&mut self, side: &mut Side, physics: &Rc<dyn Physics>, r: usize, state: u32) -> Rc<Printed> {
        let state = side.first(state);
        if let Some(x) = self.printed.get(&(r, state)) {
            return x.clone();
        }
        let (n, gamma) = (side.n, side.gamma);
        let (mut low, mut high) = (Vec::new(), Vec::new());
        if r == 0 {
            (low, high) = (vec![0.0], vec![0.0; n]);
        } else {
            let ended = self.ended(r - 1, gamma);
            // At the last step the expected rewards are all that is asked for.
            let extremes = if r == 1 { Default::default() } else { self.extremes(side, physics, state) };
            for (a, rewards) in side.rewards(state, false).to_vec().chunks(side.others).enumerate() {
                let (worst, best) = (rewards.iter().copied().fold(f64::INFINITY, min), largest(rewards.iter().copied()));
                if r == 1 {
                    low.push(worst - self.shift);
                    high.push(best - self.shift);
                    continue;
                }
                let x = &extremes[a];
                let next: Vec<(f64, Rc<Printed>)> = x.least.iter().map(|&(s, p)| (p, self.printed(side, physics, r - 1, s))).collect();
                let rest = n.pow(r as u32 - 1);
                // The reward, the products, and the one with what an ended game is worth.
                let ways = next.len() + (x.least_ended > 0.0) as usize;
                self.made += if ways > 0 { (rest * (1 + ways)) as u64 } else { 0 };
                for k in 0..rest {
                    low.push(worst - self.shift + gamma * fsum(next.iter().map(|(p, v)| p * v.low.all[k]).chain([x.least_ended * ended])));
                }
                let mut made = Made::default();
                let later = x.most.best(0.0, &mut made, |s| {
                    let v = self.printed(side, physics, r - 1, s);
                    (v.high.clone(), v.best)
                });
                self.made += made.all() + 2 + (x.most_ended > 0.0) as u64;
                high.push(best - self.shift + gamma * (later + x.most_ended * ended));
            }
        }
        let x = Rc::new(Printed { low: Lines::new(n, low), best: largest(high.iter().copied()), high: high.into() });
        self.printed.insert((r, state), x.clone());
        x
    }

    /// The value of the zeros of `r` steps after the end of an episode, once the shift has been taken off.
    pub fn ended(&self, r: usize, gamma: f64) -> f64 {
        -self.shift * fsum((0..r).map(|k| pow(gamma, k as f64)))
    }
}
