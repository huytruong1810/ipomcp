//! `Config::shared`: what the solved models of level 1 say about the others of the same agent.
//!
//! The other agent of a level-1 model is random, so all these models are beliefs of one decision problem with the same steps to go. A model
//! that is not settled by the tables asks every model solved so far, the one that settled another last first, until its set is known:
//!
//! - The plan found for a solved model, followed from belief b, returns the sum over s of b(s) times its return from state s. A plan is one
//!   rule for all states: it sees own actions and observations alone. After an observation that the solved belief excludes it repeats one
//!   action, the same for all states.
//! - For a solved belief v let r be the minimum over all states s of v of b(s) / v(s), 0 if b lacks one of them. Then b is r v and a rest,
//!   and the value of a first action, which is convex in the belief, is at most table . b + r (its upper value at v - table . v). Every
//!   solved belief counts alone, from the table over states: b >= r v and b >= r' v' do not give b >= r v + r' v'.
//!
//! A solved model is kept with every first action closed. The making of the plans' returns and the asking are part of the work.

use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::super::Side;
use super::super::{bits, Config, Counts, Verdict};
use super::Floor;
use crate::num::{argmax, max, min};

#[derive(Default)]
pub struct Shared {
    solved: Vec<Solved>,
    /// By first action: the largest difference between a table and an upper value among them.
    most: Vec<f64>,
    /// The one that settled another model last first.
    order: Vec<u32>,
    /// By the point of a model that is not settled: its values by the table over states, and how many solved models it has asked.
    open: FxHashMap<u32, (Rc<[f64]>, usize)>,
    /// What the plans do, fixed when it is asked for first, since the graph goes on changing: the action at a point; whether an action goes
    /// on through the points below it or is repeated to the end; and the action that is repeated after an excluded observation.
    action: FxHashMap<u32, u8>,
    follows: FxHashMap<(u32, u8), bool>,
    excluded: FxHashMap<(u32, u8, u32), u8>,
    /// The return from a state after (point, action).
    returns: FxHashMap<(u32, u8, u32), f64>,
}

struct Solved {
    point: u32,
    belief: Rc<[(u32, f64)]>,
    /// By first action: the upper value less that of the table, never above 0.
    less: Box<[f64]>,
    /// By first action and state: the return of the plan, where somebody has asked.
    plans: Vec<FxHashMap<u32, f64>>,
}

impl Shared {
    /// A new model and its upper values by the table over states.
    pub fn begin(&mut self, point: u32, table: &[f64]) {
        self.open.insert(point, (table.into(), 0));
    }
}

impl Floor {
    /// How many solved models are kept.
    pub fn solved(&self) -> usize {
        self.shared.as_ref().map_or(0, |x| x.solved.len())
    }

    /// Asks the solved models that this one has not asked yet. None if there are none.
    pub fn ask(&mut self, side: &mut Side, counts: &mut Counts, point: u32, rounding: f64) -> Option<Verdict> {
        let mut shared = self.shared.take()?;
        let known = shared.solved.len();
        let v = shared.open.get(&point).filter(|x| x.1 < known).cloned().map(|(table, asked)| {
            let ask: Vec<u32> = if asked == 0 { shared.order.clone() } else { (asked as u32..known as u32).collect() };
            let mut v = self.verdict(side.gamma, counts, point, rounding);
            counts.reads[1] += ask.len() as u64;
            for k in ask {
                v = self.compare(&mut shared, side, counts, point, rounding, &table, k);
                if v.possible == v.certain {
                    let at = shared.order.iter().position(|&x| x == k).unwrap();
                    shared.order[..=at].rotate_right(1);
                    break;
                }
            }
            if v.possible == v.certain {
                shared.open.remove(&point);
            } else {
                shared.open.get_mut(&point).unwrap().1 = known;
            }
            v
        });
        self.shared = Some(shared);
        v
    }

    /// What solved model `k` says about the model at `point`, whose upper values by the table over states are `table`.
    #[allow(clippy::too_many_arguments)]
    fn compare(&mut self, shared: &mut Shared, side: &mut Side, counts: &mut Counts, point: u32, rounding: f64, table: &[f64], k: u32) -> Verdict {
        let belief = self.support(self.points[point as usize].belief);
        let mut v = self.verdict(side.gamma, counts, point, rounding);
        let solved = &shared.solved[k as usize];
        let mut ratio = f64::INFINITY;
        for &(s, p) in solved.belief.iter() {
            counts.asked[1] += 1;
            ratio = min(ratio, belief.binary_search_by_key(&s, |x| x.0).map_or(0.0, |at| belief[at].1 / p));
            if ratio == 0.0 {
                break;
            }
        }
        if ratio > 0.0 {
            for y in bits(v.possible) {
                self.points[point as usize].learn(y, f64::NEG_INFINITY, table[y] + ratio * solved.less[y]);
                counts.asked[1] += 1;
                counts.added[1] += 1;
                counts.reads[1] += 2 * side.n as u64;
            }
            v = self.verdict(side.gamma, counts, point, rounding);
        }
        for y in bits(v.possible) {
            if v.possible == v.certain {
                break;
            }
            let mut value = 0.0;
            for &(s, w) in belief.iter() {
                value += w * self.return_from(shared, side, counts, k, y, s);
            }
            counts.asked[1] += belief.len() as u64;
            self.points[point as usize].learn(y, value, f64::INFINITY);
            counts.reads[1] += 2 * side.n as u64;
            v = self.verdict(side.gamma, counts, point, rounding);
        }
        v
    }

    /// A model that a search of its own has settled: every first action is closed, and the others can ask it from now on.
    pub fn keep(&mut self, side: &mut Side, counts: &mut Counts, config: &Config, narrow: f64, point: u32) {
        for a in 0..side.n {
            while self.step(side, counts, config, narrow, point, a) {}
        }
        self.refresh(side.gamma, counts, point);
        let p = &self.points[point as usize];
        let shared = self.shared.as_mut().expect("the solved models");
        let table = match shared.open.remove(&point) {
            Some(open) => open.0,
            // The others had settled it.
            None => self.beliefs[p.belief as usize].support.iter().fold(vec![0.0; side.n], |sum, &(s, w)| {
                counts.added[1] += side.n as u64;
                let known = side.known(p.r, s);
                sum.iter().enumerate().map(|(a, v)| v + w * known.1[a]).collect()
            }).into(),
        };
        for a in 0..side.n {
            shared.follows.insert((point, a as u8), p.below[a].is_some());
        }
        let less: Box<[f64]> = p.up.iter().zip(table.iter()).map(|(up, table)| min(0.0, up - table)).collect();
        // The difference, and the largest that any model has for this action.
        counts.added[1] += 3 * side.n as u64;
        shared.most.resize(side.n, 0.0);
        shared.most.iter_mut().zip(less.iter()).for_each(|(most, less)| *most = max(*most, -less));
        shared.order.insert(0, shared.solved.len() as u32);
        shared.solved.push(Solved { point, belief: self.beliefs[p.belief as usize].support.clone(), less, plans: vec![FxHashMap::default(); side.n] });
    }

    /// For a cell: the problem at a belief is solved for every first action, unless it has been before. The number of the solved model.
    pub fn solve(&mut self, side: &mut Side, counts: &mut Counts, config: &Config, narrow: f64, belief: u32) -> usize {
        let point = self.point(side, counts, belief, side.horizon());
        let known = self.shared.as_ref().expect("the solved models").solved.iter().position(|x| x.point == point);
        known.unwrap_or_else(|| {
            self.keep(side, counts, config, narrow, point);
            self.solved() - 1
        })
    }

    /// For a cell: all solved models from number `first` on lower the upper values `up` at another belief, where `table` are those of the table
    /// over states.
    pub fn tell(&self, counts: &mut Counts, first: usize, belief: &[(u32, f64)], table: &[f64], up: &mut [f64]) {
        let shared = self.shared.as_ref().expect("the solved models");
        // A ratio up to this one lowers no value, whichever model it comes from: for each action a division and the two numbers above it.
        let mut asked = 3 * up.len();
        let useless = |up: &[f64]| (0..up.len()).filter(|&y| shared.most[y] > 0.0).map(|y| (table[y] - up[y]) / shared.most[y]).fold(f64::INFINITY, min);
        let mut least = useless(up);
        for solved in shared.solved[first..].iter().rev() {
            let mut ratio = f64::INFINITY;
            for &(s, p) in solved.belief.iter() {
                asked += 1;
                ratio = min(ratio, belief.binary_search_by_key(&s, |x| x.0).map_or(0.0, |at| belief[at].1 / p));
                if ratio <= least {
                    break;
                }
            }
            if ratio > least {
                up.iter_mut().enumerate().for_each(|(y, value)| *value = min(*value, table[y] + ratio * solved.less[y]));
                least = useless(up);
                asked += 5 * up.len();
            }
        }
        counts.asked[1] += asked as u64;
    }

    /// For a cell: what the plan of solved model `k` that begins with `y` returns at another belief.
    pub fn tell_plan(&mut self, side: &mut Side, counts: &mut Counts, k: usize, y: usize, belief: &[(u32, f64)]) -> f64 {
        let mut shared = self.shared.take().expect("the solved models");
        let value = belief.iter().map(|&(s, w)| w * self.return_from(&mut shared, side, counts, k as u32, y, s)).sum();
        counts.asked[1] += belief.len() as u64;
        self.shared = Some(shared);
        value
    }

    /// The return from state `s` of the plan of solved model `k` that begins with `a`.
    #[allow(clippy::too_many_arguments)]
    fn return_from(&self, shared: &mut Shared, side: &mut Side, counts: &mut Counts, k: u32, a: usize, s: u32) -> f64 {
        let solved = &shared.solved[k as usize];
        if let Some(&value) = solved.plans[a].get(&s) {
            return value;
        }
        let value = self.follow(shared, side, counts, solved.point, a, s);
        shared.solved[k as usize].plans[a].insert(s, value);
        value
    }

    /// The same from any point of a plan.
    #[allow(clippy::too_many_arguments)]
    fn follow(&self, shared: &mut Shared, side: &mut Side, counts: &mut Counts, point: u32, a: usize, s: u32) -> f64 {
        let p = &self.points[point as usize];
        if !*shared.follows.entry((point, a as u8)).or_insert(p.below[a].is_some()) {
            // The plan of the table: `a` to the end.
            counts.plans[1] += 1;
            return side.known(p.r, s).0[a];
        }
        if let Some(&value) = shared.returns.get(&(point, a as u8, s)) {
            return value;
        }
        let opening = self.beliefs[p.belief as usize].opened[a].as_ref().expect("a known update");
        let average = side.average(s, a);
        counts.plans[1] += average.own;
        counts.added[1] += average.added;
        let mut later = 0.0;
        for &(o, to, w) in average.rows.iter() {
            later += w * match opening.by_observation.binary_search_by_key(&o, |x| x.0) {
                Ok(k) => {
                    let next = self.at[&(opening.by_observation[k].1, p.r - 1)];
                    let best = argmax(self.points[next as usize].lo.iter().copied()).unwrap();
                    let action = *shared.action.entry(next).or_insert(best as u8);
                    self.follow(shared, side, counts, next, action as usize, to)
                }
                Err(_) => {
                    // The action whose repetition is best for the first state that asks, from then on for all of them.
                    let known = side.known(p.r - 1, to).0;
                    counts.plans[1] += 1;
                    known[*shared.excluded.entry((point, a as u8, o)).or_insert_with(|| argmax(known.iter().copied()).unwrap() as u8) as usize]
                }
            };
        }
        let value = average.reward + side.gamma * later;
        counts.added[1] += (average.reward != 0.0) as u64;
        shared.returns.insert((point, a as u8, s), value);
        value
    }

    /// Every return that is kept is that of one plan: it is worked out again here from the actions that were fixed. How many there are.
    #[cfg(test)]
    pub fn check_plans(&self, side: &mut Side) -> Result<usize, String> {
        let Some(shared) = &self.shared else { return Ok(0) };
        for (&(point, a, s), &value) in &shared.returns {
            let p = &self.points[point as usize];
            let opening = self.beliefs[p.belief as usize].opened[a as usize].as_ref().unwrap();
            let average = side.average(s, a as usize);
            let mut later = 0.0;
            for &(o, to, w) in average.rows.iter() {
                let next = opening.by_observation.binary_search_by_key(&o, |x| x.0).ok().map(|k| self.at[&(opening.by_observation[k].1, p.r - 1)]);
                let action = next.map_or_else(|| shared.excluded.get(&(point, a, o)), |next| shared.action.get(&next)).ok_or("a plan goes on where no action was fixed")?;
                later += w * match next {
                    Some(next) if shared.follows[&(next, *action)] => shared.returns[&(next, *action, to)],
                    _ => side.known(p.r - 1, to).0[*action as usize],
                };
            }
            let plan = average.reward + side.gamma * later;
            if (plan - value).abs() > 1e-9 * plan.abs().max(1.0) {
                return Err(format!("the plan of point {point} and action {a} returns {plan} from state {s}, not {value}"));
            }
        }
        Ok(shared.returns.len())
    }
}
