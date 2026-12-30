//! `Config::at_once`: the other agent's problem is solved for all weights of its aims at once (`aims.rs`).
//!
//! What it believes about the physical state does not depend on the weights, and what a plan returns is linear in them. So at one belief a plan is
//! a list of numbers, its return for each aim alone. From the last step backwards every action adds up its reward and one plan for each belief
//! that can follow, and the sums that are the best for no weights are left out. What remains at the first step is the front of the belief: it says for
//! all weights what every first action is worth and which are best. A belief is updated once for all weights, and equal beliefs are one for every
//! number of steps to go. With `Config::vectors` the last steps are worked out for all beliefs with the same places at once: what a plan returns from each
//! place, for each aim, without the plans that another one reaches everywhere; at a belief these are only read. An action is left out before anything is added up if, for all weights, the table over states promises less than some
//! plan returns that is known already; the first of these repeat an action to the end.
//!
//! The work is booked at two levels of `Counts` that no agent has: `MADE` holds the updates, the rewards, the values of the tables and the sums that
//! are left, each of them added up once; `LEFT_OUT` what it takes to find out which sums and actions are left out, and to make these sums.

use rustc_hash::FxHashSet;

use super::*;

pub const MADE: usize = 3;
pub const LEFT_OUT: usize = 4;

/// What a plan returns for each aim alone, behind its first action.
type Plan = (usize, Box<[f64]>);

/// The plans at a belief that are the best for some weights. With all steps to go also those that are level with the best for some.
pub struct Front {
    pub plans: Vec<Plan>,
}

/// One own action at a belief: its reward for each aim, the different beliefs that can follow with their probabilities, and the one after each
/// observation.
struct Step {
    reward: Box<[f64]>,
    behind: Vec<(u32, f64)>,
    after: After,
}

/// All beliefs here are those of the first aim; the others differ in the number of the aim alone.
#[derive(Default)]
pub struct Fronts {
    made: FxHashMap<(u32, usize), Rc<Front>>,
    steps: FxHashMap<(u32, usize), Rc<Step>>,
    /// The state and action pairs whose averaged law was counted.
    laws: FxHashSet<(u32, usize)>,
    /// The same belief with another aim.
    with: FxHashMap<(u32, usize), u32>,
    /// Lists of places, and by list and steps to go what the plans return from each place for each aim; None if there are too many.
    lists: FxHashMap<Rc<[u32]>, usize>,
    vectors: FxHashMap<(usize, usize), Option<Rc<Vec<Plan>>>>,
    /// How many beliefs were solved with all steps to go.
    pub solved: u64,
    /// How many vectors are kept.
    pub kept: u64,
}

/// More numbers than this are not made for one action and one list of places.
const MOST: usize = 1 << 24;

fn times(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// Comparisons to sort so many numbers.
fn sorting(many: usize) -> u64 {
    if many < 2 { 0 } else { (many as f64 * (many as f64).log2()).ceil() as u64 }
}

/// Whether there are weights at which a plan returns more than each of these by more than `by`. The others are as `useful` leaves them.
fn ahead(plan: &[f64], others: &[Plan], by: f64, work: &mut u64) -> bool {
    if plan.len() > 2 {
        return ahead_inside(plan, others.iter().map(|x| &*x.1), by, work);
    }
    // Two aims: with the weight of the second one the others together gain more and more. The plan is the furthest ahead where they begin to gain more
    // than it does.
    let gain = |x: &[f64]| x[1] - x[0];
    let next = others.partition_point(|x| gain(&x.1) < gain(plan));
    let at = match next {
        0 => 0.0,
        n if n == others.len() => 1.0,
        n => level(&others[n - 1].1, &others[n].1),
    };
    let best = &others[next.min(others.len() - 1)].1;
    // The search among the others, two differences, one product, its sum and a comparison; and the weight.
    *work += (others.len() as f64).log2().ceil() as u64 + 5 + if at > 0.0 && at < 1.0 { 5 } else { 0 };
    (plan[0] - best[0]) + at * (gain(plan) - gain(best)) > by
}

/// The same for any others: the simplex of weights is cut by one after the other.
fn ahead_inside<'a>(plan: &[f64], others: impl Iterator<Item = &'a [f64]>, by: f64, work: &mut u64) -> bool {
    let k = plan.len();
    let mut part: Vec<Vec<f64>> = (0..k).map(|c| vertex(k, c).to_vec()).collect();
    for other in others {
        let more: Vec<f64> = plan.iter().zip(other).map(|(x, y)| x - y - by).collect();
        let over: Vec<f64> = part.iter().map(|w| times(w, &more)).collect();
        *work += (k + part.len() * k) as u64;
        if over.iter().all(|&d| d <= 0.0) {
            return false;
        }
        if over.iter().all(|&d| d >= 0.0) {
            continue;
        }
        let mut next = Vec::new();
        for i in 0..part.len() {
            let j = (i + 1) % part.len();
            if over[i] >= 0.0 {
                next.push(part[i].clone());
            }
            if (over[i] < 0.0) != (over[j] < 0.0) {
                let at = over[i] / (over[i] - over[j]);
                next.push(part[i].iter().zip(&part[j]).map(|(x, y)| x + at * (y - x)).collect());
                *work += 2 + 2 * k as u64;
            }
        }
        part = next;
    }
    true
}

/// Two aims: where the second of two plans catches up with the first one, as the weight of the second aim.
fn level(x: &[f64], y: &[f64]) -> f64 {
    let (behind, gains) = (x[0] - y[0], y[1] - x[1]);
    behind / (behind + gains)
}

/// `useful` for two aims: the plans are lines over the weight of the second aim, and those that are left come sorted by what they gain with it.
fn lines(plans: &[Plan], slack: f64, work: &mut u64) -> Vec<usize> {
    let gain = |x: usize| plans[x].1[1] - plans[x].1[0];
    let mut order: Vec<usize> = (0..plans.len()).collect();
    // Of lines with the same gain the highest comes first.
    order.sort_by(|&x, &y| gain(x).total_cmp(&gain(y)).then(plans[y].1[0].total_cmp(&plans[x].1[0])).then(x.cmp(&y)));
    // They come as two lists that are sorted, so one comparison for each puts them in order.
    *work += 2 * plans.len() as u64;
    let mut kept: Vec<usize> = Vec::new();
    for x in order {
        let new = &plans[x].1;
        // What does not lead the last one where the second aim alone counts leads it nowhere.
        *work += 1;
        if kept.last().is_some_and(|&last| new[1] <= plans[last].1[1] + slack) {
            continue;
        }
        while let Some(&last) = kept.last() {
            let old = &plans[last].1;
            *work += 1;
            // The new one leads the last one everywhere, or where the last one begins to lead.
            let useless = new[0] >= old[0] - slack
                || kept.len() > 1 && {
                    let before = &plans[kept[kept.len() - 2]].1;
                    let at = level(before, new);
                    *work += 7;
                    old[0] - before[0] + at * ((old[1] - before[1]) - (old[0] - before[0])) <= slack
                };
            if !useless {
                break;
            }
            kept.pop();
        }
        kept.push(x);
    }
    kept
}

/// Two aims: the best sums of one plan from each of two lists, both as `lines` leaves them. At every weight the best sum is that of the best ones, so a
/// new one begins where one of the two gives way to the next in its list.
fn merged(sums: &[Plan], later: &[Box<[f64]>], work: &mut u64) -> Vec<Plan> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    loop {
        out.push((sums[i].0, sums[i].1.iter().zip(later[j].iter()).map(|(x, y)| x + y).collect()));
        let one = if i + 1 < sums.len() { level(&sums[i].1, &sums[i + 1].1) } else { f64::INFINITY };
        let two = if j + 1 < later.len() { level(&later[j], &later[j + 1]) } else { f64::INFINITY };
        if one.is_infinite() && two.is_infinite() {
            return out;
        }
        // One of the two ends is new, and they are compared.
        *work += 4;
        if one <= two { i += 1 } else { j += 1 }
    }
}

/// Those plans that are the best somewhere, by more than `slack` over every other one.
fn useful(plans: Vec<Plan>, slack: f64, work: &mut u64) -> Vec<Plan> {
    if plans.len() < 2 {
        return plans;
    }
    let k = plans[0].1.len();
    if k == 2 {
        return lines(&plans, slack, work).into_iter().map(|x| plans[x].clone()).collect();
    }
    assert!(k == 3, "two or three aims");
    // The largest sum first: then a plan can only be reached everywhere by one that comes before it.
    let mut order: Vec<(f64, usize)> = plans.iter().map(|x| x.1.iter().sum()).zip(0..).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    *work += (plans.len() * k) as u64 + sorting(plans.len());
    let mut kept: Vec<usize> = Vec::new();
    for (_, new) in order {
        let reached = |&old: &usize| {
            let better = plans[old].1.iter().zip(plans[new].1.iter()).position(|(y, x)| y + slack < *x);
            *work += better.map_or(k, |at| at + 1) as u64;
            better.is_none()
        };
        if !kept.iter().any(reached) {
            kept.push(new);
        }
    }
    let needed = |&x: &usize| ahead_inside(&plans[x].1, kept.iter().filter(|&&y| y != x).map(|&y| &*plans[y].1), slack, work);
    let mut left: Vec<usize> = kept.iter().copied().filter(needed).collect();
    if left.is_empty() {
        // Rounding alone tells them apart.
        left.push(kept[0]);
    }
    left.into_iter().map(|x| plans[x].clone()).collect()
}

/// Those plans that no other one reaches everywhere: at every place and for every aim.
fn undominated(plans: Vec<Plan>, slack: f64, apart: bool, work: &mut u64) -> Vec<Plan> {
    let Some(width) = plans.first().map(|x| x.1.len()).filter(|_| plans.len() > 1) else { return plans };
    let mut order: Vec<(f64, usize)> = plans.iter().map(|x| x.1.iter().sum()).zip(0..).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    *work += (plans.len() * width) as u64 + sorting(plans.len());
    let mut kept: Vec<usize> = Vec::new();
    for (_, new) in order {
        let reached = |&old: &usize| {
            if apart && plans[old].0 != plans[new].0 {
                return false;
            }
            let better = plans[old].1.iter().zip(plans[new].1.iter()).position(|(y, x)| y + slack < *x);
            *work += better.map_or(width, |at| at + 1) as u64;
            better.is_none()
        };
        if !kept.iter().any(reached) {
            kept.push(new);
        }
    }
    kept.into_iter().map(|x| plans[x].clone()).collect()
}

impl Minds {
    fn list(&mut self, agent: usize, places: Rc<[u32]>) -> usize {
        let lists = &mut self.cells[agent].fronts.lists;
        let count = lists.len();
        *lists.entry(places).or_insert(count)
    }

    /// What the plans for `r` steps return from each of these places (of the first aim), for each aim, one place after the other. With all steps to go
    /// the best for every first action are kept.
    fn vectors(&mut self, agent: usize, places: &Rc<[u32]>, r: usize, aims: usize) -> Option<Rc<Vec<Plan>>> {
        let list = self.list(agent, places.clone());
        if let Some(found) = self.cells[agent].fronts.vectors.get(&(list, r)) {
            return found.clone();
        }
        let made = self.make_vectors(agent, places, r, aims).map(Rc::new);
        let fronts = &mut self.cells[agent].fronts;
        fronts.kept += made.as_ref().map_or(0, |x| x.len()) as u64;
        fronts.vectors.insert((list, r), made.clone());
        made
    }

    fn make_vectors(&mut self, agent: usize, places: &Rc<[u32]>, r: usize, aims: usize) -> Option<Vec<Plan>> {
        let (n, width, slack, mut work) = (self.side[agent].n, places.len() * aims, 2f64.powi(-50) * self.largest[agent], 0);
        let mut all: Vec<Plan> = Vec::new();
        for a in 0..n {
            let mut reward = vec![0.0; width];
            // (observation, number of the place, next place, probability)
            let mut flat: Vec<(u32, usize, u32, f64)> = Vec::new();
            for (at, &s) in places.iter().enumerate() {
                for k in 0..aims {
                    if r == 1 {
                        // The table over states has this.
                        reward[at * aims + k] = self.side[agent].known(1, s + k as u32).0[a];
                        continue;
                    }
                    let average = self.side[agent].average(s + k as u32, a);
                    reward[at * aims + k] = average.reward;
                    if self.cells[agent].fronts.laws.insert((s + k as u32, a)) {
                        self.counts.rows[MADE] += if k == 0 { average.own + average.added } else { self.side[agent].others as u64 };
                    }
                    if k == 0 {
                        flat.extend(average.rows.iter().map(|&(o, t, w)| (o, at, t, w)));
                    }
                }
            }
            flat.sort_unstable_by_key(|x| (x.0, x.1, x.2));
            // Observations that tell the same at every belief here are one: their probabilities are in proportion.
            let mut groups: Vec<Vec<(usize, u32, f64)>> = Vec::new();
            // By group: how far off were the rows that joined it.
            let mut taken: Vec<f64> = Vec::new();
            for one in flat.chunk_by(|x, y| x.0 == y.0) {
                let one: Vec<(usize, u32, f64)> = one.iter().map(|x| (x.1, x.2, x.3)).collect();
                let mut off = 0.0;
                let alike = |group: &Vec<(usize, u32, f64)>| {
                    let (p, q) = (group[0].2, one[0].2);
                    // A product that is too small for a double says nothing.
                    let times = |x: f64, y: f64| if x * y >= f64::MIN_POSITIVE || x == 0.0 || y == 0.0 { x * y } else { f64::NAN };
                    let pairs = group.iter().zip(&one).map(|(x, y)| (times(x.2, q), times(y.2, p)));
                    group.len() == one.len()
                        && group.iter().zip(&one).all(|(x, y)| (x.0, x.1) == (y.0, y.1) && (x.2 * q - y.2 * p).abs() <= 1e-14)
                        && self.guards.signals.close(pairs, || format!("the rows {group:?} and {one:?} (place, next place, probability) after action {a}")).map(|part| off = part).is_some()
                };
                work += one.len() as u64;
                match groups.iter().position(alike) {
                    Some(k) => {
                        self.counts.added[MADE] += one.len() as u64;
                        groups[k].iter_mut().zip(&one).for_each(|(x, y)| x.2 += y.2);
                        taken[k] += off;
                        self.guards.signals_taken = max(self.guards.signals_taken, taken[k]);
                    }
                    None => {
                        groups.push(one);
                        taken.push(0.0);
                    }
                }
            }
            let mut sums: Vec<Plan> = vec![(a, reward.into())];
            for group in groups {
                let mut next: Vec<u32> = group.iter().map(|x| x.1).collect();
                next.sort_unstable();
                next.dedup();
                let next: Rc<[u32]> = next.into();
                let later = self.vectors(agent, &next, r - 1, aims)?;
                let at: Vec<usize> = group.iter().map(|x| next.binary_search(&x.1).unwrap()).collect();
                let way = |v: &Plan| {
                    let mut row = vec![0.0; width];
                    for (&(place, _, w), at) in group.iter().zip(&at) {
                        (0..aims).for_each(|k| row[place * aims + k] += self.gamma * w * v.1[at * aims + k]);
                    }
                    (a, row.into())
                };
                let ways: Vec<Plan> = later.iter().map(way).collect();
                self.counts.rows[MADE] += (aims * group.len() * ways.len()) as u64;
                let ways = undominated(ways, slack, false, &mut work);
                if sums.len() * ways.len() * width > MOST {
                    self.counts.reads[LEFT_OUT] += work;
                    return None;
                }
                let crossed: Vec<Plan> = sums.iter().flat_map(|x| ways.iter().map(|y| (a, x.1.iter().zip(y.1.iter()).map(|(x, y)| x + y).collect()))).collect();
                self.counts.added[MADE] += (width * crossed.len()) as u64;
                sums = if sums.len() > 1 && ways.len() > 1 { undominated(crossed, slack, false, &mut work) } else { crossed };
            }
            all.extend(sums);
        }
        let all = undominated(all, slack, r == self.horizon, &mut work);
        self.counts.reads[LEFT_OUT] += work;
        Some(all)
    }

    /// The plans of the last steps read at a belief.
    fn read_vectors(&mut self, agent: usize, belief: u32, r: usize, aims: usize) -> Option<Vec<Plan>> {
        let support = self.floor[agent].support(belief);
        let places: Rc<[u32]> = support.iter().map(|x| x.0).collect();
        let vectors = self.vectors(agent, &places, r, aims)?;
        self.counts.lookups[MADE] += (vectors.len() * support.len() * aims) as u64;
        let value = |v: &Plan, k: usize| support.iter().enumerate().map(|(at, x)| x.1 * v.1[at * aims + k]).sum();
        Some(vectors.iter().map(|v| (v.0, (0..aims).map(|k| value(v, k)).collect())).collect())
    }

    /// The front of the chart between these beliefs, one for each aim.
    pub(super) fn front_of(&mut self, agent: usize, chart: usize) {
        let corners = &self.cells[agent].charts[chart][0].corners;
        let (first, aims) = (corners[0].0, corners.len());
        let known = self.cells[agent].fronts.made.contains_key(&(first, self.horizon));
        let front = self.front(agent, first, self.horizon, aims);
        let cells = &mut self.cells[agent];
        cells.fronts.solved += !known as u64;
        cells.now += 1;
        cells.fronted.insert(chart, (front, cells.now));
    }

    /// The belief with aim `k`, of one with the first aim.
    fn with_aim(&mut self, agent: usize, belief: u32, k: usize) -> u32 {
        if k == 0 {
            return belief;
        }
        if let Some(&with) = self.cells[agent].fronts.with.get(&(belief, k)) {
            return with;
        }
        let support = self.floor[agent].support(belief).iter().map(|&(s, p)| (s + k as u32, p)).collect();
        let with = self.floor[agent].model(support, self.side[agent].n);
        self.cells[agent].fronts.with.insert((belief, k), with);
        with
    }

    /// `after` for the same belief with every aim: they are told apart by the aim alone, so one update does for all.
    pub(super) fn after_with_aims(&mut self, agent: usize, given: &Given, action: usize) -> Vec<Option<After>> {
        let first = self.step_at(agent, given[0].0, action, given.len()).after.clone();
        (0..given.len()).map(|k| Some(first.iter().map(|&(o, p, next)| (o, p, self.with_aim(agent, next, k))).collect())).collect()
    }

    fn step_at(&mut self, agent: usize, belief: u32, a: usize, aims: usize) -> Rc<Step> {
        if let Some(step) = self.cells[agent].fronts.steps.get(&(belief, a)) {
            return step.clone();
        }
        let (support, n) = (self.floor[agent].support(belief), self.side[agent].n);
        let (mut reward, mut flat) = (vec![0.0; aims], Vec::new());
        for &(s, p) in support.iter() {
            assert!(s as usize % aims == 0, "a belief of the first aim");
            for (k, reward) in reward.iter_mut().enumerate() {
                let average = self.side[agent].average(s + k as u32, a);
                *reward += p * average.reward;
                self.counts.added[MADE] += (average.reward != 0.0) as u64;
                if self.cells[agent].fronts.laws.insert((s + k as u32, a)) {
                    // The law is the same for every aim.
                    self.counts.rows[MADE] += if k == 0 { average.own + average.added } else { self.side[agent].others as u64 };
                }
                if k == 0 {
                    flat.extend(average.rows.iter().map(|&(o, t, w)| (o, t, p * w)));
                }
            }
        }
        flat.sort_unstable_by_key(|x| (x.0, x.1));
        let (mut behind, mut after): (Vec<(u32, f64)>, Vec<(u32, f64, u32)>) = Default::default();
        for group in flat.chunk_by(|x, y| x.0 == y.0) {
            let (p, support) = normalized(group.iter().map(|x| (x.1, x.2)));
            let size = support.len();
            let next = self.floor[agent].model(support, n);
            after.push((group[0].0, p, next));
            match behind.iter_mut().find(|x| x.0 == next) {
                // Observations that tell the same are one: that follows from the physics.
                Some(x) => x.1 += p,
                None => {
                    self.counts.rows[MADE] += group.len() as u64;
                    self.counts.finished(MADE, size);
                    behind.push((next, p));
                }
            }
        }
        let step = Rc::new(Step { reward: reward.into(), behind, after: after.into() });
        self.cells[agent].fronts.steps.insert((belief, a), step.clone());
        step
    }

    /// The values of the table over states at a belief, by first action, for each aim: what repeating it returns, and if `more` what no plan passes.
    fn bounds_at(&mut self, agent: usize, belief: u32, r: usize, aims: usize, more: bool) -> [Vec<Plan>; 2] {
        let (n, support) = (self.side[agent].n, self.floor[agent].support(belief));
        let mut rows = [vec![vec![0.0; aims]; n], vec![vec![0.0; aims]; if more { n } else { 0 }]];
        for &(s, p) in support.iter() {
            for k in 0..aims {
                let table = self.side[agent].known(r, s + k as u32);
                for (rows, table) in rows.iter_mut().zip([table.0, table.1]) {
                    rows.iter_mut().zip(table).for_each(|(row, v)| row[k] += p * v);
                }
            }
        }
        self.counts.lookups[MADE] += (support.len() * aims * n * (1 + more as usize)) as u64;
        rows.map(|rows| rows.into_iter().enumerate().map(|(a, row)| (a, row.into())).collect())
    }

    fn front(&mut self, agent: usize, belief: u32, r: usize, aims: usize) -> Rc<Front> {
        if let Some(front) = self.cells[agent].fronts.made.get(&(belief, r)) {
            return front.clone();
        }
        // Far below what rounding can explain in a margin, however many sums are left out one after the other.
        let slack = 2f64.powi(-50) * self.largest[agent];
        let (last, all_steps, mut work) = (r == 1, r == self.horizon, 0);
        if r > 1
            && r <= self.config.vectors
            && let Some(found) = self.read_vectors(agent, belief, r, aims)
        {
            let by_action: Vec<Plan> = if all_steps { (0..self.side[agent].n).flat_map(|a| useful(found.iter().filter(|x| x.0 == a).cloned().collect(), slack, &mut work)).collect() } else { Vec::new() };
            let mut best = useful(found, slack, &mut work);
            if all_steps {
                let near = self.near(agent);
                best = by_action.into_iter().filter(|x| ahead(&x.1, &best, -near, &mut work)).collect();
            }
            self.counts.reads[LEFT_OUT] += work;
            let front = Rc::new(Front { plans: best });
            self.cells[agent].fronts.made.insert((belief, r), front.clone());
            return front;
        }
        // With one step to go an action is repeated to the end.
        let [repeated, above] = self.bounds_at(agent, belief, r, aims, !last);
        // With all steps to go the first actions are asked for, and one that is level with the best is best as well.
        let mut by_action: Vec<Vec<Plan>> = if all_steps { repeated.iter().map(|x| vec![x.clone()]).collect() } else { Vec::new() };
        let mut best = useful(repeated, slack, &mut work);
        let mut order: Vec<(f64, usize)> = above.iter().map(|x| (x.1.iter().sum(), x.0)).collect();
        order.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        work += (order.len() * aims) as u64 + sorting(order.len());
        for (_, a) in order {
            let hopeful = if all_steps {
                ahead(&above[a].1, &best, -self.near(agent), &mut work) && ahead(&above[a].1, &by_action[a], slack, &mut work)
            } else {
                ahead(&above[a].1, &best, slack, &mut work)
            };
            if !hopeful {
                continue;
            }
            let step = self.step_at(agent, belief, a, aims);
            let mut sums: Vec<Plan> = vec![(a, step.reward.clone())];
            for &(next, p) in step.behind.iter() {
                let front = self.front(agent, next, r - 1, aims);
                let w = self.gamma * p;
                let later: Vec<Box<[f64]>> = front.plans.iter().map(|x| x.1.iter().map(|v| w * v).collect()).collect();
                self.counts.rows[MADE] += (aims * later.len()) as u64;
                if aims == 2 {
                    sums = merged(&sums, &later, &mut work);
                } else {
                    let crossed: Vec<Plan> = sums.iter().flat_map(|x| later.iter().map(|y| (a, x.1.iter().zip(y.iter()).map(|(x, y)| x + y).collect()))).collect();
                    let made = crossed.len();
                    sums = if sums.len() > 1 && later.len() > 1 { useful(crossed, slack, &mut work) } else { crossed };
                    self.counts.added[LEFT_OUT] += (aims * (made - sums.len())) as u64;
                }
                self.counts.added[MADE] += (aims * sums.len()) as u64;
            }
            if all_steps {
                by_action[a] = useful(by_action[a].drain(..).chain(sums.iter().cloned()).collect(), slack, &mut work);
            }
            best = useful(best.into_iter().chain(sums).collect(), slack, &mut work);
        }
        if all_steps {
            let near = self.near(agent);
            best = by_action.into_iter().flatten().filter(|x| ahead(&x.1, &best, -near, &mut work)).collect();
        }
        self.counts.reads[LEFT_OUT] += work;
        let front = Rc::new(Front { plans: best });
        self.cells[agent].fronts.made.insert((belief, r), front.clone());
        front
    }
}
