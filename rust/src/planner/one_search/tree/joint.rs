//! `Config::joint`: the agent's next action is one for all mass at a history. The mass of an open item is carried one step on under each of
//! its possible actions, and its upper values are taken together with those of the mass that went on.

use std::rc::Rc;

use indexmap::IndexMap;

use super::super::{bits, Minds};
use super::{extremes, mean, Tree, Work};

/// The mass of an item one step on, by the item's action now: (the expected reward, by own observation the upper values of the own next
/// actions). None for an action that was not possible any more.
pub type Flow = Vec<Option<(f64, Vec<(u32, Box<[f64]>)>)>>;

impl Minds {
    /// Before an item is worked on: the places of these plans where its mass waits and was not carried on yet.
    pub(super) fn unseen(&mut self, t: &Tree, x: u32, plans: &[(usize, Option<usize>)]) -> Vec<Work> {
        let mut out = Vec::new();
        for (n, a, _) in plans.iter().flat_map(|p| [Some(p.0), p.1]).flatten().flat_map(|a| Self::plan(t, a, true, 1.0)) {
            let node = &t.nodes[n as usize];
            self.counts.reads[t.level] += (1 + 3 * node.acts[a].kids.len()) as u64;
            let Some(&e) = node.at.get(&x) else { continue };
            let open = node.entries[e as usize].flows.get(a).is_none_or(|f| f.is_none());
            if open && node.r > 1 && !out.contains(&Work::Flow(n, e as usize, a)) {
                out.push(Work::Flow(n, e as usize, a));
            }
        }
        out
    }

    /// Carries the mass of one entry a step on under own action `a`, once for each action that its item may take now.
    pub(super) fn flow(&mut self, t: &mut Tree, n: u32, e: usize, a: usize) {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let r = t.nodes[n as usize].r;
        let entry = &mut t.nodes[n as usize].entries[e];
        let mut flow: Flow = vec![None; others];
        for b in bits(self.items[entry.item as usize].possible) {
            let mut reward = 0.0;
            let mut by_observation: Vec<(u32, Box<[f64]>)> = Vec::new();
            for &(s, w) in &entry.mass {
                let event = self.side[t.agent].event(s, a, b);
                self.counts.rows[t.level] += event.own;
                reward += w * event.reward;
                for next in event.next.iter() {
                    let above = self.side[t.agent].above(r - 1, next.to);
                    for &(o, p) in next.own.iter() {
                        let k = by_observation.iter().position(|x| x.0 == o).unwrap_or_else(|| {
                            by_observation.push((o, vec![0.0; own].into()));
                            by_observation.len() - 1
                        });
                        by_observation[k].1.iter_mut().zip(above.iter()).for_each(|(v, u)| *v += w * next.p * p * u);
                        self.counts.lookups[t.level] += own as u64;
                    }
                }
            }
            flow[b] = Some((reward, by_observation));
        }
        if entry.flows.is_empty() {
            entry.flows = vec![None; own];
            entry.alone = entry.up.clone();
        }
        entry.flows[a] = Some(Rc::new(flow));
        Self::mark(t, n, 1 << a);
    }

    /// The upper values under own action `a` of the entries whose mass was carried on, taken together with what lies below `a`, `above` being
    /// the upper values of the own next actions at a history below: (entry, its row), and how many numbers were read.
    ///
    /// Below an own observation o the agent has one next action x for all mass. With S(o, x) the upper value of what went on, u(m, k, o, x)
    /// that of entry m if its item takes k, v(m) the mean of u over k, T = S + the sum of all v, and shares w(m) that add up to 1:
    /// max over x of [S + sum of u(m, k(m))] <= sum over m of max over x of [u(m, k(m)) - v(m) + w(m) T], for every choice of the k(m). What
    /// `evaluate` adds for the mass that went on, max over x of S, is taken off again in the same shares.
    pub(super) fn together(&self, t: &Tree, n: u32, a: usize, above: &dyn Fn(u32) -> Vec<f64>) -> (Vec<(usize, Vec<f64>)>, usize) {
        let (gamma, own, others) = (self.gamma, self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[n as usize];
        let inside: Vec<usize> =
            (0..node.entries.len()).filter(|&e| node.entries[e].passed >> a & 1 == 0 && node.entries[e].flows.get(a).is_some_and(|f| f.is_some())).collect();
        if inside.is_empty() {
            return (Vec::new(), node.entries.len());
        }
        // By own observation: S and T.
        let mut below: IndexMap<u32, (Vec<f64>, Vec<f64>)> = IndexMap::new();
        for &(o, kid, factor) in &node.acts[a].kids {
            let up: Vec<f64> = above(kid).iter().map(|u| factor * u).collect();
            below.insert(o, (up.clone(), up));
        }
        let mut whole = 0.0;
        let mut read = node.entries.len();
        for &e in &inside {
            let entry = &node.entries[e];
            let possible = self.items[entry.item as usize].possible;
            let flow = entry.flows[a].as_ref().unwrap();
            whole += entry.mass.iter().map(|x| x.1).sum::<f64>();
            for b in bits(possible) {
                for (o, values) in &flow[b].as_ref().unwrap().1 {
                    let sum = &mut below.entry(*o).or_insert_with(|| (vec![0.0; own], vec![0.0; own])).1;
                    sum.iter_mut().zip(values.iter()).for_each(|(t, v)| *t += v / possible.count_ones() as f64);
                    read += own;
                }
            }
        }
        let largest = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, |m, x| if x > m { x } else { m });
        let tops: Vec<f64> = below.values().map(|x| largest(&x.0)).collect();
        // By entry in `inside` and action of the item.
        let mut together = vec![0.0; inside.len() * others];
        let (mut sum_together, mut sum_alone) = (0.0, 0.0);
        for (i, &e) in inside.iter().enumerate() {
            let entry = &node.entries[e];
            let item = &self.items[entry.item as usize];
            let flow = entry.flows[a].as_ref().unwrap();
            let share = entry.mass.iter().map(|x| x.1).sum::<f64>() / whole;
            let count = item.possible.count_ones() as f64;
            for b in bits(item.possible) {
                together[i * others + b] = flow[b].as_ref().unwrap().0;
            }
            for (j, (o, (_, sum))) in below.iter().enumerate() {
                let at = |b: usize| flow[b].as_ref().unwrap().1.iter().find(|x| x.0 == *o).map(|x| &x.1);
                let mut middle = vec![0.0; own];
                for b in bits(item.possible) {
                    if let Some(values) = at(b) {
                        middle.iter_mut().zip(values.iter()).for_each(|(m, v)| *m += v / count);
                    }
                }
                for b in bits(item.possible) {
                    let values = at(b);
                    let top = (0..own).map(|x| values.map_or(0.0, |v| v[x]) - middle[x] + share * sum[x]).fold(f64::NEG_INFINITY, |m, x| if x > m { x } else { m });
                    together[i * others + b] += gamma * (top - share * tops[j]);
                    read += 2 * own;
                }
            }
            let (now, before) = (&together[i * others..(i + 1) * others], &entry.alone[a * others..(a + 1) * others]);
            let top = |row: &[f64]| if item.done { mean(row, item.possible) } else { extremes(|b| row[b], item).1 };
            sum_together += top(now);
            sum_alone += top(before);
        }
        // Either all of them together or each alone: a mixture of the two would be no bound.
        let better = sum_together < sum_alone;
        let row = |(i, e): (usize, usize)| (e, if better { together[i * others..(i + 1) * others].to_vec() } else { node.entries[e].alone[a * others..(a + 1) * others].to_vec() });
        (inside.into_iter().enumerate().map(row).collect(), read)
    }
}
