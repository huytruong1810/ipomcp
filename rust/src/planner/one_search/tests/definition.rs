//! The lower bounds of the form by batches, made again from their definition wherever the search claims something or compares two actions by them: what one
//! policy of the agent returns from all mass at the root, if the solved models play what is proven about them and go on, and the unsolved ones do the worst
//! that they may.
//!
//! The policy is the one that the histories hold at that moment: the first action given, then the action of the lower values at every history, what `charge`
//! has chosen behind an observation that only unsolved models can cause, and the same action to the end where nothing has gone on. Taken from the search are
//! besides it the mass at the root, the laws of the solved models and what becomes of them, and of every history which models are open there, with which
//! actions. No lower value, no return and no lower row of the tables is taken. The upper values are, since a lead is told against those of the rival.
//!
//! The mass goes forward here, from the root on, all of it that comes to one history together. The search adds up its values the other way, history by
//! history, and keeps some of them from round to round.

use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};

use super::{bits, least, Atom, Graph, Minds, Story};
use crate::num::min;

thread_local! {
    /// How many leads were compared on this thread, and the first one since the last question that is not what its definition says.
    static LEADS: Cell<u64> = const { Cell::new(0) };
    static WRONG: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Returns by (own action, state, the other's action now), the other doing the worst in every state later.
#[derive(Default)]
struct Known {
    /// The action is repeated: by steps to go.
    repeated: FxHashMap<(usize, usize, u32, usize), f64>,
    /// The policy is followed: by history.
    followed: FxHashMap<(u32, usize, u32, usize), f64>,
}

/// Open mass for which one action of the others is taken: the actions that they may play, and the mass by state.
type Part = (u32, Vec<(u32, f64)>);

/// The mass at a history: that of the solved models, and the rest as the history holds it. Models that wait there to be solved may play anything in every state.
fn split(story: &Story, mass: &BTreeMap<(u32, u32), f64>, any: u32) -> (Vec<Atom>, Vec<Part>) {
    let waits: FxHashSet<u32> = story.unsolved.iter().copied().collect();
    let mut cells: FxHashMap<(u32, u32), usize> = FxHashMap::default();
    for (c, cell) in story.cells.iter().enumerate() {
        cell.models.iter().flat_map(|x| cell.unit.states.iter().map(move |s| (s.0, x.0))).for_each(|at| _ = cells.insert(at, c));
    }
    let (mut settled, mut open) = (Vec::new(), BTreeMap::<(usize, u32), Part>::new());
    for (&(s, x), &w) in mass {
        let (place, possible) = match cells.get(&(s, x)) {
            _ if waits.contains(&x) => ((story.cells.len(), s), any),
            Some(&c) => ((c, 0), story.cells[c].unit.possible),
            None => {
                settled.push((s, x, w));
                continue;
            }
        };
        open.entry(place).or_insert((possible, Vec::new())).1.push((s, w));
    }
    (settled, open.into_values().collect())
}

impl Minds {
    /// How many leads were compared on this thread so far.
    pub fn leads_compared() -> u64 {
        LEADS.get()
    }

    /// The first lead or lower value since the last question that was not what its definition says.
    pub fn not_as_defined() -> Option<String> {
        WRONG.take()
    }

    /// `compare_with_the_definition` for a model above level 1 that shares its histories with others.
    pub(in super::super) fn compare_inside(&mut self, who: (usize, usize), n: u32) {
        let g = std::mem::take(&mut self.batch.graphs[who.1]);
        self.compare_with_the_definition(&g, who, n);
        self.batch.graphs[who.1] = g;
    }

    /// Every lead of one own action over another that the search reads off this root, and every lower value there.
    pub(in super::super) fn compare_with_the_definition(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32) {
        let (story, own, others) = (&g.stories[root as usize], self.side[agent].n, self.side[agent].others);
        let (margins, eps, mut known) = (story.margins(), 1e-9 * self.largest[agent], Known::default());
        let open = split(story, &story.atoms.iter().map(|&(s, x, w)| ((s, x), w)).collect(), (1 << others) - 1).1;
        let solved: Vec<f64> = (0..own).map(|a| self.from_solved(g, (agent, level), root, a, &mut known)).collect();
        let rows: Vec<Vec<Vec<f64>>> = (0..own).map(|a| open.iter().map(|part| self.row(g, agent, root, a, part, &mut known)).collect()).collect();
        let mut top = |b: usize, (_, states): &Part| -> Vec<f64> {
            (0..others).map(|k| states.iter().map(|&(s, w)| w * self.side[agent].pair(story.r, s).up[b * others + k]).sum()).collect()
        };
        let tops: Vec<Vec<Vec<f64>>> = (0..own).map(|b| open.iter().map(|part| top(b, part)).collect()).collect();
        let mut wrong = None;
        // What is no number is wrong as well.
        let mut compare = |told: f64, right: f64, what: &dyn Fn() -> String| {
            if !((told - right).abs() <= eps) && wrong.is_none() {
                wrong = Some(format!("level {level}: {} at least {told}, and by its definition {right}", what()));
            }
        };
        for x in 0..own {
            let worst = |value: &dyn Fn(usize, usize) -> f64| open.iter().enumerate().map(|(c, part)| least(part.0, |k| value(c, k))).sum::<f64>();
            compare(story.lo[x], solved[x] + worst(&|c, k| rows[x][c][k]), &|| format!("action {x} returns"));
            for b in (0..own).filter(|&b| b != x) {
                let rival = if story.opened >> b & 1 == 1 { story.went[b].1 } else { story.table[b].1 };
                let lead = solved[x] - rival + worst(&|c, k| rows[x][c][k] - tops[b][c][k]);
                compare(margins[x * own + b], lead, &|| format!("action {x} leads {b} by"));
            }
        }
        LEADS.set(LEADS.get() + (own * (own - 1)) as u64);
        if let Some(text) = wrong {
            WRONG.with_borrow_mut(|first| _ = first.get_or_insert(text));
        }
    }

    /// What the policy that begins with `x` returns from the solved models at the root, wherever their mass goes. What becomes unsolved on the way does its worst
    /// from there on.
    fn from_solved(&mut self, g: &Graph, (agent, level): (usize, usize), root: u32, x: usize, known: &mut Known) -> f64 {
        let any = (1 << self.side[agent].others) - 1;
        let start = g.stories[root as usize].atoms.iter().map(|&(s, m, w)| ((s, m), w)).collect();
        let mut at: BTreeMap<(Reverse<usize>, u32), BTreeMap<(u32, u32), f64>> = BTreeMap::from([((Reverse(g.stories[root as usize].r), root), start)]);
        let mut value = 0.0;
        while let Some(((Reverse(r), n), mass)) = at.pop_first() {
            let story = &g.stories[n as usize];
            let a = if n == root { x } else { story.act_lo };
            let (settled, open) = split(story, &mass, any);
            for part in open.iter().filter(|_| n != root) {
                let row = self.row(g, agent, n, a, part, known);
                value += least(part.0, |k| row[k]);
            }
            for (s, m, w) in settled {
                if !self.items[m as usize].done {
                    return f64::NAN;
                }
                let law = self.items[m as usize].possible;
                let q = w / law.count_ones() as f64;
                for k in bits(law) {
                    if story.opened >> a & 1 == 0 {
                        value += q * self.repeats(agent, r, (a, s, k), known);
                        continue;
                    }
                    let event = self.side[agent].event(s, a, k);
                    value += q * event.reward;
                    for next in event.next.iter() {
                        let to = self.side[agent].first(next.to);
                        for (&(o, p), &(o_other, p_other)) in next.own.iter().flat_map(|own| next.other.iter().map(move |other| (own, other))) {
                            let kid = story.seen[a].iter().find(|kid| kid.0 == o).map(|kid| kid.1);
                            // A model of level 0 stays what it is.
                            let after = if level == 1 { Some(m) } else { self.items[m as usize].next.get(&(k, o_other)).copied() };
                            let (Some(kid), Some(after)) = (kid, after) else { return f64::NAN };
                            // The discount goes with the mass.
                            *at.entry((Reverse(r - 1), kid)).or_default().entry((to, after)).or_default() += self.gamma * q * next.p * p * p_other;
                        }
                    }
                }
            }
        }
        value
    }

    /// What the policy that plays `a` at history `n` returns from this open mass, by the action of its models now.
    fn row(&mut self, g: &Graph, agent: usize, n: u32, a: usize, (possible, states): &Part, known: &mut Known) -> Vec<f64> {
        let mut row = vec![f64::INFINITY; self.side[agent].others];
        for k in bits(*possible) {
            row[k] = states.iter().map(|&(s, w)| w * self.follows(g, agent, n, (a, s, k), known)).sum();
        }
        row
    }

    /// The agent plays `a` at history `n` in state `s`, the other `k`; then it goes on as the histories say, against the worst.
    fn follows(&mut self, g: &Graph, agent: usize, n: u32, (a, s, k): (usize, u32, usize), known: &mut Known) -> f64 {
        let (story, others) = (&g.stories[n as usize], self.side[agent].others);
        if story.opened >> a & 1 == 0 {
            return self.repeats(agent, story.r, (a, s, k), known);
        }
        if let Some(&value) = known.followed.get(&(n, a, s, k)) {
            return value;
        }
        let event = self.side[agent].event(s, a, k);
        let mut value = event.reward;
        for next in event.next.iter() {
            for &(o, p) in next.own.iter() {
                let kid = story.seen[a].iter().find(|kid| kid.0 == o).map(|kid| kid.1);
                let worst = match (kid, g.blind.get(&(n, a, o))) {
                    (Some(kid), _) => (0..others).map(|k| self.follows(g, agent, kid, (g.stories[kid as usize].act_lo, next.to, k), known)).fold(f64::INFINITY, min),
                    (None, Some(&act)) => self.repeats_worst(agent, story.r - 1, (act, next.to), known),
                    // The search has not said what the agent does here.
                    (None, None) => f64::NAN,
                };
                value += self.gamma * next.p * p * worst;
            }
        }
        known.followed.insert((n, a, s, k), value);
        value
    }

    /// The agent plays `a` in state `s` and repeats it to the end, whatever it sees; the other plays `k` now.
    fn repeats(&mut self, agent: usize, r: usize, (a, s, k): (usize, u32, usize), known: &mut Known) -> f64 {
        if let Some(&value) = known.repeated.get(&(r, a, s, k)) {
            return value;
        }
        let event = self.side[agent].event(s, a, k);
        let mut value = event.reward;
        if r > 1 {
            for next in event.next.iter() {
                value += self.gamma * next.p * self.repeats_worst(agent, r - 1, (a, next.to), known);
            }
        }
        known.repeated.insert((r, a, s, k), value);
        value
    }

    fn repeats_worst(&mut self, agent: usize, r: usize, (a, s): (usize, u32), known: &mut Known) -> f64 {
        (0..self.side[agent].others).map(|k| self.repeats(agent, r, (a, s, k), known)).fold(f64::INFINITY, min)
    }
}
