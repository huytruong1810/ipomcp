//! A belief about how deep the other agent thinks, without an end.
//!
//! Agent i stands above every finite level. Its belief gives the weight p_k to "the other agent thinks at level k", for k = 0, 1, 2, ...; every type of
//! the other agent is finitely nested, and a mind at level k believes in level k - 1 alone. What is not opened yet is one stranger for each thing that
//! the other agent can see at the start: an item that may do anything, now and later, and that no work can settle. When a stranger is what keeps
//! agent i's choice open, its lowest level becomes a real mind with the weight of that level, and the stranger keeps the weight of all deeper ones.
//! So a proof holds whatever the levels do that were never opened.

use rustc_hash::FxHashMap;

use super::super::{by_item, Atom, Item, Kind, Minds, Verdict, LEVELS};
use super::{extremes, plans::Plans, Tree, Work, NOW};
use crate::belief::Error;
use crate::num::{fsum, max};
use crate::planner::depth::{Prior, Start};

/// The deepest level that can be opened. The last place of the counts belongs to agent i, the one before to what stands for all levels that plan.
pub const DEEPEST: usize = LEVELS - 3;
pub const PLANNING: usize = LEVELS - 2;

/// What stands for the levels that are not opened, and how one more is opened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Form {
    /// A stranger for each thing that the other agent may see at the start; its lowest level is taken out of it in the running search.
    Split,
    /// The same strangers, but the search begins anew with one level more for all of them. What was found out about minds stays.
    Again,
    /// Every level above 0 plans, so its move is a best reply to some behavior of agent i: a mind that plans for its own goal and to which agent i is a
    /// stranger. Its moves are those that its own bounds do not rule out against any behavior. Level 0 is always opened, the search begins anew.
    Planner,
}

/// The word of a search that has to begin anew with one level more.
const NEXT: &str = "one level more";

pub fn next() -> Error {
    Error::Other(NEXT.into())
}

pub fn is_next(error: &Error) -> bool {
    matches!(error, Error::Other(text) if text == NEXT)
}

/// All levels from `next` on of the other agent when it sees `view` at the start.
#[derive(Clone, Debug)]
pub struct Stranger {
    pub item: u32,
    pub view: u32,
    pub next: usize,
}

/// What the strangers in agent i's search stand for.
#[derive(Clone)]
pub struct Depths {
    pub start: Start,
    pub prior: Prior,
    /// What agent i sees at the start.
    pub view: u32,
    pub form: Form,
    /// The minds at the start by agent, level and what the agent sees.
    minds: FxHashMap<(usize, usize, u32), u32>,
    /// Strangers for a view of an agent, as others know it.
    free: FxHashMap<(usize, u32), u32>,
    /// The rounds of agent i's searches before this one began, and after how many of its own it asks next whether one more level is needed.
    before: u64,
    ask_at: u64,
    pub strangers: Vec<Stranger>,
    /// The levels opened by the search, one after the other, each for one thing that the other agent may see.
    pub opened: Vec<(usize, u32)>,
}

/// The mistakes that the checks have to find.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fault {
    /// The stranger is held to do what level 0 does.
    Random,
    /// After a split the stranger has the weight of one level less than are left.
    Lighter,
    /// The level that is opened is left out.
    Dropped,
    /// A mind for all levels that plan goes on planning after it has seen what some behavior of agent i makes impossible.
    Refuted,
    /// The same mind stands for level 0 too.
    Every,
}

impl Depths {
    /// The mass of a type of the other agent that sees `view`, by state, for a weight of all types together.
    fn mass(&self, view: u32, weight: f64) -> Vec<(u32, f64)> {
        let mut mass: Vec<(u32, f64)> = self.start.belief(0, self.view).into_iter().filter(|x| x.1 == view).map(|x| (x.0, x.2 * weight)).collect();
        mass.sort_unstable_by_key(|x| x.0);
        mass
    }

    /// The deepest level that was opened, by the search or before it.
    pub fn deepest(&self) -> Option<usize> {
        self.minds.keys().filter(|x| x.0 == 1).map(|x| x.1).max()
    }
}

impl Minds {
    /// Agent i's search from the start of the game. All levels below `first` are opened at once, the others when they are needed.
    /// Called again with another `first` it begins anew and keeps the minds.
    pub fn root_of_depths(&mut self, start: Start, prior: Prior, view: u32, history: &[(usize, u32)], first: usize, form: Form) -> Result<Tree, Error> {
        let (minds, free) = self.depths.take().map_or_else(Default::default, |d| (d.minds, d.free));
        let before = self.counts.rounds[LEVELS - 1];
        let mut d = Depths { start, prior, view, form, minds, free, before, ask_at: 1, strangers: Vec::new(), opened: Vec::new() };
        self.begins_anew = form != Form::Split;
        let planted = self.plant_depths(&mut d, history, first);
        self.depths = Some(Box::new(d));
        let mut t = planted?;
        self.close_past(&mut t)?;
        Ok(t)
    }

    fn plant_depths(&mut self, d: &mut Depths, history: &[(usize, u32)], first: usize) -> Result<Tree, Error> {
        let mut atoms: Vec<Atom> = Vec::new();
        for (s, view, p) in d.start.belief(0, d.view) {
            for level in 0..first {
                let weight = d.prior.weight(level);
                #[cfg(test)]
                let weight = if self.fault == Some(Fault::Dropped) && d.form != Form::Split && level + 1 == first { 0.0 } else { weight };
                if weight > 0.0 {
                    atoms.push((s, self.mind_at(d, 1, level, view)?, p * weight));
                }
            }
            let Some(next) = d.prior.next(first) else { continue };
            let rest = d.prior.from(next);
            #[cfg(test)]
            let rest = if self.fault == Some(Fault::Lighter) && d.form != Form::Split { d.prior.from(next + 1) } else { rest };
            let item = match d.prior.last(next) {
                // One level is left, so it is known which one.
                true => self.mind_at(d, 1, next, view)?,
                #[cfg(test)]
                false if self.fault == Some(Fault::Random) => self.random[1],
                false if d.form == Form::Planner => {
                    #[cfg(test)]
                    let next = next + (self.fault == Some(Fault::Every)) as usize;
                    assert!(next > 0, "level 0 does not plan");
                    self.planner(d, view, next)?
                }
                false => self.stranger(d, view, next),
            };
            atoms.push((s, item, p * rest));
        }
        let mass = by_item(atoms).1;
        let mut t = if history.is_empty() {
            self.plant(0, LEVELS - 1, mass)?
        } else {
            let mass = mass.into_iter().map(|(item, mass)| (history.len(), item, mass)).collect();
            self.plant_later(0, LEVELS - 1, history.to_vec(), mass)?
        };
        t.again = None;
        Ok(t)
    }

    /// The stranger for a view of the other agent.
    fn stranger(&mut self, d: &mut Depths, view: u32, next: usize) -> u32 {
        let item = self.free(d, 1, view);
        if !d.strangers.iter().any(|x| x.view == view) {
            d.strangers.push(Stranger { item, view, next });
        }
        item
    }

    /// An agent that sees `view` at the start and about which nothing is assumed.
    fn free(&mut self, d: &mut Depths, agent: usize, view: u32) -> u32 {
        *d.free.entry((agent, view)).or_insert_with(|| {
            let possible = (1 << self.side[agent].n) - 1;
            let level = LEVELS - 1;
            self.items.push(Item { agent, level, possible, certain: 0, done: false, version: 0, worked: false, steps: 0, still: true, after: None, kind: Kind::Stranger, next: FxHashMap::default() });
            self.items.len() as u32 - 1
        })
    }

    /// What the levels from `next` on have in common when the other agent sees `view`: a mind that plans and holds agent i for a stranger.
    fn planner(&mut self, d: &mut Depths, view: u32, next: usize) -> Result<u32, Error> {
        if let Some(known) = d.strangers.iter().find(|x| x.view == view) {
            return Ok(known.item);
        }
        let mut atoms = Vec::new();
        for (s, other, p) in d.start.belief(1, view) {
            atoms.push((s, self.free(d, 0, other), p));
        }
        let item = self.tree_item(1, PLANNING, atoms)?;
        d.strangers.push(Stranger { item, view, next });
        Ok(item)
    }

    /// The first and only step of work on what stands for all levels that plan: which moves do its bounds rule out, whatever agent i does and did?
    /// If agent i can behave so that what this mind has seen is impossible, a mind of some level may hold it impossible and act at random from then on
    /// (`Config::refuted`). Such a mind does not plan any more, and anything may be done again.
    pub(in super::super) fn look_at_planner(&mut self, x: u32, steps: Vec<(usize, u32)>, mass: Vec<super::super::Waiting>) -> Result<(), Error> {
        let later = !steps.is_empty();
        let mut tree = self.plant_at(1, PLANNING, steps, mass)?;
        self.freshen(&mut tree, false);
        let ((least, most), v) = (self.reach(&tree), tree.verdict);
        self.counts.looked[PLANNING] += 1;
        #[cfg(test)]
        let later = later && self.fault != Some(Fault::Refuted);
        if later && least <= 1e-9 * most {
            self.items[x as usize].kind = Kind::Stranger;
        } else {
            self.items[x as usize].kind = Kind::Tree(Some(Box::new(tree)));
            self.hold(x, v);
        }
        let item = &mut self.items[x as usize];
        item.still = !item.done;
        // Every search where it waits has to hear that nothing is left to do about it.
        item.version += 1;
        self.changes.push(x);
        Ok(())
    }

    /// Whether this is agent i's own search and begins anew for one more level.
    pub(super) fn restarts(&self, t: &Tree) -> bool {
        t.level == LEVELS - 1 && self.begins_anew
    }

    /// Whether the levels that are not opened keep these two actions apart however the minds turn out that are opened: what no work can narrow is wider
    /// than what either of the two can still lead by. It is asked after 1, 2, 4, 8, ... rounds.
    pub(super) fn next_level(&mut self, t: &Tree, plans: &Plans, x: usize, b: Option<usize>) -> bool {
        let (n, rounds) = (self.side[t.agent].n, self.counts.rounds[t.level]);
        let (Some(b), Some(d)) = (b, self.depths.as_mut()) else { return false };
        if rounds - d.before < d.ask_at {
            return false;
        }
        d.ask_at = 2 * (rounds - d.before);
        let still: Vec<u32> = t.places.keys().copied().filter(|&item| self.items[item as usize].still).collect();
        let (mut sum, mut read) = (0.0, t.places.len());
        for item in still {
            let width = self.width_of(t, plans, item, x, Some(b));
            (sum, read) = (sum + width.all, read + width.read);
        }
        self.counts.reads[t.level] += read as u64;
        sum > max(-t.latest[b * n + x], -t.latest[x * n + b])
    }

    /// The mind of an agent at a level that sees `view` at the start: a belief over the states that it cannot tell apart and over the minds of the
    /// level below.
    fn mind_at(&mut self, d: &mut Depths, agent: usize, level: usize, view: u32) -> Result<u32, Error> {
        if level == 0 {
            return Ok(self.random[agent]);
        }
        if let Some(&item) = d.minds.get(&(agent, level, view)) {
            return Ok(item);
        }
        let belief = d.start.belief(agent, view);
        let item = if level == 1 {
            let mut support: Vec<(u32, f64)> = belief.iter().map(|x| (x.0, x.2)).collect();
            support.sort_unstable_by_key(|x| x.0);
            self.point_item(agent, support)
        } else {
            let mut atoms = Vec::with_capacity(belief.len());
            for (s, other, p) in belief {
                atoms.push((s, self.mind_at(d, 1 - agent, level - 1, other)?, p));
            }
            self.tree_item(agent, level, atoms)?
        };
        d.minds.insert((agent, level, view), item);
        Ok(item)
    }

    /// Without `Config::open_past` the models met at steps that are over are settled first, the earliest ones first. A stranger waits there.
    fn close_past(&mut self, t: &mut Tree) -> Result<(), Error> {
        let first = |minds: &Minds, t: &Tree| t.past.waiting().map(|late| late.item).find(|&x| !minds.items[x as usize].still);
        while !self.config.open_past
            && let Some(first) = first(self, t)
        {
            self.close(first)?;
            self.settle(t)?;
        }
        Ok(())
    }

    /// The lowest level that a stranger stands for becomes a real mind.
    pub(super) fn open_level(&mut self, t: &mut Tree, x: u32) -> Result<(), Error> {
        let mut d = self.depths.take().expect("strangers of this search");
        let result = self.open_next(&mut d, t, x);
        self.depths = Some(d);
        result?;
        self.close_past(t)
    }

    fn open_next(&mut self, d: &mut Depths, t: &mut Tree, x: u32) -> Result<(), Error> {
        self.allowed()?;
        let k = d.strangers.iter().position(|s| s.item == x).expect("a stranger of this search");
        let (view, level) = (d.strangers[k].view, d.strangers[k].next);
        let mut coming = vec![(level, d.prior.weight(level))];
        let mut next = d.prior.next(level + 1);
        let mut rest = next.map_or(0.0, |next| d.prior.from(next));
        if let Some(last) = next.filter(|&next| d.prior.last(next)) {
            coming.push((last, rest));
            (next, rest) = (None, 0.0);
        }
        #[cfg(test)]
        match self.fault {
            Some(Fault::Lighter) => rest = d.prior.from(level + 2),
            Some(Fault::Dropped) => coming.clear(),
            _ => {}
        }
        let mut minds = Vec::new();
        for (level, weight) in coming {
            if level > DEEPEST {
                return Err(Error::Budget(format!("levels, {DEEPEST}")));
            }
            let item = self.mind_at(d, 1 - t.agent, level, view)?;
            self.meet(item)?;
            minds.push((level, item, weight));
        }
        // From here on nothing can fail.
        let since = t.past.steps.len();
        for (level, item, weight) in minds {
            let mass = d.mass(view, weight);
            if since == NOW { self.arrive(t, 0, item, mass)? } else { self.arrive_late(t, since, item, mass)? }
            d.opened.push((level, view));
        }
        let mass = if next.is_some() { d.mass(view, rest) } else { Vec::new() };
        if since == NOW { self.thin(t, x, mass) } else { self.thin_late(t, since, x, mass) }
        match next {
            Some(next) => d.strangers[k].next = next,
            None => {
                // Nothing is left of it. Settled mass without any weight changes nothing.
                d.strangers.remove(k);
                let all = self.items[x as usize].possible;
                self.hold(x, Verdict { possible: all, certain: all });
            }
        }
        t.again = None;
        Ok(())
    }

    /// The mass that a stranger has left at the decision itself.
    fn thin(&mut self, t: &mut Tree, x: u32, mass: Vec<(u32, f64)>) {
        let side = &mut self.side[t.agent];
        let (own, others) = (side.n, side.others);
        let node = &mut t.nodes[0];
        let (mut up, mut lo) = (vec![0.0; own * others], vec![0.0; own * others]);
        for &(s, w) in &mass {
            let pair = side.pair(node.r, s);
            for k in 0..own * others {
                up[k] += w * pair.up[k];
                lo[k] += w * pair.lo[k];
            }
        }
        self.counts.lookups[t.level] += (mass.len() * own * others * if node.r == 1 { 1 } else { 2 }) as u64;
        let e = node.at[&x];
        let opened = (0..own).filter(|&a| node.acts[a].opened).fold(0, |m, a| m | 1 << a);
        if opened != 0 {
            node.fresh.push(e);
            node.renew |= opened;
        }
        let entry = &mut node.entries[e as usize];
        (entry.mass, entry.up, entry.lo, entry.alone) = (mass, up.into(), lo.into(), Box::default());
        entry.flows.clear();
        let all = (1 << own) - 1;
        self.refresh(t, 0, e as usize, all, all, 0);
        Self::mark(t, 0, all);
    }

    /// The widths of the strangers in the difference of two own actions, together, and the widest one.
    fn strange(&self, t: &Tree, x: usize, b: Option<usize>) -> (f64, Option<(u32, f64)>) {
        let own = self.side[t.agent].n;
        let (mut sum, mut widest) = (0.0, None);
        for stranger in self.depths.iter().flat_map(|d| d.strangers.iter()) {
            let mut width = t.past.width_of(stranger.item, t.past.steps.len());
            if let Some(&e) = t.nodes[0].at.get(&stranger.item) {
                let node = &t.nodes[0];
                let gap = |x: usize, b: usize| node.gaps[own * (own * e as usize + x) + b];
                width += match b {
                    Some(b) => -gap(b, x) - gap(x, b),
                    None => node.ends[2 * own * e as usize + own + x] - node.ends[2 * own * e as usize + x],
                };
            }
            sum += width;
            if width > widest.map_or(0.0, |w: (u32, f64)| w.1) {
                widest = Some((stranger.item, width));
            }
        }
        (sum, widest)
    }

    /// With `Config::needed`: neither of the two actions can be proven better while the strangers alone are wider than what either can still lead by,
    /// however the minds turn out that are opened. Then the next level has to be opened.
    pub(super) fn too_strange(&mut self, t: &Tree, x: usize, b: Option<usize>, narrow: f64) -> Option<Work> {
        let n = self.side[t.agent].n;
        let b = b?;
        let (sum, widest) = self.strange(t, x, Some(b));
        self.counts.reads[t.level] += 2 + 2 * self.depths.as_ref().map_or(0, |d| d.strangers.len()) as u64;
        let (least, most) = (t.latest[x * n + b], -t.latest[b * n + x]);
        let (item, width) = widest?;
        (sum > max(most, -least) && width > narrow).then_some(Work::Item(item, 0))
    }

    /// The widest stranger, if there is one that is wider than `narrow`.
    pub(super) fn strangest(&self, t: &Tree, x: usize, b: Option<usize>, narrow: f64) -> Option<Work> {
        self.strange(t, x, b).1.filter(|w| w.1 > narrow).map(|w| Work::Item(w.0, 0))
    }

    /// The weight that is not opened.
    pub fn unopened(&self) -> f64 {
        let part = |d: &Depths| fsum(d.strangers.iter().map(|x| d.mass(x.view, d.prior.from(x.next)).iter().map(|x| x.1).sum::<f64>()));
        self.depths.as_ref().map_or(0.0, |d| part(d))
    }

    /// At the end: the weight that is not opened, by what the other agent sees; the largest share that it can have after what agent i has seen; and by
    /// pair of own actions `[x * n + b]` the lower end of its part in value(x) - value(b).
    pub fn strange_part(&mut self, t: &mut Tree) -> (f64, f64, Vec<f64>) {
        let n = self.side[t.agent].n;
        let counts = self.counts.clone();
        let Some(d) = self.depths.clone() else { return (0.0, 0.0, vec![0.0; n * n]) };
        let left = self.unopened();
        let since = t.past.steps.len();
        let mut parts = vec![0.0; n * n];
        let share = if since == NOW {
            // The kept ends in the differences are not renewed for actions that are out of the question.
            let others = self.side[t.agent].others;
            for x in &d.strangers {
                let (entry, item) = (&t.nodes[0].entries[t.nodes[0].at[&x.item] as usize], &self.items[x.item as usize]);
                (0..n * n).filter(|k| k / n != k % n).for_each(|k| parts[k] += extremes(|c| entry.lo[k / n * others + c] - entry.up[k % n * others + c], item).0);
            }
            left
        } else if d.strangers.is_empty() {
            0.0
        } else {
            for (x, b) in (0..n).flat_map(|b| (0..b).map(move |x| (x, b))) {
                self.weigh(t, x, b);
                for stranger in &d.strangers {
                    let ends = t.past.ends_of(stranger.item, since);
                    // As in `Past::part`: what is held is the difference of the smaller number, x, less the larger one.
                    parts[x * n + b] += ends[2];
                    parts[b * n + x] -= ends[3];
                }
            }
            let most = fsum(d.strangers.iter().map(|x| t.past.ends_of(x.item, since)[1]));
            let rest = self.reach(t).0 - fsum(d.strangers.iter().map(|x| t.past.ends_of(x.item, since)[0]));
            most / (most + rest)
        };
        self.counts = counts;
        (left, share, parts)
    }
}
