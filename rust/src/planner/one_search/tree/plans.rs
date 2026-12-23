//! Where the next step of a search goes: the widest open part of the plans of two own actions, or of one. The plans go on with the largest
//! upper values. Nothing here is a bound, so nothing here can make a proof wrong.
//!
//! A step changes little, so the plans of a pair are kept with what is open in them, and `Tree::news` tells them what has changed since they
//! were looked at last.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use indexmap::IndexSet;
use rustc_hash::{FxBuildHasher, FxHashMap};

use super::super::{bits, Minds, Order};
use super::{worst_action, Tree, Work};

/// The first of the widest parts of a list of which a few change at a time.
#[derive(Clone, Default)]
pub struct Widest {
    /// `[1]` the largest width, `[k]` the larger one of `[2 * k]` and `[2 * k + 1]`, the list itself from the middle on.
    widths: Vec<f64>,
}

impl Widest {
    /// How many numbers were read.
    pub fn set(&mut self, k: usize, width: f64) -> usize {
        let old = self.widths.len() / 2;
        if k >= old {
            let room = (k + 1).next_power_of_two();
            let mut widths = vec![0.0; 2 * room];
            widths[room..room + old].copy_from_slice(&self.widths[old..]);
            (1..room).rev().for_each(|k| widths[k] = Self::wider(&widths, k));
            self.widths = widths;
        }
        let (mut at, mut read) = (self.widths.len() / 2 + k, 0);
        self.widths[at] = width;
        while at > 1 {
            at /= 2;
            read += 2;
            let wider = Self::wider(&self.widths, at);
            if wider == self.widths[at] {
                break;
            }
            self.widths[at] = wider;
        }
        read
    }

    fn wider(widths: &[f64], k: usize) -> f64 {
        if widths[2 * k + 1] > widths[2 * k] { widths[2 * k + 1] } else { widths[2 * k] }
    }

    /// The first of the widest parts and its width; None if no part is wider than 0.
    pub fn first(&self) -> Option<(usize, f64)> {
        let widest = *self.widths.get(1).filter(|&&w| w > 0.0)?;
        let mut at = 1;
        while at < self.widths.len() / 2 {
            at = 2 * at + (self.widths[2 * at] != widest) as usize;
        }
        Some((at - self.widths.len() / 2, widest))
    }

    /// The places of all parts that are at least so wide.
    fn at_least(&self, least: f64) -> impl Iterator<Item = usize> {
        self.widths[self.widths.len() / 2..].iter().enumerate().filter(move |w| *w.1 >= least).map(|w| w.0)
    }
}

/// The other rule: every open part that the two plans meet with at least the probability `least` is worked on. When nothing so likely is open any
/// more, `least` falls to the largest probability of an open part, divided by `by`. A part that makes no difference to the two plans is passed over,
/// unless `every` part is wanted.
#[derive(Clone, Copy)]
pub struct Fall {
    pub by: f64,
    pub every: bool,
    pub least: f64,
}

impl Fall {
    pub fn new(by: f64, every: bool) -> Fall {
        assert!(by > 1.0, "the threshold has to fall");
        Fall { by, every, least: f64::INFINITY }
    }
}

/// What a part of this width and this probability counts for the choice.
pub(super) fn weight_of(t: &Tree, width: f64, probability: impl FnOnce() -> f64) -> f64 {
    if t.fall.is_some_and(|fall| fall.every || width > 0.0) { probability() } else { width }
}

/// What the plans have to hear of.
#[derive(Clone, Default)]
pub struct News {
    /// Histories whose ways on have changed, the action with the largest upper value or what lies behind an action, or that have lost a way.
    pub turned: Vec<u32>,
    /// Histories where settled mass has come or gone.
    pub gained: Vec<u32>,
    /// Items whose part at some place has changed.
    pub stirred: Vec<u32>,
}

impl News {
    fn len(&self) -> [usize; 3] {
        [self.turned.len(), self.gained.len(), self.stirred.len()]
    }

    /// Too long to be kept.
    pub fn long(&self) -> bool {
        self.len().iter().sum::<usize>() > 1 << 16
    }
}

/// A history in the plan of an own action: the action there, and the sum of the weights of the ways to it.
pub type Place = Option<(usize, f64)>;

/// The plans of `x` and of its rival, or of `x` alone.
#[derive(Clone, Default)]
pub struct Plans {
    /// How much of the news they have heard.
    heard: [usize; 3],
    /// By history: its place in each of the two plans.
    at: FxHashMap<u32, [Place; 2]>,
    /// The items met so far, and the width of each over all its places in these plans.
    items: IndexSet<u32, FxBuildHasher>,
    open: Widest,
    /// (history, action): the width of the settled mass that waits there.
    waits: IndexSet<(u32, usize), FxBuildHasher>,
    settled: Widest,
    /// With `Config::last`: the histories with one step to go, and the width of what is open there.
    last: IndexSet<u32, FxBuildHasher>,
    open_last: Widest,
}

impl Plans {
    /// The places of a history.
    pub fn of(&self, n: u32) -> [Place; 2] {
        self.at.get(&n).copied().unwrap_or_default()
    }

    /// The histories with one step to go where more than `narrow` is open, the widest first.
    pub fn widest_last(&self, narrow: f64) -> impl Iterator<Item = (u32, f64)> {
        let first = self.open_last.first().filter(|x| x.1 > narrow);
        let rest = std::iter::once_with(move || {
            let width = |k: usize| self.open_last.widths[self.open_last.widths.len() / 2 + k];
            let mut all: Vec<(usize, f64)> = self.open_last.at_least(narrow).map(|k| (k, width(k))).filter(|x| x.1 > narrow).collect();
            all.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            all.into_iter().skip(1)
        });
        first.into_iter().chain(rest.flatten().filter(move |_| first.is_some())).map(|(k, width)| (self.last[k], width))
    }
}

impl Minds {
    /// The histories of the plan that begins with own action `a` at the root and goes on with the largest upper values, or with the lower
    /// policy: each once and after all that lead to it, as (history, its action, the sum of the weights of the ways to it). A way has the
    /// probability of its observations as its weight, times `gamma` for each step.
    pub fn plan(t: &Tree, a: usize, upper: bool, gamma: f64) -> Vec<(u32, usize, f64)> {
        let mut out = vec![(0, a, 1.0)];
        let mut at: FxHashMap<u32, usize> = FxHashMap::default();
        let mut k = 0;
        while k < out.len() {
            let (n, a, weight) = out[k];
            for &(_, kid, factor) in &t.nodes[n as usize].acts[a].kids {
                let below = &t.nodes[kid as usize];
                if below.entries.is_empty() {
                    continue;
                }
                let i = *at.entry(kid).or_insert_with(|| {
                    out.push((kid, if upper { below.act_up } else { below.act_lo }, 0.0));
                    out.len() - 1
                });
                out[i].2 += weight * gamma * factor;
            }
            k += 1;
        }
        out
    }

    /// The place of a history in each of the two plans, from the places of those above it.
    fn places(&self, t: &Tree, plans: &Plans, n: u32) -> [Place; 2] {
        let (node, mut places) = (&t.nodes[n as usize], [None; 2]);
        for &(above, a, k) in node.above.iter().filter(|_| !node.entries.is_empty()) {
            for (place, there) in places.iter_mut().zip(plans.at.get(&above).into_iter().flatten()) {
                if let Some((_, weight)) = there.filter(|there| there.0 == a) {
                    let factor = t.nodes[above as usize].acts[a].kids[k].2;
                    *place = Some((node.act_up, place.map_or(0.0, |x: (usize, f64)| x.1) + weight * self.gamma * factor));
                }
            }
        }
        places
    }

    /// Brings the plans of `x` and `b` up to date. What waits in the past must have been weighed for them.
    fn renew_plans(&mut self, t: &Tree, plans: &mut Plans, x: usize, b: Option<usize>) {
        let own = self.side[t.agent].n;
        let heard = std::mem::replace(&mut plans.heard, t.news.len());
        let mut items = t.news.stirred[heard[2]..].to_vec();
        let mut histories: Vec<u32> = t.news.gained[heard[1]..].iter().copied().filter(|n| plans.at.contains_key(n)).collect();
        let mut read = items.len() + (t.news.gained.len() - heard[1]) + (t.news.turned.len() - heard[0]);
        // From the root down, since a place depends on those above it alone. With each history whether its ways on have changed.
        let mut next: BTreeMap<(Reverse<usize>, u32), bool> = BTreeMap::new();
        if plans.at.is_empty() {
            next.insert((Reverse(t.nodes[0].r), 0), true);
        }
        next.extend(t.news.turned[heard[0]..].iter().filter(|n| plans.at.contains_key(n)).map(|&n| ((Reverse(t.nodes[n as usize].r), n), true)));
        while let Some(((Reverse(r), n), turned)) = next.pop_first() {
            let node = &t.nodes[n as usize];
            let places = if n == 0 { [Some((x, 1.0)), b.map(|b| (b, 1.0))] } else { self.places(t, plans, n) };
            let old = plans.at.get(&n).copied().unwrap_or_default();
            read += 4 + 2 * node.above.len();
            if places == old && !turned {
                continue;
            }
            for a in bits(old.iter().chain(&places).flatten().fold(0, |m, place| m | 1 << place.0)) {
                // Those of a history that is gone have lost a way themselves.
                for kid in node.acts.get(a).into_iter().flat_map(|act| act.kids.iter()) {
                    next.entry((Reverse(r - 1), kid.1)).or_insert(false);
                    read += 1;
                }
            }
            if places != old {
                if places == [None; 2] { plans.at.remove(&n) } else { plans.at.insert(n, places) };
                items.extend(node.entries.iter().zip(&node.open).filter(|e| *e.1).map(|e| e.0.item));
                histories.push(n);
                read += node.entries.len();
            }
        }
        histories.sort_unstable();
        histories.dedup();
        for n in histories {
            let node = &t.nodes[n as usize];
            if t.last.holds(n) || plans.last.contains(&n) {
                let width = if t.last.holds(n) { self.open_last(t, plans, n) } else { 0.0 };
                read += 8 + plans.open_last.set(plans.last.insert_full(n).0, width);
                continue;
            }
            read += 2 * own;
            for a in 0..own {
                let weight: f64 = plans.at.get(&n).into_iter().flatten().flatten().filter(|place| place.0 == a).map(|place| place.1).sum();
                // A history that is gone counts nothing any more.
                let width = if node.r > 1 && node.settled.get(a).is_some_and(|&count| count > 0) { weight * (node.sum(own + a) - node.sum(a)) } else { 0.0 };
                if width > 0.0 || plans.waits.contains(&(n, a)) {
                    read += 4 + plans.settled.set(plans.waits.insert_full((n, a)).0, width);
                }
            }
        }
        items.sort_unstable();
        items.dedup();
        for item in items {
            let (width, _, places) = self.width_in(t, plans, item, x, b);
            read += places;
            if width > 0.0 || plans.items.contains(&item) {
                read += plans.open.set(plans.items.insert_full(item).0, width);
            }
        }
        self.counts.reads[t.level] += read as u64;
    }

    /// The width of an item over all its places in these plans, the action of it that is worst at the widest one, and how many numbers were read.
    fn width_in(&self, t: &Tree, plans: &Plans, x: u32, a: usize, b: Option<usize>) -> (f64, usize, usize) {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let Some(place) = t.places.get(&x).filter(|_| !self.too_small(x)) else { return (0.0, 0, 1) };
        let item = &self.items[x as usize];
        // The histories that both know, by number. The shorter list is gone through: a model that waits at many histories has few of them in a plan.
        let entry = |n: u32| t.nodes[n as usize].at.get(&x).map(|&e| (n, e as usize));
        let mut here: Vec<(u32, usize)> = if place.histories.len() <= plans.at.len() {
            place.histories.iter().filter(|n| plans.at.contains_key(n)).filter_map(|&n| entry(n)).collect()
        } else {
            plans.at.keys().filter_map(|&n| entry(n)).collect()
        };
        here.sort_unstable();
        let (mut sum, mut widest, mut read) = (0.0, (0.0, 0), place.histories.len().min(plans.at.len()) + place.late.len());
        let mut found = |width: f64, worst: &dyn Fn() -> usize| {
            sum += width;
            if width > widest.0 {
                widest = (width, if self.config.inside.contains(&Order::Threat) { worst() } else { 0 });
            }
        };
        for late in place.late.iter().filter_map(|&k| t.past.late(k)) {
            // In the past the largest probability that the part may still have.
            found(weight_of(t, late.ends[3] - late.ends[2], || late.ends[1]), &|| self.worst_late(t, late, a));
        }
        for (n, e) in here {
            let (at, node) = (&plans.at[&n], &t.nodes[n as usize]);
            let entry = &node.entries[e];
            let row = |bounds: &[f64], a: usize, k: usize| bounds[a * others + k];
            let mass = || entry.mass.iter().map(|x| x.1).sum::<f64>();
            read += 4 + if t.fall.is_some() { entry.mass.len() } else { 0 };
            if n == 0 {
                let ends = &node.ends[2 * own * e..2 * own * (e + 1)];
                match b {
                    // The two plans meet here, so their difference is one part.
                    Some(b) => {
                        let width = -node.gaps[own * (own * e + b) + a] - node.gaps[own * (own * e + a) + b];
                        found(weight_of(t, width, mass), &|| worst_action(|k| row(&entry.lo, a, k) - row(&entry.up, b, k), item));
                    }
                    None => found(weight_of(t, ends[own + a] - ends[a], mass), &|| worst_action(|k| row(&entry.lo, a, k), item)),
                }
                continue;
            }
            for (rival, &(a, weight)) in at.iter().enumerate().filter_map(|(k, place)| Some((k, place.as_ref()?))) {
                let ends = &node.ends[2 * own * e..2 * own * (e + 1)];
                let worst = || worst_action(|k| if rival == 0 { row(&entry.lo, a, k) } else { -row(&entry.up, a, k) }, item);
                found(weight_of(t, weight * (ends[own + a] - ends[a]), || weight * mass()), &worst);
            }
        }
        (sum, widest.1, read)
    }

    /// The widest open part of the first of these plans that has one: a plan is the difference of two actions or one action's value. Parts of
    /// at most the width `narrow` are left alone.
    pub(super) fn choose(&mut self, t: &mut Tree, wanted: &[(usize, Option<usize>)], narrow: f64) -> Vec<Work> {
        for &(x, b) in wanted {
            if Self::waits(t) {
                let b = b.expect("only differences while mass waits in the past");
                self.weigh(t, x, b);
                if let Some(work) = self.past_first(t, x, b, narrow).filter(|_| t.fall.is_none()) {
                    return vec![work];
                }
            } else if self.config.branch {
                let node = &t.nodes[0];
                let width = |a: usize| node.up[a] - node.lo[a];
                let a = b.filter(|&b| width(b) > width(x)).unwrap_or(x);
                match self.follow(t, 0, a, 1.0, narrow) {
                    Some(work) => return vec![work],
                    None => continue,
                }
            } else if self.config.single {
                match self.widest_place(t, x, b).filter(|w| w.0 > narrow) {
                    Some(widest) => return vec![widest.1],
                    None => continue,
                }
            }
            let mut plans = t.plans.remove(&(x, b)).unwrap_or_default();
            self.renew_plans(t, &mut plans, x, b);
            let settled = plans.settled.first().filter(|w| w.1 > narrow).map(|(k, width)| (Work::Own(plans.waits[k].0, plans.waits[k].1), width));
            let open = plans.open.first().filter(|w| w.1 > narrow);
            if let Some(fall) = t.fall {
                let work = match settled {
                    Some((work, _)) => vec![work],
                    None => self.likely(t, &plans, (x, b), narrow, fall),
                };
                t.plans.insert((x, b), plans);
                if !work.is_empty() {
                    return work;
                }
                continue;
            }
            let last = self.widest_last(t, &plans, narrow).filter(|last| last.1 > settled.map_or(0.0, |x| x.1) && last.1 > open.map_or(0.0, |x| x.1));
            if let Some((items, _)) = last {
                t.plans.insert((x, b), plans);
                return items.into_iter().map(|x| Work::Item(x, 0)).collect();
            }
            let on = |k: usize| Work::Item(plans.items[k], self.width_in(t, &plans, plans.items[k], x, b).1);
            let work = match (settled, open) {
                (None, None) => Vec::new(),
                (Some((work, _)), None) => vec![work],
                (Some((work, width)), Some(open)) if self.config.own_first || width >= open.1 => vec![work],
                (_, Some((_, width))) if self.config.half => plans.open.at_least(0.5 * width).map(on).collect(),
                (_, Some((k, _))) => vec![on(k)],
            };
            t.plans.insert((x, b), plans);
            if !work.is_empty() {
                return work;
            }
        }
        Vec::new()
    }

    /// With `Tree::fall`: all open parts of these plans that are likely enough.
    fn likely(&mut self, t: &mut Tree, plans: &Plans, (x, b): (usize, Option<usize>), narrow: f64, mut fall: Fall) -> Vec<Work> {
        let likeliest = f64::max(plans.open.first().map_or(0.0, |x| x.1), plans.open_last.first().map_or(0.0, |x| x.1));
        if likeliest <= narrow {
            return Vec::new();
        }
        if likeliest < fall.least {
            fall.least = likeliest / fall.by;
            t.fall = Some(fall);
        }
        let on = |k: usize| Work::Item(plans.items[k], self.width_in(t, plans, plans.items[k], x, b).1);
        let mut work: Vec<Work> = plans.open.at_least(fall.least).map(on).collect();
        work.extend(self.likely_last(t, plans, fall.least).into_iter().map(|x| Work::Item(x, 0)));
        work
    }

    /// The kept plans hold what new ones find, up to rounding. A width that is not above 0 is as good as none: with `Config::joint` the upper end of
    /// an item at one place may lie below its lower end.
    #[cfg(test)]
    pub(super) fn check_plans(&mut self, t: &Tree, plans: &Plans, x: usize, b: Option<usize>) -> Result<(), String> {
        let (mut kept, mut new) = (plans.clone(), Plans::default());
        self.renew_plans(t, &mut kept, x, b);
        self.renew_plans(t, &mut new, x, b);
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-10 * self.largest[t.agent];
        fn widths<K: Copy + Ord>(keys: &IndexSet<K, FxBuildHasher>, widths: &Widest) -> std::collections::BTreeMap<K, f64> {
            keys.iter().enumerate().map(|(k, &key)| (key, widths.widths[widths.widths.len() / 2 + k])).filter(|w| w.1 > 0.0).collect()
        }
        fn differ<K: Copy + Ord>(x: &std::collections::BTreeMap<K, f64>, y: &std::collections::BTreeMap<K, f64>, near: impl Fn(f64, f64) -> bool) -> Option<K> {
            x.keys().chain(y.keys()).copied().find(|k| !near(x.get(k).copied().unwrap_or(0.0), y.get(k).copied().unwrap_or(0.0)))
        }
        if kept.at.len() != new.at.len() || new.at.iter().any(|(n, places)| kept.at.get(n) != Some(places)) {
            return Err(format!("the plans of {x} and {b:?} hold {} histories, new ones {}", kept.at.len(), new.at.len()));
        }
        if let Some(item) = differ(&widths(&kept.items, &kept.open), &widths(&new.items, &new.open), near) {
            return Err(format!("the plans of {x} and {b:?} have another width of item {item} than new ones"));
        }
        if let Some(place) = differ(&widths(&kept.waits, &kept.settled), &widths(&new.waits, &new.settled), near) {
            return Err(format!("the plans of {x} and {b:?} have another width of the settled mass at {place:?} than new ones"));
        }
        if let Some(n) = differ(&widths(&kept.last, &kept.open_last), &widths(&new.last, &new.open_last), near) {
            return Err(format!("the plans of {x} and {b:?} have another width of what is open at history {n}, with one step to go, than new ones"));
        }
        Ok(())
    }

    /// The last resort: any part of these plans that is open at all, whatever its width.
    pub(super) fn anything(&mut self, t: &Tree, wanted: &[usize]) -> Option<Work> {
        for (n, a, _) in wanted.iter().flat_map(|&a| Self::plan(t, a, true, 1.0)) {
            let node = &t.nodes[n as usize];
            self.counts.reads[t.level] += node.entries.len() as u64;
            if node.r > 1 && node.settled[a] > 0 {
                return Some(Work::Own(n, a));
            }
            if let Some(e) = (0..node.open.len()).find(|&e| node.open[e] && !self.too_small(node.entries[e].item)) {
                return Some(Work::Item(node.entries[e].item, self.items[node.entries[e].item as usize].possible.trailing_zeros() as usize));
            }
            if let Some(x) = t.last.first(n) {
                return Some(Work::Item(x, 0));
            }
        }
        None
    }

    // ------------------------------------------------------------ `Config::branch` and `Config::single`

    /// With `branch`: at every history the widest of the mass that waits, the items and the histories below, until it is no history.
    fn follow(&mut self, t: &Tree, n: u32, a: usize, weight: f64, narrow: f64) -> Option<Work> {
        let (own, others) = (self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[n as usize];
        self.counts.reads[t.level] += (3 * node.entries.len() + 3 * node.acts[a].kids.len()) as u64;
        let (mut best, mut work, mut down) = (narrow, None, None);
        for (e, entry) in node.entries.iter().enumerate().filter(|x| node.open[x.0]) {
            let width = weight * (node.ends[2 * own * e + own + a] - node.ends[2 * own * e + a]);
            if width > best {
                (best, work) = (width, Some(Work::Item(entry.item, worst_action(|k| entry.lo[a * others + k], &self.items[entry.item as usize]))));
            }
        }
        let waiting = weight * node.waiting(a);
        if waiting > best && node.r > 1 {
            (best, work) = (waiting, Some(Work::Own(n, a)));
        }
        for &(_, kid, factor) in &node.acts[a].kids {
            let (below, weight) = (&t.nodes[kid as usize], weight * self.gamma * factor);
            let width = weight * (below.up[below.act_up] - below.lo[below.act_lo]);
            if width > best {
                (best, down) = (width, Some((kid, weight)));
            }
        }
        match down {
            Some((kid, weight)) => self.follow(t, kid, t.nodes[kid as usize].act_up, weight, narrow).or(work),
            None => work,
        }
    }

    /// With `single`: the widest open part at one place in the plan that begins with own action `a` at history `n`.
    pub(super) fn widest_below(&mut self, t: &mut Tree, n: u32, a: usize) {
        let (gamma, own, others) = (self.gamma, self.side[t.agent].n, self.side[t.agent].others);
        let node = &t.nodes[n as usize];
        self.counts.reads[t.level] += (3 * node.entries.len() + 3 * node.acts[a].kids.len()) as u64;
        let mut wide = None;
        for &(_, kid, factor) in &node.acts[a].kids {
            let kid = &t.nodes[kid as usize];
            if let Some((width, place)) = kid.acts[kid.act_up].wide {
                wider(&mut wide, gamma * factor * width, place);
            }
        }
        for (e, entry) in node.entries.iter().enumerate().filter(|x| n > 0 && node.open[x.0]) {
            let width = node.ends[2 * own * e + own + a] - node.ends[2 * own * e + a];
            wider(&mut wide, width, Work::Item(entry.item, worst_action(|k| entry.lo[a * others + k], &self.items[entry.item as usize])));
        }
        if node.r > 1 {
            wider(&mut wide, node.waiting(a), Work::Own(n, a));
        }
        t.nodes[n as usize].acts[a].wide = wide;
    }

    /// With `single`: the widest open part at one place of these plans.
    fn widest_place(&mut self, t: &Tree, x: usize, b: Option<usize>) -> Option<(f64, Work)> {
        let (node, own, others) = (&t.nodes[0], self.side[t.agent].n, self.side[t.agent].others);
        let mut best = node.acts[x].wide;
        if let Some((width, place)) = b.and_then(|b| node.acts[b].wide) {
            wider(&mut best, width, place);
        }
        for (e, entry) in node.entries.iter().enumerate().filter(|y| node.open[y.0]) {
            let item = &self.items[entry.item as usize];
            let (width, worst) = match b {
                Some(b) => {
                    let gaps = &node.gaps[own * own * e..own * own * (e + 1)];
                    (-gaps[b * own + x] - gaps[x * own + b], worst_action(|k| entry.lo[x * others + k] - entry.up[b * others + k], item))
                }
                None => (node.ends[2 * own * e + own + x] - node.ends[2 * own * e + x], worst_action(|k| entry.lo[x * others + k], item)),
            };
            wider(&mut best, width, Work::Item(entry.item, worst));
        }
        self.counts.reads[t.level] += (3 * node.entries.len()) as u64;
        best
    }
}

fn wider(best: &mut Option<(f64, Work)>, width: f64, place: Work) {
    if width > best.map_or(0.0, |x| x.0) {
        *best = Some((width, place));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::PyRandom;

    #[test]
    fn the_first_of_the_widest_parts() {
        let mut rng = PyRandom::from_text("one-search/widest");
        let (mut widest, mut list) = (Widest::default(), Vec::new());
        for _ in 0..5000 {
            let (k, width) = (rng.choice(list.len() + 3), rng.choice(20) as f64 / 4.0 - 1.0);
            if k >= list.len() {
                list.resize(k + 1, 0.0);
            }
            list[k] = width;
            widest.set(k, width);
            let most = list.iter().copied().fold(0.0, f64::max);
            assert_eq!(widest.first(), list.iter().position(|&w| w == most).filter(|_| most > 0.0).map(|k| (k, most)));
        }
        assert!(list.len() > 100);
    }
}
