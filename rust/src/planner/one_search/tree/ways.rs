//! The ways to the histories of a search. Several lead to one history as long as the same has come by each of them, up to a factor of the way: what
//! follows is then worked out once.
//!
//! Ways of one action that bring the same go on together. A way that brings something else than the others to its history gets a copy of it, and
//! where all that has come by a way is what another history holds, it leads to that one from then on. Two masses are held to be the same only if all
//! their atoms were compared; two histories that were one once hold the same up to then, so only what has come to each of them since is.
//!
//! Masses that are equal up to rounding are held to be the same. `Whole::loose` adds up what this leaves out: whatever comes when, what a way has
//! brought is never further than `SAME` of its mass from what its history holds.

use super::super::{distance, Atom, Minds, SAME};
#[cfg(test)]
use super::Onward;
use super::{sorted_by_item, Act, Log, Node, Tree, Way};
use crate::belief::Error;
use crate::num::max;

/// All mass that has come to a history, in the scale of the history.
#[derive(Clone, Default)]
pub struct Whole {
    pub came: Log<Atom>,
    total: f64,
    /// The weights once more, each times a number between 1 and 2 that stands for its item and state, added up: the share in the total is the same
    /// for the same mass in any scale. It finds what may be the same and proves nothing.
    print: f64,
    /// How far what has come by one of the ways can be from what is here, by the sum of the absolute differences in the scale of the history.
    loose: f64,
}

/// By this part of it such a share can be another one through rounding.
const CLOSE: f64 = 1e-11;

/// Ways of one action that go on together.
struct Group {
    /// The history that they have led to so far.
    old: Option<u32>,
    /// What comes by the first of them, in the scale of that history, and `added_up` of it.
    atoms: Vec<Atom>,
    sums: (f64, f64),
    /// How far from it what comes by the others is at most.
    loose: f64,
    /// (observation, place in `Act::kids`, the mass here for a mass of 1 there)
    ways: Vec<(u32, Option<usize>, f64)>,
}

/// These weights added up, and so for `Whole::print`.
fn added_up(atoms: &[Atom]) -> (f64, f64) {
    atoms.iter().fold((0.0, 0.0), |sum, &(s, m, w)| (sum.0 + w, sum.1 + w * number_of(s, m)))
}

/// The bits of both are mixed as in SplitMix64.
fn number_of(state: u32, item: u32) -> f64 {
    let mut x = ((item as u64) << 32 | state as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    1.0 + ((x ^ (x >> 31)) >> 12) as f64 / (1u64 << 52) as f64
}

fn atoms_of(node: &Node) -> impl Iterator<Item = Atom> {
    node.entries.iter().flat_map(|e| e.mass.iter().map(|&(s, w)| (s, e.item, w)))
}

impl Minds {
    /// New mass comes to the histories behind own action `a` at history `n`: by observation its atoms, sorted by item and state. What is read is what
    /// arrives, and what `Minds::known` compares.
    pub(super) fn deliver(&mut self, t: &mut Tree, n: u32, a: usize, arriving: Vec<(u32, Vec<Atom>)>) -> Result<(), Error> {
        let mut groups: Vec<Group> = Vec::new();
        for (o, mut atoms) in arriving {
            let kids = &t.nodes[n as usize].acts[a].kids;
            let way = kids.iter().position(|kid| kid.0 == o);
            let (old, factor) = way.map_or((None, 1.0), |k| (Some(kids[k].1), kids[k].2));
            atoms.iter_mut().for_each(|x| x.2 /= factor);
            let sums = added_up(&atoms);
            // Ways to a history have its scale, new ones may have any.
            let size = |group: &Group| if old.is_none() { sums.0 } else { group.sums.0 };
            let alike = |group: &Group| group.old == old && (group.sums.1 / group.sums.0 - sums.1 / sums.0).abs() <= CLOSE;
            let mut found = None;
            for (k, group) in groups.iter().enumerate().filter(|x| self.config.merge && alike(x.1)) {
                self.counts.reads[t.level] += atoms.len() as u64;
                let far = distance(&group.atoms, &atoms, (group.sums.0, size(group)));
                if far <= SAME {
                    found = Some((k, far));
                    break;
                }
            }
            match found {
                Some((k, far)) => {
                    let group = &mut groups[k];
                    group.ways.push((o, way, if old.is_none() { sums.0 / group.sums.0 } else { factor }));
                    group.loose = max(group.loose, far * group.sums.0);
                }
                None => groups.push(Group { old, atoms, sums, loose: 0.0, ways: vec![(o, way, factor)] }),
            }
        }
        groups.into_iter().try_for_each(|group| self.go_together(t, n, a, group))
    }

    /// These ways lead from now on to a history known already that holds the same as each of them, or else, with what comes now, to the one that they
    /// have led to so far, and to a copy of it if others lead there too.
    fn go_together(&mut self, t: &mut Tree, n: u32, a: usize, group: Group) -> Result<(), Error> {
        let r = t.nodes[n as usize].r - 1;
        let known = if self.config.merge { self.known(t, r, &group) } else { None };
        let Group { old, atoms, sums, loose, ways } = group;
        let (kid, scale) = match (known, old) {
            (Some((known, factor, loose)), _) => {
                let whole = &mut t.nodes[known as usize].whole;
                whole.loose = max(whole.loose, loose);
                (known, factor)
            }
            (None, Some(old)) if t.nodes[old as usize].above.len() == ways.len() => (old, 1.0),
            (None, Some(old)) => (self.split(t, old), 1.0),
            (None, None) => (self.new_node(t, r, Vec::new()), 1.0),
        };
        for (o, way, factor) in ways {
            let (kids, new) = (&mut t.nodes[n as usize].acts[a].kids, (o, kid, factor * scale));
            let k = way.unwrap_or(kids.len());
            let before = way.map(|k| std::mem::replace(&mut kids[k], new).1);
            if before.is_none() {
                kids.push(new);
            }
            if before == Some(kid) {
                continue;
            }
            t.nodes[kid as usize].above.push((n, a, k));
            let Some(before) = before else { continue };
            if t.nodes[before as usize].policy != t.nodes[kid as usize].policy {
                t.policies += 1;
                let node = &mut t.nodes[n as usize];
                node.acts[a].changed = t.policies;
                node.renew |= 1 << a;
                node.moved |= 1 << a;
            }
            self.leave(t, before, (n, a, k));
        }
        if known.is_some() {
            return Ok(());
        }
        self.counts.nodes[t.level] += (t.nodes[kid as usize].entries.is_empty() || old.is_some_and(|x| x != kid)) as u64;
        Self::forget(t, kid);
        if self.config.merge {
            let whole = &mut t.nodes[kid as usize].whole;
            (whole.total, whole.print, whole.loose) = (whole.total + sums.0, whole.print + sums.1, whole.loose + loose);
            atoms.iter().for_each(|&x| whole.came.push(x));
            t.index.insert((r, (whole.print / whole.total).to_bits(), kid));
        }
        for same in atoms.chunk_by(|x, y| x.1 == y.1) {
            self.arrive(t, kid, same[0].1, same.iter().map(|x| (x.0, x.2)).collect())?;
        }
        Ok(())
    }

    /// A history that holds, up to a factor, what these ways have brought when what comes now is there: with this factor, and with how far what they
    /// have brought is from what is there at most.
    fn known(&mut self, t: &Tree, r: usize, group: &Group) -> Option<(u32, f64, f64)> {
        let Group { old, atoms, sums, .. } = group;
        let here = old.map(|old| &t.nodes[old as usize]);
        let before = here.map_or((0.0, 0.0, 0.0), |here| (here.whole.total, here.whole.print, here.whole.loose));
        let (total, print, loose) = (before.0 + sums.0, before.1 + sums.1, before.2 + group.loose);
        let share = |by: f64| (print / total * by).to_bits();
        self.counts.reads[t.level] += (t.index.len() + 1).ilog2() as u64 + 1;
        for &(.., known) in t.index.range((r, share(1.0 - CLOSE), 0)..=(r, share(1.0 + CLOSE), u32::MAX)).filter(|x| Some(x.2) != *old) {
            let there = &t.nodes[known as usize];
            // Two that were one once have one scale, unless not as much has come to both since.
            let since = here.filter(|_| (total - there.whole.total).abs() <= CLOSE * total).and_then(|here| here.whole.came.apart(&there.whole.came));
            let factor = if since.is_some() { 1.0 } else { total / there.whole.total };
            let (mut mine, its) = since.unwrap_or_else(|| (here.into_iter().flat_map(atoms_of).collect(), atoms_of(there).collect()));
            self.counts.reads[t.level] += (mine.len() + its.len()) as u64;
            mine.extend_from_slice(atoms);
            let far = loose / total + distance(&sorted_by_item(mine), &sorted_by_item(its), (total, total / factor));
            if far <= SAME {
                return Some((known, factor, far * there.whole.total));
            }
        }
        None
    }

    /// A copy of history `n`, to which no way leads yet.
    fn split(&mut self, t: &mut Tree, n: u32) -> u32 {
        let (copy, laid) = (t.nodes.len() as u32, t.laid);
        // The two share the lists of what has come and of what has changed so far.
        let old = &mut t.nodes[n as usize];
        let (came, stirred) = (old.whole.came.fork(), old.stirred.as_mut().map(Log::fork));
        let mut node = old.clone();
        (node.above, node.dirty, node.held, node.whole.came) = (Vec::new(), 0, None, came);
        (node.copied, node.stirred) = (stirred.as_ref().map(|stirred| (n, stirred.len(), laid)), stirred);
        for (a, act) in node.acts.iter().enumerate() {
            act.kids.iter().enumerate().for_each(|(k, x)| t.nodes[x.1 as usize].above.push((copy, a, k)));
        }
        for (e, entry) in node.entries.iter().enumerate() {
            if let Some(place) = t.places.get_mut(&entry.item) {
                place.histories.push((copy, e as u32));
            }
        }
        self.counts.reads[t.level] += (node.entries.len() + node.worst.len()) as u64;
        self.counts.reads[t.level] += node.widths.iter().map(|widths| widths.1.own()).sum::<usize>() as u64;
        let returns = |act: &Act| act.returns.values().map(|x| x.parts.len()).sum::<usize>();
        self.counts.reads[t.level] += node.acts.iter().map(|act| act.kids.len() + returns(act)).sum::<usize>() as u64;
        t.nodes.push(node);
        copy
    }

    /// One way to history `n` is gone. Without any the history is gone as well, and so are the ways that go on from it.
    fn leave(&mut self, t: &mut Tree, n: u32, from: Way) {
        t.news.turned.push(n);
        let above = &mut t.nodes[n as usize].above;
        above.swap_remove(above.iter().position(|x| *x == from).expect("a way to this history"));
        if !above.is_empty() {
            return;
        }
        Self::forget(t, n);
        // Nothing of it is kept but its place in the list: a search leaves more histories than it holds.
        let gone = Node { copied: t.nodes[n as usize].copied, ..Node::new(t.nodes[n as usize].r, 0, false, Vec::new(), 0) };
        let node = std::mem::replace(&mut t.nodes[n as usize], gone);
        self.counts.reads[t.level] += node.acts.iter().map(|act| act.kids.len()).sum::<usize>() as u64;
        t.news.stirred += node.entries.len() - node.ready.len();
        for (a, act) in node.acts.iter().enumerate() {
            act.kids.iter().enumerate().for_each(|(k, x)| self.leave(t, x.1, (n, a, k)));
        }
    }

    /// Takes a history out of the index.
    fn forget(t: &mut Tree, n: u32) {
        let node = &t.nodes[n as usize];
        if node.whole.total > 0.0 {
            t.index.remove(&(node.r, (node.whole.print / node.whole.total).to_bits(), n));
        }
    }

    /// What has come by every way, worked out again from what has gone on, is what the history holds, up to the factor of the way.
    #[cfg(test)]
    pub(super) fn check_ways(&mut self, t: &Tree) -> Result<(), String> {
        for (n, node) in t.nodes.iter().enumerate() {
            for (a, act) in node.acts.iter().enumerate() {
                let (mut flat, mut reward) = (Onward::default(), 0.0);
                for e in (0..node.entries.len()).filter(|&e| node.entries[e].passed >> a & 1 == 1) {
                    self.onward(t, (n as u32, e, a), &mut flat, &mut reward).map_err(|e| e.to_string())?;
                }
                let flat = flat.atoms;
                if let Some(x) = flat.iter().find(|x| !act.kids.iter().any(|kid| kid.0 == x.0)) {
                    return Err(format!("history {n}: observation {} after action {a} leads nowhere", x.0));
                }
                for (k, &(o, kid, factor)) in act.kids.iter().enumerate() {
                    let there = &t.nodes[kid as usize];
                    let its: Vec<Atom> = sorted_by_item(atoms_of(there).map(|x| (x.0, x.1, x.2 * factor)).collect());
                    let mine: Vec<Atom> = sorted_by_item(flat.iter().filter(|x| x.0 == o).map(|x| (x.2, x.1, x.3)).collect());
                    // Half as much again for what the numbers lose on their ways.
                    let size = added_up(&mine).0;
                    if !(mine.is_empty() && its.is_empty() || distance(&mine, &its, (size, size)) <= 1.5 * SAME) {
                        return Err(format!("history {n}: observation {o} after action {a} leads to a history that holds something else"));
                    }
                    if !there.above.contains(&(n as u32, a, k)) {
                        return Err(format!("history {n}: observation {o} after action {a} leads to a history that does not know of it"));
                    }
                }
            }
            let leads = |&(above, a, k): &Way| t.nodes[above as usize].acts.get(a).and_then(|act| act.kids.get(k)).is_some_and(|kid| kid.1 as usize == n);
            if !node.above.iter().all(leads) {
                return Err(format!("history {n} is told of a way that does not lead to it"));
            }
        }
        // Rounding takes no more than a tenth of the room that the search for the same mass has.
        for (n, node) in t.nodes.iter().enumerate().filter(|x| self.config.merge && x.0 > 0 && x.1.whole.total > 0.0) {
            let (total, print) = added_up(&sorted_by_item(atoms_of(node).collect()));
            let share = node.whole.print / node.whole.total;
            if node.whole.loose > SAME * node.whole.total {
                return Err(format!("history {n} is held to be further from what has come to it than any two that are the same"));
            }
            if (print / total - share).abs() > 0.1 * CLOSE || !t.index.contains(&(node.r, share.to_bits(), n as u32)) {
                return Err(format!("history {n} is not found by what it holds"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::build;
    use crate::planner::{one_search::Config, variants};

    /// Two ways that bring the same lead to one history. They part when they bring other mass, also if it is as much, and lead to one again as soon
    /// as the same has come by both.
    #[test]
    fn ways_part_and_meet_again() {
        let physics = variants::physics("tiger-joint").unwrap();
        let mut minds = Minds::new(&physics, 3, 0.9, Config::default());
        let mut t = minds.root_of(&build(&physics, 2)).unwrap();
        let item = t.nodes[0].entries[0].item;
        // By the second way three times as much of everything. (The masses by state of the first one, those of the second one before that, one history?)
        let steps = [([1.0, 0.0], [1.0, 0.0], true), ([0.5, 0.25], [0.25, 0.5], false), ([0.0, 0.25], [0.25, 0.0], true), ([0.25, 0.25], [0.25, 0.25], true)];
        let mut histories = Vec::new();
        for (first, second, one) in steps {
            let atoms = |mass: [f64; 2], by: f64| (0..2).filter(|&s| mass[s as usize] > 0.0).map(|s| (s, item, by * mass[s as usize])).collect::<Vec<Atom>>();
            minds.deliver(&mut t, 0, 0, vec![(0, atoms(first, 1.0)), (1, atoms(second, 3.0))]).unwrap();
            let kids = &t.nodes[0].acts[0].kids;
            assert_eq!((kids.len(), kids[0].1 == kids[1].1), (2, one), "after {first:?} and {second:?}");
            assert!((kids[1].2 / kids[0].2 - 3.0).abs() < 1e-12, "the factors {} and {}", kids[0].2, kids[1].2);
            let there: usize = t.nodes[1..].iter().filter(|node| !node.entries.is_empty()).count();
            assert_eq!(there, if one { 1 } else { 2 }, "histories with mass after {first:?} and {second:?}");
            histories.push(kids[0].1);
        }
        assert_eq!(histories[2], histories[3], "a history that the same goes on to");
    }
}
