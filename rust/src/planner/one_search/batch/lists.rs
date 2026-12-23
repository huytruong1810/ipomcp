//! What follows from an own action and from the states that a history holds with the possible actions of the models there, whatever their masses are. It is
//! found once in a decision for each such list.
//!
//! - Which pairs of a state and an action of the other agent pay or cost anything. The others have no part in an expected reward.
//! - What the own observations tell (`Alike`).

use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::super::{bits, Minds};
use super::alike::Alike;
use crate::planner::state_tables::Side;

/// The places in a list where an own action pays or costs anything, with the actions of the other agent for which it does.
pub type Paying = Rc<[(u32, u32)]>;

#[derive(Default)]
pub struct Lists {
    /// By agent, the number of a list of (state, possible actions); and how many there are of both.
    numbers: [FxHashMap<Box<[(u32, u32)]>, u32>; 2],
    many: u32,
    /// By list and own action.
    paying: FxHashMap<(u32, usize), Paying>,
    /// By list, for every place in it the own actions that pay or cost anything there.
    at_places: FxHashMap<u32, Rc<[u32]>>,
    /// The same; none where no own observation is drawn by chance.
    told: FxHashMap<(u32, usize), Option<Rc<Alike>>>,
    /// By agent: whether it has met a pair that pays and costs nothing, and whether an own observation that is drawn by chance. Until then nothing is
    /// looked for.
    unpaid: [bool; 2],
    drawn: [bool; 2],
    /// One for every pair looked at for its reward and for every law of own observations read off a step.
    pub made: u64,
}

/// For which of these actions of the other agent own action `a` pays or costs anything at `s`.
fn pays(side: &mut Side, a: usize, s: u32, law: u32) -> u32 {
    let from = a * side.others;
    let row = side.rewards(s, false);
    bits(law).filter(|&k| row[from + k] != 0.0).fold(0, |m, k| m | 1 << k)
}

impl Minds {
    /// The number of a list of (state, possible actions), in this order. `known` keeps it.
    fn number_of(&mut self, (agent, level): (usize, usize), all: &[(u32, u32)], known: &mut Option<u32>) -> u32 {
        *known.get_or_insert_with(|| {
            self.counts.equal[level] += all.len() as u64;
            let Lists { numbers, many, .. } = &mut self.batch.lists;
            if let Some(&number) = numbers[agent].get(all) {
                return number;
            }
            numbers[agent].insert(all.into(), *many);
            *many += 1;
            *many - 1
        })
    }

    /// Where own action `a` pays or costs anything.
    pub fn paying(&mut self, who: (usize, usize), all: &[(u32, u32)], known: &mut Option<u32>, a: usize) -> Paying {
        let agent = who.0;
        let (side, unpaid) = (&mut self.side[agent], &mut self.batch.lists.unpaid[agent]);
        *unpaid = *unpaid || all.iter().any(|&(s, law)| pays(side, a, s, law) != law);
        if !*unpaid {
            return (0..).zip(all).map(|(at, x)| (at, x.1)).collect();
        }
        let list = self.number_of(who, all, known);
        let (side, Lists { paying, made, .. }) = (&mut self.side[agent], &mut self.batch.lists);
        let new = paying.entry((list, a)).or_insert_with(|| {
            *made += all.iter().map(|x| x.1.count_ones() as u64).sum::<u64>();
            (0..).zip(all).map(|(at, &(s, law))| (at, pays(side, a, s, law))).filter(|x| x.1 != 0).collect()
        });
        new.clone()
    }

    /// For every place in a list the own actions that pay or cost anything there. None as long as everything has paid that was looked at.
    pub fn paying_at(&mut self, who: (usize, usize), all: &[(u32, u32)]) -> Option<Rc<[u32]>> {
        let (side, unpaid) = (&mut self.side[who.0], &mut self.batch.lists.unpaid[who.0]);
        let own = side.n;
        *unpaid = *unpaid || (0..own).any(|a| all.iter().any(|&(s, law)| pays(side, a, s, law) != law));
        if !*unpaid || all.is_empty() {
            return None;
        }
        let list = self.number_of(who, all, &mut None);
        if let Some(found) = self.batch.lists.at_places.get(&list) {
            return Some(found.clone());
        }
        let mut found = vec![0; all.len()];
        for a in 0..own {
            self.paying(who, all, &mut Some(list), a).iter().for_each(|x| found[x.0 as usize] |= 1 << a);
        }
        let found: Rc<[u32]> = found.into();
        self.batch.lists.at_places.insert(list, found.clone());
        Some(found)
    }

    /// What the own observations tell after `a`. None if none of them is drawn by chance.
    pub(super) fn told_after(&mut self, who: (usize, usize), all: &[(u32, u32)], known: &mut Option<u32>, a: usize) -> Option<Rc<Alike>> {
        let agent = who.0;
        let mut chance = |&(s, law): &(u32, u32)| bits(law).any(|k| self.side[agent].event(s, a, k).next.iter().any(|x| x.own.len() > 1));
        if !self.batch.lists.drawn[agent] && !all.iter().any(&mut chance) {
            return None;
        }
        self.batch.lists.drawn[agent] = true;
        let list = self.number_of(who, all, known);
        if let Some(found) = self.batch.lists.told.get(&(list, a)) {
            return found.clone();
        }
        let (mut laws, mut drawn) = (Vec::new(), false);
        for &(s, law) in all {
            for k in bits(law) {
                for x in self.side[agent].event(s, a, k).next.iter() {
                    drawn |= x.own.len() > 1;
                    laws.push(self.told[agent].number(&x.own));
                }
            }
        }
        self.batch.lists.made += laws.len() as u64;
        let found = drawn.then(|| self.told[agent].alike(laws));
        self.batch.lists.told.insert((list, a), found.clone());
        found
    }
}
