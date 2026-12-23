//! `Config::last`: models of level 1 by look-up. What they do is asked of `LevelOne`, which works out the averaged law of the other agent, its two
//! tables and the plans for the last steps once for all models. They need no table over joint actions and no graph of beliefs as in `floor.rs`; only
//! a model with two values so close together that rounding could tell them apart the wrong way is solved there (`Solved::close`).
//!
//! What is read with a belief is work and bookkeeping of level 1, like that of a search. What is made from the physics alone stands beside the tables
//! over states: a later decision finds all of it.

use std::rc::Rc;

use super::{bits, Item, Kind, Met, Minds, Verdict};
use crate::belief::Error;
use crate::planner::level_one::{Counts, LevelOne, Room, Solved};
use crate::num::max;
use crate::physics::Physics;

/// The models of level 1 of one agent.
pub(super) struct One {
    pub table: LevelOne,
    /// Its observations in the order of `LevelOne::after`.
    observations: Rc<[u32]>,
    /// How many models were solved in `floor.rs`.
    pub apart: u64,
}

impl One {
    pub fn new(physics: &Rc<dyn Physics>, agent: usize, gamma: f64, horizon: usize, last: usize) -> One {
        One { table: LevelOne::new(physics, agent, gamma, horizon, last), observations: physics.all_observations(agent), apart: 0 }
    }
}

impl Minds {
    /// Everything that was made from the physics alone: the products behind the tables over states, what the own observations tell, which pairs of a state
    /// and an action pay and, with `Config::last`, what models of level 1 share.
    pub fn made(&self) -> u64 {
        let shared = self.one.iter().flatten().map(|one| one.table.counts.making()).sum::<u64>();
        self.table_products().iter().sum::<u64>() + self.told.iter().map(|told| told.made).sum::<u64>() + self.batch.lists.made + shared
    }

    /// By agent all that `LevelOne` has counted, and the models solved in `floor.rs`.
    pub fn looked_up(&self) -> [(Counts, u64); 2] {
        [0, 1].map(|k| self.one[k].as_ref().map_or((Counts::default(), 0), |one| (one.table.counts, one.apart)))
    }

    fn ask_table<T>(&mut self, agent: usize, ask: impl FnOnce(&mut LevelOne) -> T) -> T {
        let left = self.cap.products.saturating_sub(self.counts.work() + self.made());
        let table = &mut self.one[agent].as_mut().expect("with Config::last").table;
        let before = table.counts;
        table.room = Room { products: table.spent().saturating_add(left), memory_kib: self.cap.memory_kib };
        let answer = ask(table);
        self.counts.updates[1] += table.counts.products - before.products;
        self.counts.lookups[1] += table.counts.lookups - before.lookups;
        self.counts.reads[1] += table.counts.reads - before.reads;
        self.counts.scaled[1] += table.counts.scaled - before.scaled;
        self.counts.equal[1] += table.counts.equal - before.equal;
        answer
    }

    /// The model of level 1 with this belief.
    pub(super) fn mind_item(&mut self, agent: usize, support: &[(u32, f64)]) -> u32 {
        let mind = self.ask_table(agent, |table| table.mind(support));
        self.item_with(agent, mind)
    }

    fn item_with(&mut self, agent: usize, mind: u32) -> u32 {
        if let Some(&item) = self.points[agent].get(&mind) {
            return item;
        }
        let all = (1 << self.side[agent].n) - 1;
        let item = self.add(agent, 1, Verdict { possible: all, certain: if all == 1 { all } else { 0 } }, Kind::Mind { mind, seen: false });
        self.points[agent].insert(mind, item);
        item
    }

    /// (observation, model) after an action of its own.
    pub(super) fn minds_after(&mut self, agent: usize, mind: u32, action: usize) -> Result<Vec<(u32, u32)>, Error> {
        let after = self.ask_table(agent, |table| table.after(mind, action))?;
        let observations = self.one[agent].as_ref().expect("with Config::last").observations.clone();
        Ok(after.into_iter().map(|(o, mind)| (observations[o as usize], self.item_with(agent, mind))).collect())
    }

    /// The first look at a model: what the two tables say about its actions.
    pub(super) fn look_up(&mut self, x: u32) -> Result<(), Error> {
        let Item { agent, kind: Kind::Mind { mind, seen }, .. } = self.items[x as usize] else { unreachable!("a model that is looked up") };
        if seen {
            return Ok(());
        }
        let (bounds, n) = (self.ask_table(agent, |table| table.look(mind))?, self.side[agent].n);
        let largest = |end: fn(&(f64, f64)) -> f64| bounds[..n].iter().map(end).fold(f64::NEG_INFINITY, max);
        let v = super::verdict(n, |x, b| bounds[x].0 - bounds[b].1, largest(|x| x.0), largest(|x| x.1), self.rounding[agent]);
        self.counts.reads[1] += 2 * n as u64;
        self.items[x as usize].kind = Kind::Mind { mind, seen: true };
        self.counts.looked[1] += 1;
        self.hold(x, v);
        self.counts.by_tables[1] += self.items[x as usize].done as u64;
        Ok(())
    }

    /// Solves a model, whether it was looked at or not.
    pub(super) fn solve_up(&mut self, x: u32) -> Result<(), Error> {
        let Item { agent, kind: Kind::Mind { mind, seen }, .. } = self.items[x as usize] else { unreachable!("a model that is looked up") };
        let Solved { possible, certain, close, .. } = self.ask_table(agent, |table| table.solve(mind))?;
        let v = if close || possible != certain { self.solve_apart(agent, mind)? } else { Verdict { possible, certain } };
        let item = &mut self.items[x as usize];
        assert!(v.possible & !item.possible == 0, "A best action was ruled out by the tables");
        (item.kind, item.worked) = (Kind::Mind { mind, seen: true }, true);
        self.counts.looked[1] += !seen as u64;
        self.counts.worked[1] += 1;
        self.learn(x, v);
        Ok(())
    }

    /// Solves a model by the search of `floor.rs`, which works out what is left between two values product by product.
    fn solve_apart(&mut self, agent: usize, mind: u32) -> Result<Verdict, Error> {
        self.one[agent].as_mut().expect("with Config::last").apart += 1;
        let belief = self.on_floor(agent, mind);
        let (mut v, kind) = self.point_of(agent, belief);
        let Kind::Point { point, .. } = kind else { unreachable!() };
        while v.possible != v.certain {
            self.allowed()?;
            let (side, counts) = (&mut self.side[agent], &mut self.counts);
            let (next, opened) = self.floor[agent].round(side, counts, &self.config, self.narrow[agent], self.rounding[agent], point, v.possible, None)?;
            self.counts.rounds[1] += (opened > 0) as u64;
            v = next;
        }
        Ok(v)
    }

    /// The belief of a model in the graph of `floor.rs`. A place of `LevelOne` stands there as the first of its states.
    fn on_floor(&mut self, agent: usize, mind: u32) -> u32 {
        let mut support = self.one[agent].as_ref().expect("with Config::last").table.belief(mind);
        support.sort_unstable_by_key(|x| x.0);
        self.floor[agent].model(support, self.side[agent].n)
    }

    /// For a proof, when a decision and its counts are complete: every model of level 1 moves into the graph of `floor.rs`, where plans are opened that can
    /// be written down. What is known about its actions stays.
    pub(super) fn move_to_floor(&mut self) {
        for agent in 0..2 {
            if self.one[agent].is_none() {
                continue;
            }
            self.points[agent].clear();
            for x in 0..self.items.len() {
                let Item { agent: whose, kind: Kind::Mind { mind, .. }, possible, .. } = self.items[x] else { continue };
                if whose != agent {
                    continue;
                }
                for a in bits(possible) {
                    if let Some(after) = self.batch.ways.known_after(x as u32, a) {
                        self.items[x].next.extend(self.batch.ways.after[after].iter().map(|&(o, next)| ((a, o), next)));
                    }
                }
                let belief = self.on_floor(agent, mind);
                self.points[agent].entry(belief).or_insert(x as u32);
                let told = self.items[x].done || possible != (1 << self.side[agent].n) - 1;
                self.items[x].kind = if told { self.point_of(agent, belief).1 } else { Kind::Met(Met::Belief(belief)) };
            }
            self.one[agent] = None;
        }
    }
}
