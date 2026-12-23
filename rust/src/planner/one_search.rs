//! `decide --planner one-search`: one search through both minds. It proves the best action of agent i and works only on those models of the
//! other agent, and those parts of them, that can still change the decision.
//!
//! A model of the other agent is an open item: until its set of best actions is known, it is held to the actions that may still be best for
//! it. The search of a model is the same procedure one level down, and it is shared by all histories at which the model occurs.
//! Work is counted in products (state, other agent's action, next state, observations); no clock is read unless `--clock` is given.

use std::hash::{Hash, Hasher};
use std::rc::Rc;

use rustc_hash::{FxHashMap, FxHasher};

use super::rounding_allowance;
use super::state_tables::Side;
use crate::belief::{Error, Model};
use crate::exact::TIE_TOLERANCE;
use crate::num::{max, min};
use crate::physics::Physics;

mod batch;
mod command;
mod floor;
mod look_up;
mod proof;
mod replay;
mod sum;
#[cfg(test)]
mod tests;
mod tree;

pub use command::{decide, main};
pub use replay::replayed;
use floor::Floor;
use look_up::One;
use tree::{Tree, NOW};

/// Levels 0 to 4.
pub const LEVELS: usize = 5;

/// The actions in a set.
pub fn bits(mut set: u32) -> impl Iterator<Item = usize> + Clone {
    std::iter::from_fn(move || {
        if set == 0 {
            return None;
        }
        let k = set.trailing_zeros() as usize;
        set &= set - 1;
        Some(k)
    })
}

/// What is known about the best actions: those that may be best, and those that are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    pub possible: u32,
    pub certain: u32,
}

/// The verdict of proven lower bounds `margin(x, b)` on value(x) - value(b), with the tolerance of the exact solver's policy: an action is
/// best if its value is at least `best - TIE_TOLERANCE * max(1, |best|)`. The best value lies in [lo, up]; `rounding` is what rounding can
/// explain in a margin.
pub fn verdict(n: usize, margin: impl Fn(usize, usize) -> f64, lo: f64, up: f64, rounding: f64) -> Verdict {
    let wide = TIE_TOLERANCE * max(max(1.0, lo.abs()), up.abs());
    let tight = if lo <= 0.0 && 0.0 <= up { TIE_TOLERANCE } else { TIE_TOLERANCE * max(1.0, min(lo.abs(), up.abs())) };
    let possible = (0..n).filter(|&a| (0..n).all(|b| b == a || margin(b, a) <= wide + rounding)).fold(0, |m, a| m | 1 << a);
    let mut certain = bits(possible).filter(|&a| (0..n).all(|b| b == a || margin(a, b) >= rounding - tight)).fold(0, |m, a| m | 1 << a);
    if possible.count_ones() == 1 {
        certain = possible;
    }
    Verdict { possible, certain }
}

/// Nothing is open any more and an action is neither proven best nor proven worse. A search never calls that a proof.
fn undecided() -> Error {
    Error::Unsupported("The values of two actions differ by the tolerance for ties itself, up to rounding".into())
}

/// Which own actions a search works on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// The leader (its smallest margin is the largest) against its strongest rival: the widest open part of the two plans.
    Pair,
    /// The action with the largest upper value among those that are not closed.
    Upper,
    /// One step on the leader and one on its strongest rival.
    Both,
    /// Inside a model: its leader against the action that would hurt the plan above most, the wider of the two.
    Threat,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// At the decision's own root, where one proven action is enough.
    pub top: Order,
    /// Inside models, by their level.
    pub inside: [Order; LEVELS],
    /// The whole set of best actions at the decision's own root as well.
    pub set: bool,
    /// A round works on every model with at least half of the largest width, not on one.
    pub half: bool,
    /// Settled mass goes on before any model is worked on.
    pub own_first: bool,
    /// A step goes to the widest history below, and there on, instead of to the widest single open part of the plan.
    pub branch: bool,
    /// The widest open part at one place, not the sum over all places of a model in the plans.
    pub single: bool,
    /// The control: every model of the other agent, at every level, is worked on until its set is known as soon as the search meets it.
    pub settle_first: bool,
    /// A model is looked at as soon as it is met. Else every action is possible for it until the first step of work on it, and none of its tables
    /// is read before.
    pub eager: bool,
    /// The decision is made by whole models, in rounds: `batch.rs`.
    pub batch: bool,
    /// With `batch`: a model of level 2 or above is solved in the same way, else every model inside it is solved as soon as its mass has to go on.
    pub every_level: bool,
    /// With `batch`, the control in a second form: agent i's own search as well solves a model as soon as its mass has to go on. With `settle_first`
    /// it solves every model that it meets.
    pub settle_late: bool,
    /// With `settle_late` or `likeliest`: before models are solved at the histories of the two plans where they wait, what has been learnt about them since is
    /// read there. A model solved for one history can close another.
    pub look_again: bool,
    /// With `look_again`: the mass goes on at one of these histories and not at all of them, before the plans are looked at again: at the one with the most
    /// width for each model that has to be solved there, one added to their number.
    pub one_by_one: bool,
    /// With `batch`: models of level 1 are looked up and solved by `LevelOne`, which works out so many of their last steps once for all of them. Else each has
    /// a search in the graph of `floor.rs`.
    pub last: Option<usize>,
    /// With `batch`: the part of all open widths that sets the least width in a batch (`batch::batch_of`).
    pub part: f64,
    /// With `batch`: a batch goes on, the widest model first, until it has cost as much as the pass that chose it.
    pub paid: bool,
    /// With `batch`: a pass solves a model at once where it meets it as wide as a batch would have solved it so far.
    pub on_the_way: bool,
    /// With `batch`, the simplest rule in place of the batches: of the models of the belief at the decision the most likely ones are solved, 1, 2, 4, ... of
    /// them from round to round. The others are not looked at; their mass stays at the root, where it is bounded state by state with every action possible.
    /// What is met behind the root is solved as soon as its mass has to go on.
    pub likeliest: bool,
    /// With `batch`, one rule for every depth in place of the batches: a round solves the models that stand at a history of its two plans with at least a
    /// probability p, discounted as the values there are. The others are not looked at; their mass stays where it is and is bounded state by state with
    /// every action possible. At first p is 1. From round to round it is divided by this number, and before that lowered to the largest such probability
    /// of a model that is still open.
    pub threshold: Option<u32>,
    /// With `batch`: so many pairs of a state and a model may stand at histories where models of level 2 and above have one step to go, before these
    /// histories are let go (`batch::Graph::let_go`).
    pub hold: usize,
    /// With `batch`: what every round found and chose is noted.
    pub record: bool,
    /// For the checks, with `batch`: a pass goes on until nothing is left to go on, however little agent i's own part is. So open mass stands deeper.
    #[cfg(test)]
    pub deep: bool,
    /// Models of level 1 share one graph of beliefs.
    pub share: bool,
    /// Histories of one search with the same steps to go and the same mass up to a factor, waiting mass included, are one history.
    pub merge: bool,
    /// Models of level 1 that a search of their own has settled tell the others of the same agent what they know (`floor/shared.rs`).
    pub shared: bool,
    /// In that graph an update that is known is applied at every point of its belief, whether a search goes there or not.
    pub reuse: bool,
    /// An open item is charged with the actions already proven best among those that it plays.
    pub proven: bool,
    /// The agent's next action is one for all mass at a history: before a model is worked on, its mass is carried one step on under each of
    /// its possible actions, and its upper values are taken together with those of the mass that went on.
    pub joint: bool,
    /// A step that is over may keep items that are not settled, for agent i from the start of the game and for models of level 2 and above
    /// from the prior; else everything met there is settled first.
    pub open_past: bool,
}

impl Default for Config {
    fn default() -> Self {
        let mut inside = [Order::Pair; LEVELS];
        inside[1] = Order::Upper;
        Config {
            top: Order::Pair,
            inside,
            set: false,
            half: false,
            own_first: false,
            branch: false,
            single: false,
            settle_first: false,
            eager: false,
            batch: false,
            every_level: false,
            settle_late: false,
            look_again: false,
            one_by_one: false,
            last: None,
            part: 0.5,
            paid: false,
            on_the_way: false,
            likeliest: false,
            threshold: None,
            hold: 1 << 24,
            record: false,
            #[cfg(test)]
            deep: false,
            share: true,
            shared: false,
            merge: true,
            reuse: false,
            proven: false,
            joint: false,
            open_past: false,
        }
    }
}

impl Config {
    pub fn order(&self, level: usize, top: bool) -> Order {
        if top { self.top } else { self.inside[level] }
    }
}

/// The work done so far, by the level of the agent whose search did it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    /// Products (state, other action, next state, observations) behind openings.
    pub rows: [u64; LEVELS],
    /// The same behind updates of a model's belief that no opening had made.
    pub updates: [u64; LEVELS],
    /// The same behind the vectors of the lower policy.
    pub vectors: [u64; LEVELS],
    /// Products of a mass at one physical state with an entry of a table or of a policy vector.
    pub lookups: [u64; LEVELS],
    /// With `Config::shared`: the products behind the returns of the plans that solved models keep, and the products and ratios by which
    /// other models ask them.
    pub plans: [u64; LEVELS],
    pub asked: [u64; LEVELS],
    /// The bookkeeping, no work: numbers read from what a search keeps (masses, bounds, sums, lists, plans) to choose, to add up, to compare and to
    /// bring its plans up to date, as far as they are no part of a product.
    pub reads: [u64; LEVELS],
    /// With `Config::batch`, for every mass of a belief that has been put together: two for the whole that it is added to and divided by; and one for being
    /// compared with an equal belief or copied, as every state of a list that is looked for.
    pub scaled: [u64; LEVELS],
    pub equal: [u64; LEVELS],
    /// Actions opened at a history, histories with mass, rounds.
    pub opened: [u64; LEVELS],
    pub nodes: [u64; LEVELS],
    pub rounds: [u64; LEVELS],
    /// Models met; looked at, that is their tables read or their own search set up; settled by that alone; worked on; settled after that, and of
    /// these the ones settled by the searches of others.
    pub met: [u64; LEVELS],
    pub looked: [u64; LEVELS],
    pub by_tables: [u64; LEVELS],
    pub worked: [u64; LEVELS],
    pub settled: [u64; LEVELS],
    pub by_others: [u64; LEVELS],
}

impl Counts {
    /// Openings, updates and policy vectors.
    pub fn products(&self) -> u64 {
        self.rows.iter().chain(&self.updates).chain(&self.vectors).chain(&self.plans).sum()
    }

    /// The products and the look-ups: the measure of the work, which `--budget` limits.
    pub fn work(&self) -> u64 {
        self.products() + self.lookups.iter().chain(&self.asked).sum::<u64>()
    }

    /// What a round and a batch cost, where the one is measured by the other (`Config::paid`): the work, and what beliefs have cost that were added to a
    /// whole and divided by it. What is read to choose or to compare is not in it.
    pub fn cost(&self) -> u64 {
        self.work() + self.scaled.iter().sum::<u64>()
    }

    /// Models of a level that are solved, by their tables or by a search.
    pub fn known(&self, level: usize) -> u64 {
        self.by_tables[level] + self.settled[level]
    }

    /// The work and the bookkeeping.
    pub fn all(&self) -> u64 {
        self.work() + self.reads.iter().chain(&self.scaled).chain(&self.equal).sum::<u64>()
    }

    /// What has been counted since `before`.
    pub fn since(&self, before: &Counts) -> Counts {
        let less = |now: &[u64; LEVELS], then: &[u64; LEVELS]| std::array::from_fn(|k| now[k] - then[k]);
        Counts {
            rows: less(&self.rows, &before.rows),
            updates: less(&self.updates, &before.updates),
            vectors: less(&self.vectors, &before.vectors),
            lookups: less(&self.lookups, &before.lookups),
            plans: less(&self.plans, &before.plans),
            asked: less(&self.asked, &before.asked),
            reads: less(&self.reads, &before.reads),
            scaled: less(&self.scaled, &before.scaled),
            equal: less(&self.equal, &before.equal),
            opened: less(&self.opened, &before.opened),
            nodes: less(&self.nodes, &before.nodes),
            rounds: less(&self.rounds, &before.rounds),
            met: less(&self.met, &before.met),
            looked: less(&self.looked, &before.looked),
            by_tables: less(&self.by_tables, &before.by_tables),
            worked: less(&self.worked, &before.worked),
            settled: less(&self.settled, &before.settled),
            by_others: less(&self.by_others, &before.by_others),
        }
    }
}

/// Where a decision is given up, anywhere inside a search: the work and the making of the tables together, and the memory of the process.
#[derive(Clone, Copy, Debug)]
pub struct Cap {
    pub products: u64,
    pub memory_kib: u64,
}

impl Cap {
    pub const NONE: Cap = Cap { products: u64::MAX, memory_kib: u64::MAX };
}

/// The memory that the process holds now.
fn resident_kib() -> u64 {
    let pages = std::fs::read_to_string("/proc/self/statm").ok().and_then(|text| text.split_whitespace().nth(1)?.parse::<u64>().ok());
    4 * pages.expect("the size of the process in pages of 4 KiB")
}

/// An open item: a part of the other agent's possible minds that is carried as one. A search over histories knows of it only the actions
/// that may still be best for it, whether that set is final, and two ways to work on it: `narrow` (one step) and `close` (until final).
/// Today every item is one model.
pub struct Item {
    pub agent: usize,
    pub level: usize,
    /// The actions that may still be best; once `done`, the item draws uniformly from them.
    pub possible: u32,
    /// Those among them that are proven best, with `Config::proven`; else none.
    pub certain: u32,
    pub done: bool,
    /// Counts the changes of the three fields above.
    pub version: u32,
    worked: bool,
    /// The model before the last step and that step, for a model whose search has a past.
    pub after: Option<(u32, usize, u32)>,
    kind: Kind,
    /// After (own action, observation).
    next: FxHashMap<(usize, u32), u32>,
}

enum Kind {
    /// A level-0 model: every action with the same probability, always.
    Random,
    /// A level-1 model: a point of the shared graph.
    Point { belief: u32, point: u32 },
    /// A level-1 model with `Config::last`: its number in `LevelOne`, and whether it was looked at.
    Mind { mind: u32, seen: bool },
    /// A model of level 2 and above: a search of its own over its histories. None while that search runs.
    Tree(Option<Box<Tree>>),
    /// A model that nobody has looked at.
    Met(Met),
}

/// What tells a model from others before it is looked at.
enum Met {
    /// Of level 1: its belief in the shared graph.
    Belief(u32),
    /// Above: the mass of the items in its belief, and its own steps since the first of them.
    Mass { steps: Vec<(usize, u32)>, mass: Vec<Waiting> },
    /// Above, with `Config::batch`: its belief.
    Atoms(Rc<[Atom]>),
}

/// (own steps since, item, mass over states).
type Waiting = (usize, u32, Vec<(u32, f64)>);

/// (state, item, weight).
type Atom = (u32, u32, f64);

/// Everything that one decision knows: the items, the tables and the work done.
pub struct Minds {
    pub config: Config,
    pub horizon: usize,
    pub gamma: f64,
    pub items: Vec<Item>,
    /// Items by content: level 1 by belief of the graph or number in `LevelOne`, above by agent, level and `mark_of` their atoms.
    points: [FxHashMap<u32, u32>; 2],
    trees: FxHashMap<(usize, usize, u64), Vec<(u32, Rc<[Atom]>)>>,
    random: [u32; 2],
    /// The item of every nested belief that was read, by the content id of its model. The ids hold until `belief::reset`, which comes only
    /// between two decisions.
    read: FxHashMap<u32, u32>,
    side: [Side; 2],
    /// The laws of own observations, for the form by batches.
    told: [batch::Told; 2],
    floor: [Floor; 2],
    /// With `Config::last`.
    one: [Option<Box<One>>; 2],
    pub counts: Counts,
    pub cap: Cap,
    /// Steps since the start, for the looks at the memory and at the tables, which cost something themselves.
    steps: u64,
    /// What only `Config::batch` needs.
    batch: batch::State,
    /// The items in the order in which they changed, once for each change.
    changes: Vec<u32>,
    /// For the checks: by how much every sum that is kept is made wrong whenever a part of it changes, in parts of the largest return. Lower
    /// ends are moved up and upper ends down. After as many changes as there are parts the sums are right again.
    #[cfg(test)]
    pub skew: f64,
    /// For the checks: how many atoms of nested beliefs were read.
    #[cfg(test)]
    pub atoms_read: usize,
    /// By agent: what rounding can explain in a margin, and the width up to which a part is left alone while there is a wider one.
    rounding: [f64; 2],
    narrow: [f64; 2],
    /// By agent: values this close together are equal wherever the form by batches chooses, so that no choice hangs on rounding.
    even: [f64; 2],
    /// By agent: the largest absolute return, at least 1.
    largest: [f64; 2],
}

/// Beliefs are one if the sum of their absolute differences is at most this; they are looked up by probabilities equal to 11 digits.
const SAME: f64 = 1e-13;

fn quantized(p: f64) -> u64 {
    (p * 1e11).round() as u64
}

fn mark_of(atoms: &[Atom]) -> u64 {
    let mut mark = FxHasher::default();
    atoms.iter().for_each(|&(s, m, w)| (s, m, quantized(w)).hash(&mut mark));
    mark.finish()
}

impl Minds {
    pub fn new(physics: &Rc<dyn Physics>, horizon: usize, gamma: f64, config: Config) -> Minds {
        let bounds = [physics.reward_bounds(0), physics.reward_bounds(1)];
        let largest = bounds.map(|b| (0..horizon).fold(0.0, |x, _| 1.0 + gamma * x) * max(b.0.abs(), b.1.abs()));
        // Rounding, and the return that a belief can lose by being merged with its equal, at every step.
        let rounding = [0, 1].map(|k| rounding_allowance(bounds[k], gamma, horizon) + horizon as f64 * SAME * largest[k]);
        let mut minds = Minds {
            horizon,
            gamma,
            items: Vec::new(),
            points: Default::default(),
            trees: FxHashMap::default(),
            random: [0; 2],
            read: FxHashMap::default(),
            side: [Side::new(physics, 0, gamma, horizon), Side::new(physics, 1, gamma, horizon)],
            told: Default::default(),
            floor: [Floor::new(&config), Floor::new(&config)],
            one: [0, 1].map(|agent| config.last.map(|last| Box::new(One::new(physics, agent, gamma, horizon, last)))),
            config,
            counts: Counts::default(),
            cap: Cap::NONE,
            steps: 0,
            batch: batch::State::default(),
            changes: Vec::new(),
            #[cfg(test)]
            skew: 0.0,
            #[cfg(test)]
            atoms_read: 0,
            rounding,
            narrow: rounding.map(|x| max(TIE_TOLERANCE * 1e-3, x)),
            even: largest.map(|x| SAME / 4.0 * max(1.0, x)),
            largest: largest.map(|x| max(1.0, x)),
        };
        for agent in 0..2 {
            let all = (1 << minds.side[agent].n) - 1;
            minds.random[agent] = minds.add(agent, 0, Verdict { possible: all, certain: all }, Kind::Random);
        }
        minds
    }

    /// What a later decision begins with: the physics and what was made from it alone. Everything else is forgotten.
    pub fn later(self, physics: &Rc<dyn Physics>) -> Minds {
        let mut one = self.one;
        one.iter_mut().flatten().for_each(|one| one.table.forget());
        let mut later = Minds { side: self.side, told: self.told, one, cap: self.cap, ..Minds::new(physics, self.horizon, self.gamma, self.config) };
        later.batch.lists = self.batch.lists;
        later
    }

    /// By agent: the products behind the tables over physical states that have been made.
    pub fn table_products(&self) -> [u64; 2] {
        [0, 1].map(|k| self.side[k].table_products())
    }

    /// Before every step of any search: is the cap reached? All that is proven so far stays proven.
    fn allowed(&mut self) -> Result<(), Error> {
        self.steps += 1;
        self.notice()?;
        let look = self.steps % 256 == 1;
        if self.cap.products < u64::MAX && self.counts.work() + if look { self.made() } else { 0 } >= self.cap.products {
            return Err(Error::Budget(format!("products, {}", self.cap.products)));
        }
        if look && self.cap.memory_kib < u64::MAX && resident_kib() >= self.cap.memory_kib {
            return Err(Error::Budget(format!("memory, {} KiB", self.cap.memory_kib)));
        }
        Ok(())
    }

    fn add(&mut self, agent: usize, level: usize, v: Verdict, kind: Kind) -> u32 {
        let done = v.possible == v.certain;
        self.counts.met[level] += 1;
        self.counts.looked[level] += !matches!(kind, Kind::Met(_) | Kind::Mind { .. }) as u64;
        self.counts.by_tables[level] += done as u64;
        let certain = if self.config.proven { v.certain } else { 0 };
        self.items.push(Item { agent, level, possible: v.possible, certain, done, version: 0, worked: false, after: None, kind, next: FxHashMap::default() });
        self.items.len() as u32 - 1
    }

    /// The item of a nested belief as the exact filter gives it. Each is read once, however many atoms of the beliefs above hold it: at the
    /// start all of them hold the same one, and reading it for each would take the product of the sizes of all levels.
    pub fn item_of(&mut self, model: &Model) -> Result<u32, Error> {
        if let Some(&item) = self.read.get(&model.cid) {
            return Ok(item);
        }
        let (agent, level) = (model.frame.agent, model.frame.level);
        let item = match level {
            0 => self.random[agent],
            1 => {
                let mut support: Vec<(u32, f64)> = model.belief.as_ref().unwrap().mass.iter().map(|(s, _, w)| (*s, *w)).collect();
                #[cfg(test)]
                (self.atoms_read += support.len());
                support.sort_unstable_by_key(|x| x.0);
                self.point_item(agent, support)
            }
            _ => {
                let atoms = self.atoms_of(model)?;
                self.tree_item(agent, level, atoms)?
            }
        };
        self.read.insert(model.cid, item);
        Ok(item)
    }

    fn atoms_of(&mut self, model: &Model) -> Result<Vec<Atom>, Error> {
        let belief = model.belief.clone().unwrap();
        #[cfg(test)]
        (self.atoms_read += belief.mass.len());
        belief.mass.iter().map(|(s, m, w)| Ok((*s, self.item_of(m)?, *w))).collect()
    }

    /// The search of agent i's own decision from its nested belief.
    pub fn root_of(&mut self, model: &Model) -> Result<Tree, Error> {
        let atoms = self.atoms_of(model)?;
        self.plant(model.frame.agent, model.frame.level, by_item(atoms).1)
    }

    /// The same from the belief before `history`, (own action, own observation) for each step so far. Without `Config::open_past` the
    /// models met at those steps are settled first, the earliest ones first.
    pub fn root_since(&mut self, model: &Model, history: &[(usize, u32)]) -> Result<Tree, Error> {
        let atoms = self.atoms_of(model)?;
        let mass = by_item(atoms).1.into_iter().map(|(item, mass)| (history.len(), item, mass)).collect();
        let mut t = self.plant_later(model.frame.agent, model.frame.level, history.to_vec(), mass)?;
        while !self.config.open_past
            && let Some(first) = t.past.first()
        {
            self.close(first)?;
            self.settle(&mut t)?;
        }
        Ok(t)
    }

    /// The level-1 model with this belief (sorted by state, of total 1).
    fn point_item(&mut self, agent: usize, support: Vec<(u32, f64)>) -> u32 {
        if self.one[agent].is_some() {
            return self.mind_item(agent, &support);
        }
        let belief = self.floor[agent].model(support, self.side[agent].n);
        self.point_item_at(agent, belief)
    }

    fn point_item_at(&mut self, agent: usize, belief: u32) -> u32 {
        if let Some(&item) = self.points[agent].get(&belief) {
            return item;
        }
        let item = if self.puts_off(agent) {
            self.only_met(agent, 1, Met::Belief(belief))
        } else {
            let (v, kind) = self.point_of(agent, belief);
            self.add(agent, 1, v, kind)
        };
        self.points[agent].insert(belief, item);
        self.ask(item);
        item
    }

    /// What the tables say about the level-1 model with this belief, and its point in the graph.
    fn point_of(&mut self, agent: usize, belief: u32) -> (Verdict, Kind) {
        let point = self.floor[agent].point(&mut self.side[agent], &mut self.counts, belief, self.horizon);
        (self.floor[agent].verdict(self.gamma, &mut self.counts, point, self.rounding[agent]), Kind::Point { belief, point })
    }

    /// Whether the models of an agent are looked at only when there is work to do on them. One with a single action is settled when it is met.
    fn puts_off(&self, agent: usize) -> bool {
        !self.config.eager && self.side[agent].n > 1
    }

    /// A model that is met and not looked at: every action is possible for it.
    fn only_met(&mut self, agent: usize, level: usize, met: Met) -> u32 {
        self.add(agent, level, Verdict { possible: (1 << self.side[agent].n) - 1, certain: 0 }, Kind::Met(met))
    }

    /// The first step of work on a model that nobody has looked at: what the tables say about it. False if it was looked at before.
    fn see(&mut self, x: u32) -> Result<bool, Error> {
        let (agent, level) = (self.items[x as usize].agent, self.items[x as usize].level);
        let (v, kind) = match &self.items[x as usize].kind {
            &Kind::Met(Met::Belief(belief)) => self.point_of(agent, belief),
            Kind::Met(Met::Mass { steps, mass }) => {
                // If the cap ends this, the model is as it was.
                let (steps, mass) = (steps.clone(), mass.clone());
                let tree = self.plant_at(agent, level, steps, mass)?;
                (tree.verdict, Kind::Tree(Some(Box::new(tree))))
            }
            _ => return Ok(false),
        };
        self.items[x as usize].kind = kind;
        self.counts.looked[level] += 1;
        self.hold(x, v);
        self.counts.by_tables[level] += self.items[x as usize].done as u64;
        self.ask(x);
        Ok(true)
    }

    fn plant_at(&mut self, agent: usize, level: usize, steps: Vec<(usize, u32)>, mass: Vec<Waiting>) -> Result<Tree, Error> {
        if steps.is_empty() { self.plant(agent, level, mass.into_iter().map(|(_, item, mass)| (item, mass)).collect()) } else { self.plant_later(agent, level, steps, mass) }
    }

    /// With `shared`: what the solved models that this one has not asked yet say about it. True if its set of possible actions has changed.
    fn ask(&mut self, x: u32) -> bool {
        let item = &self.items[x as usize];
        let (agent, version) = (item.agent, item.version);
        let Kind::Point { point, .. } = item.kind else { return false };
        if !self.config.shared || item.done {
            return false;
        }
        if let Some(v) = self.floor[agent].ask(&mut self.side[agent], &mut self.counts, point, self.rounding[agent]) {
            self.learn(x, v);
        }
        self.items[x as usize].version != version
    }

    /// The model of level 2 or above with these atoms, in any order and scale.
    fn tree_item(&mut self, agent: usize, level: usize, atoms: Vec<Atom>) -> Result<u32, Error> {
        let atoms = if self.config.batch { self.scaled((agent, level), atoms).0 } else { by_item(atoms).0.into() };
        self.counts.equal[level] += if self.config.batch { atoms.len() as u64 } else { 0 };
        self.item_holding(agent, level, atoms)
    }

    /// The same for atoms that are joined and of total 1.
    fn item_holding(&mut self, agent: usize, level: usize, atoms: Rc<[Atom]>) -> Result<u32, Error> {
        let place = (agent, level, mark_of(&atoms));
        if let Some(found) = self.trees.get(&place).and_then(|found| found.iter().find(|x| distance(&x.1, &atoms, (1.0, 1.0)) <= SAME)) {
            return Ok(found.0);
        }
        let item = if self.config.batch {
            self.only_met(agent, level, Met::Atoms(atoms.clone()))
        } else {
            self.new_tree_item(agent, level, Vec::new(), masses(&atoms).into_iter().map(|(item, mass)| (NOW, item, mass)).collect())?
        };
        self.trees.entry(place).or_default().push((item, atoms));
        Ok(item)
    }

    fn new_tree_item(&mut self, agent: usize, level: usize, steps: Vec<(usize, u32)>, mass: Vec<Waiting>) -> Result<u32, Error> {
        if self.puts_off(agent) {
            return Ok(self.only_met(agent, level, Met::Mass { steps, mass }));
        }
        let tree = self.plant_at(agent, level, steps, mass)?;
        Ok(self.add(agent, level, tree.verdict, Kind::Tree(Some(Box::new(tree)))))
    }

    /// The model after the last of `steps`, (its action, its observation), of model `x`, whose search still has a past.
    fn later_item(&mut self, x: u32, steps: Vec<(usize, u32)>, mass: Vec<Waiting>) -> Result<u32, Error> {
        let Item { agent, level, .. } = self.items[x as usize];
        let last = *steps.last().expect("a step");
        let item = self.new_tree_item(agent, level, steps, mass)?;
        self.items[item as usize].after = Some((x, last.0, last.1));
        Ok(item)
    }

    /// One step inside an item. Its set of possible actions can only shrink. `threat`: the action that would hurt the plan above most.
    pub fn narrow(&mut self, x: u32, threat: Option<usize>) -> Result<(), Error> {
        self.allowed()?;
        if self.see(x)? || self.look(x) || self.ask(x) {
            return Ok(());
        }
        let item = &mut self.items[x as usize];
        assert!(!item.done, "A settled item needs no work");
        let (agent, level, possible) = (item.agent, item.level, item.possible);
        let rounds = self.counts.rounds[level];
        let v = match &mut item.kind {
            Kind::Random => unreachable!("a level-0 model is settled"),
            Kind::Met(_) => unreachable!("this model was looked at a moment ago"),
            Kind::Mind { .. } => unreachable!("a model that is solved at once"),
            Kind::Point { point, .. } => {
                let point = *point;
                let (side, counts) = (&mut self.side[agent], &mut self.counts);
                let (v, opened) = self.floor[agent].round(side, counts, &self.config, self.narrow[agent], self.rounding[agent], point, possible, threat)?;
                self.counts.rounds[1] += (opened > 0) as u64;
                v
            }
            Kind::Tree(tree) => {
                let mut tree = tree.take().expect("a model does not occur inside itself");
                let result = self.step(&mut tree, false, false, threat);
                let v = tree.verdict;
                self.items[x as usize].kind = Kind::Tree(Some(tree));
                result?;
                v
            }
        };
        if self.counts.rounds[level] > rounds && !std::mem::replace(&mut self.items[x as usize].worked, true) {
            self.counts.worked[level] += 1;
        }
        self.learn(x, v);
        if self.config.shared
            && let Item { done: true, kind: Kind::Point { point, .. }, .. } = self.items[x as usize]
        {
            self.floor[agent].keep(&mut self.side[agent], &mut self.counts, self.narrow[agent], point);
        }
        Ok(())
    }

    /// What was opened for other models since this one was looked at last says something about it as well. True if its set of possible actions
    /// has changed. Models are looked at when they are met and before any work is done inside them.
    fn look(&mut self, x: u32) -> bool {
        let item = &self.items[x as usize];
        let (agent, version) = (item.agent, item.version);
        let Kind::Point { point, .. } = item.kind else { return false };
        if item.done || !self.floor[agent].refresh(self.gamma, &mut self.counts, point) {
            return false;
        }
        let v = self.floor[agent].judge(point, self.rounding[agent]);
        self.learn(x, v);
        self.items[x as usize].version != version
    }

    fn learn(&mut self, x: u32, v: Verdict) {
        self.hold(x, v);
        let Item { done, level, worked, .. } = self.items[x as usize];
        if done {
            self.counts.settled[level] += 1;
            self.counts.by_others[level] += !worked as u64;
        }
    }

    /// The verdict on an item that is not settled, for every search in which it waits.
    fn hold(&mut self, x: u32, v: Verdict) {
        let item = &mut self.items[x as usize];
        let done = v.possible == v.certain;
        let certain = if self.config.proven { v.certain } else { 0 };
        if v.possible != item.possible || certain != item.certain || done {
            (item.possible, item.certain, item.done) = (v.possible, certain, done);
            item.version += 1;
            self.changes.push(x);
        }
    }

    /// Work on an item until its set is final.
    pub fn close(&mut self, x: u32) -> Result<(), Error> {
        while !self.items[x as usize].done {
            self.narrow(x, None)?;
        }
        Ok(())
    }

    /// The mass of an item comes to a history.
    fn meet(&mut self, x: u32) -> Result<(), Error> {
        if self.config.settle_first { self.close(x) } else { Ok(()) }
    }

    /// The item after its own action and private observation.
    pub fn advance(&mut self, x: u32, action: usize, observation: u32) -> Result<u32, Error> {
        if let Some(&next) = self.items[x as usize].next.get(&(action, observation)) {
            self.look(next);
            return Ok(next);
        }
        let (agent, level) = (self.items[x as usize].agent, self.items[x as usize].level);
        let after: Vec<(u32, u32)> = match &self.items[x as usize].kind {
            Kind::Random => return Ok(x),
            &Kind::Point { belief, .. } => {
                let after = self.floor[agent].after(&mut self.side[agent], &mut self.counts, self.config.share, belief, action, observation);
                after.into_iter().map(|(o, belief)| (o, self.point_item_at(agent, belief))).collect()
            }
            &Kind::Mind { mind, .. } => self.minds_after(agent, mind, action)?,
            Kind::Tree(_) => self.kids_of(x, action)?,
            Kind::Met(_) => unreachable!("a model that acts is settled"),
        };
        for (o, next) in after {
            self.items[x as usize].next.insert((action, o), next);
        }
        self.items[x as usize].next.get(&(action, observation)).copied().ok_or_else(|| impossible(level, action))
    }
}

fn impossible(level: usize, action: usize) -> Error {
    Error::Unsupported(format!("A model of level {level} meets an observation that it holds impossible after action {action}"))
}

/// The sum of the absolute differences between two lists of merged atoms after these divisions; infinite if they do not name the same ones.
fn distance(x: &[Atom], y: &[Atom], by: (f64, f64)) -> f64 {
    if x.len() != y.len() || x.iter().zip(y).any(|(x, y)| (x.0, x.1) != (y.0, y.1)) {
        return f64::INFINITY;
    }
    x.iter().zip(y).map(|(x, y)| (x.2 / by.0 - y.2 / by.1).abs()).sum()
}

/// Atoms sorted by (item, state), those of the same model and state added up.
fn joined(mut atoms: Vec<Atom>) -> Vec<Atom> {
    atoms.sort_by_key(|x| (x.1 as u64) << 32 | x.0 as u64);
    atoms.dedup_by(|x, first| {
        let same = (x.0, x.1) == (first.0, first.1);
        if same {
            first.2 += x.2;
        }
        same
    });
    atoms
}

/// The mass over states of an item.
type Mass = (u32, Vec<(u32, f64)>);

/// Joined atoms, those of one item after the other.
fn by_model(flat: &[Atom]) -> impl Iterator<Item = &[Atom]> {
    flat.chunk_by(|x, y| x.1 == y.1)
}

/// The same as one mass over states for each item.
fn masses(flat: &[Atom]) -> Vec<Mass> {
    by_model(flat).map(|group| (group[0].1, group.iter().map(|x| (x.0, x.2)).collect())).collect()
}

/// Atoms joined and scaled to total 1, in both forms.
fn by_item(atoms: Vec<Atom>) -> (Vec<Atom>, Vec<Mass>) {
    let mut flat = joined(atoms);
    let total: f64 = flat.iter().map(|x| x.2).sum();
    flat.iter_mut().for_each(|x| x.2 /= total);
    let mass = masses(&flat);
    (flat, mass)
}

impl Minds {
    /// Work until agent i's decision is proven or `budget` products are spent. `look` sees the state before the first round and after
    /// every round. An error leaves the search as it was before the step that failed.
    pub fn run(&mut self, t: &mut Tree, budget: u64, look: impl FnMut(&mut Minds, &Tree)) -> Result<bool, Error> {
        let result = self.rounds(t, budget, look);
        if result.is_err() {
            self.catch_up(t);
        }
        result
    }

    fn rounds(&mut self, t: &mut Tree, budget: u64, mut look: impl FnMut(&mut Minds, &Tree)) -> Result<bool, Error> {
        let one = !self.config.set;
        self.settle(t)?;
        self.freshen(t, one);
        let mut finished = Self::finished(t, one);
        look(self, t);
        while !finished && self.counts.work() < budget {
            finished = self.step(t, one, true, None)?;
            look(self, t);
        }
        Ok(finished)
    }
}
