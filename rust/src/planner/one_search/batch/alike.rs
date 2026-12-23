//! Observations that make no difference.
//!
//! - Own ones that tell the same: their probabilities are in one proportion under every law of own observations that can come. All of them lead to the
//!   same history, so its mass is formed for the first of them alone. Which laws can come is found once for each list of possible states and actions
//!   (`lists.rs`). What a set of laws tells depends on the domain alone and is found out once for all beliefs.
//! - Those of a model that lead it to the same next model: their probabilities are added up once for the model, its action and the law of its
//!   observations (`Ways`).
//!
//! Equal laws are one. That belongs to the physics, like the laws themselves, and is not counted.

use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use crate::physics::Law;

/// What the own observations tell if these laws can come and no others.
#[derive(Default)]
pub struct Alike {
    /// By law, the first observations of their kind with their probabilities.
    firsts: FxHashMap<u32, Vec<(u32, f64)>>,
    /// Every other observation, the first of its kind, and its probability over that one's.
    pub others: Vec<(u32, u32, f64)>,
}

/// Where models go after their own action when their observations follow a law.
#[derive(Default)]
pub struct Ways {
    /// By model the number of its last line in `lines`, counted from 1, or 0.
    last: Vec<u32>,
    lines: Vec<Way>,
    /// (next model, probability)
    pub list: Vec<(u32, f64)>,
    /// For models of level 1, whatever law their observations follow: (observation, next model).
    pub after: Vec<(u32, u32)>,
    /// Used again and again.
    pub space: Vec<(u32, f64)>,
}

/// A stretch of `Ways::list` for an action of a model and a law, given by its number and by its place in memory. A law that stands at two places has two.
/// With the number `ANY` and no place it is a stretch of `Ways::after`.
#[derive(Clone, Copy)]
struct Way {
    action: u32,
    law: u32,
    place: *const (u32, f64),
    from: u32,
    to: u32,
    /// The line of the same model before it, counted from 1, or 0.
    before: u32,
}

const ANY: u32 = u32::MAX;

impl Way {
    fn stretch(&self) -> Range<usize> {
        self.from as usize..self.to as usize
    }
}

impl Ways {
    fn find(&self, model: u32, asked: impl Fn(&Way) -> bool) -> Option<&Way> {
        let mut line = *self.last.get(model as usize)?;
        while line > 0 {
            let way = &self.lines[line as usize - 1];
            if asked(way) {
                return Some(way);
            }
            line = way.before;
        }
        None
    }

    fn enter(&mut self, model: u32, way: Way) -> Range<usize> {
        if self.last.len() <= model as usize {
            self.last.resize(model as usize + 1, 0);
        }
        self.lines.push(Way { before: self.last[model as usize], ..way });
        self.last[model as usize] = self.lines.len() as u32;
        way.stretch()
    }

    /// If the law has come from this place in memory before.
    pub fn seen(&self, model: u32, action: usize, law: &Law) -> Option<Range<usize>> {
        self.find(model, |x| (x.place, x.action) == (law.as_ptr(), action as u32)).map(Way::stretch)
    }

    /// If it has come from anywhere.
    pub fn known(&mut self, model: u32, action: usize, law: &Law, number: u32) -> Option<Range<usize>> {
        let way = Way { place: law.as_ptr(), ..*self.find(model, |x| (x.law, x.action) == (number, action as u32))? };
        Some(self.enter(model, way))
    }

    /// `all`: the next model and the probability for each observation. How many probabilities were added up, those of a model that comes once not among
    /// them.
    pub fn keep(&mut self, model: u32, action: usize, law: &Law, number: u32, all: &[(u32, f64)]) -> (Range<usize>, usize) {
        let (from, mut added) = (self.list.len(), 0);
        for (k, x) in all.iter().enumerate().filter(|(k, x)| all[..*k].iter().all(|y| y.0 != x.0)) {
            let (many, p) = all[k..].iter().filter(|y| y.0 == x.0).fold((0, 0.0), |(many, sum), y| (many + 1, sum + y.1));
            self.list.push((x.0, p));
            added += if many > 1 { many } else { 0 };
        }
        let way = Way { action: action as u32, law: number, place: law.as_ptr(), from: from as u32, to: self.list.len() as u32, before: 0 };
        (self.enter(model, way), added)
    }

    /// What follows each observation after an action, if it was asked for before.
    pub fn known_after(&self, model: u32, action: usize) -> Option<Range<usize>> {
        self.find(model, |x| (x.law, x.action) == (ANY, action as u32)).map(Way::stretch)
    }

    pub fn keep_after(&mut self, model: u32, action: usize, after: Vec<(u32, u32)>) -> Range<usize> {
        let from = self.after.len() as u32;
        self.after.extend(after);
        self.enter(model, Way { action: action as u32, law: ANY, place: std::ptr::null(), from, to: self.after.len() as u32, before: 0 })
    }
}

/// The laws of an agent's observations.
#[derive(Default)]
pub struct Told {
    laws: Vec<Law>,
    /// The number of a law by its place in memory, where the physics keeps it, and by content.
    by_place: FxHashMap<*const (u32, f64), u32>,
    by_content: FxHashMap<Box<[(u32, u64)]>, u32>,
    alike: FxHashMap<Vec<u32>, Rc<Alike>>,
    /// Probabilities read and compared to find own observations that tell the same.
    pub made: u64,
}

impl Told {
    pub fn number(&mut self, law: &Law) -> u32 {
        if let Some(&number) = self.by_place.get(&law.as_ptr()) {
            return number;
        }
        let (key, next) = (law.iter().map(|x| (x.0, x.1.to_bits())).collect(), self.laws.len() as u32);
        let number = *self.by_content.entry(key).or_insert(next);
        // Every law is held here, so that its place in memory is not given to another one. One of the same content is held by the physics.
        if number == next {
            self.laws.push(law.clone());
        }
        self.by_place.insert(law.as_ptr(), number);
        number
    }

    /// `laws`: numbers in any order.
    pub fn alike(&mut self, mut laws: Vec<u32>) -> Rc<Alike> {
        laws.sort_unstable();
        laws.dedup();
        if let Some(found) = self.alike.get(&laws) {
            return found.clone();
        }
        let mut told: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
        for &law in &laws {
            self.laws[law as usize].iter().for_each(|&(o, p)| told.entry(o).or_default().push((law, p)));
            self.made += self.laws[law as usize].len() as u64;
        }
        let mut found = Alike { firsts: laws.iter().map(|&law| (law, Vec::new())).collect(), others: Vec::new() };
        let mut kinds: Vec<(u32, &[(u32, f64)])> = Vec::new();
        for (&o, seen) in &told {
            if let Some((first, its)) = kinds.iter().find(|kind| in_proportion(seen, kind.1, &mut self.made)) {
                found.others.push((o, *first, seen[0].1 / its[0].1));
                self.made += 1;
                continue;
            }
            kinds.push((o, seen));
            seen.iter().for_each(|(law, p)| found.firsts.get_mut(law).expect("one of the laws").push((o, *p)));
        }
        let found = Rc::new(found);
        self.alike.insert(laws, found.clone());
        found
    }
}

#[test]
fn observations_that_lead_to_the_same_model() {
    let (mut ways, law): (Ways, [Law; 3]) = (Ways::default(), [0, 0, 2].map(|o| Rc::from([(o, 1.0)])));
    let (first, added) = ways.keep(7, 1, &law[0], 0, &[(3, 0.25), (4, 0.5), (3, 0.125), (3, 0.125)]);
    assert_eq!((&ways.list[first.clone()], added), (&[(3, 0.5), (4, 0.5)][..], 3));
    assert_eq!(ways.keep(7, 1, &law[2], 2, &[(4, 0.5), (3, 0.5)]).1, 0);
    assert_eq!(ways.seen(7, 1, &law[0]), Some(first.clone()));
    assert!(ways.seen(7, 0, &law[0]).is_none() && ways.seen(6, 1, &law[0]).is_none() && ways.seen(8, 1, &law[0]).is_none());
    // The same law at another place is known by its number, and from then on by this place too.
    assert!(ways.seen(7, 1, &law[1]).is_none() && ways.known(7, 0, &law[1], 0).is_none() && ways.known(7, 1, &law[1], 1).is_none());
    assert_eq!((ways.known(7, 1, &law[1], 0), ways.seen(7, 1, &law[1])), (Some(first.clone()), Some(first)));
}

fn in_proportion(x: &[(u32, f64)], y: &[(u32, f64)], compared: &mut u64) -> bool {
    let near = |p: f64, q: f64| (p - q).abs() <= 8.0 * f64::EPSILON * p;
    *compared += 1;
    x.len() == y.len()
        && x.iter().zip(y).all(|(p, q)| {
            *compared += 1;
            p.0 == q.0 && near(p.1 * y[0].1, q.1 * x[0].1)
        })
}

impl Alike {
    pub fn firsts(&self, law: u32) -> &[(u32, f64)] {
        &self.firsts[&law]
    }
}

#[test]
fn observations_that_tell_the_same() {
    let mut told = Told::default();
    let laws: Vec<Law> = [&[(0, 0.4), (1, 0.4), (2, 0.1), (3, 0.1)][..], &[(0, 0.1), (1, 0.1), (2, 0.2), (3, 0.6)], &[(4, 0.5), (5, 0.5)], &[(0, 0.4), (1, 0.4), (2, 0.1), (3, 0.1)]]
        .into_iter()
        .map(Rc::from)
        .collect();
    let numbers: Vec<u32> = laws.iter().map(|law| told.number(law)).collect();
    assert_eq!(numbers, [0, 1, 2, 0]);
    let others = |told: &mut Told, laws: &[u32]| told.alike(laws.to_vec()).others.iter().map(|x| (x.0, x.1, (x.2 * 1e9).round() / 1e9)).collect::<Vec<_>>();
    assert_eq!(others(&mut told, &[0]), [(1, 0, 1.0), (2, 0, 0.25), (3, 0, 0.25)]);
    assert_eq!(others(&mut told, &[1, 0, 1]), [(1, 0, 1.0)]);
    assert_eq!(others(&mut told, &[2, 1]), [(1, 0, 1.0), (2, 0, 2.0), (3, 0, 6.0), (5, 4, 1.0)]);
    assert_eq!(told.alike(vec![2, 1]).firsts(1), [(0, 0.1)]);
    let made = told.made;
    told.alike(vec![1, 2]);
    assert_eq!(told.made, made, "the same laws were compared twice");
}
