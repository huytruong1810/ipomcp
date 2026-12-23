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
    /// By model, action and law their stretch in `list`: (next model, probability).
    by_law: FxHashMap<(u32, u32, u32), (u32, u32)>,
    pub list: Vec<(u32, f64)>,
}

impl Ways {
    pub fn known(&self, model: u32, action: usize, law: u32) -> Option<Range<usize>> {
        self.by_law.get(&(model, action as u32, law)).map(|x| x.0 as usize..x.1 as usize)
    }

    /// `all`: the next model and the probability for each observation. How many probabilities were added up, those of a model that comes once not among
    /// them.
    pub fn keep(&mut self, model: u32, action: usize, law: u32, all: &[(u32, f64)]) -> (Range<usize>, usize) {
        let (from, mut added) = (self.list.len(), 0);
        for (k, x) in all.iter().enumerate().filter(|(k, x)| all[..*k].iter().all(|y| y.0 != x.0)) {
            let (many, p) = all[k..].iter().filter(|y| y.0 == x.0).fold((0, 0.0), |(many, sum), y| (many + 1, sum + y.1));
            self.list.push((x.0, p));
            added += if many > 1 { many } else { 0 };
        }
        let place = from..self.list.len();
        self.by_law.insert((model, action as u32, law), (place.start as u32, place.end as u32));
        (place, added)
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
    let mut ways = Ways::default();
    let (first, added) = ways.keep(7, 1, 0, &[(3, 0.25), (4, 0.5), (3, 0.125), (3, 0.125)]);
    assert_eq!((&ways.list[first.clone()], added), (&[(3, 0.5), (4, 0.5)][..], 3));
    assert_eq!(ways.keep(7, 1, 2, &[(4, 0.5), (3, 0.5)]).1, 0);
    assert_eq!(ways.known(7, 1, 0), Some(first));
    assert!(ways.known(7, 0, 0).is_none() && ways.known(7, 1, 1).is_none() && ways.known(6, 1, 0).is_none());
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
