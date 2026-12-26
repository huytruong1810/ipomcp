//! The values of this program against those of the paper's exact solver (`exact.rs` of commit 1c44295, unchanged), on made problems. Prints differences only, no value.
//! That solver stops where a model gets lost; such beliefs are counted and left out.

use std::rc::Rc;

use ipomcp::belief::{self, Belief, Model};
use ipomcp::exact::{Exact, REFERENCE_BRANCHES};
use ipomcp::physics::Physics;

use crate::block::{Problem, held_types};
use crate::play::Planner;
use crate::solve::Solver;

/// All values of the first decision of every planner and of j's models at the start: (largest difference, values compared, beliefs left out).
pub fn compare(problem: &Problem, horizon: usize) -> (f64, usize, usize) {
    let physics: &Rc<dyn Physics> = &problem.physics;
    let mut mine = Solver::new(problem.game.clone(), horizon);
    let models = mine.types(&problem.start, false);
    let mut old = Exact::new(physics.clone(), horizon, 0.95, REFERENCE_BRANCHES, 200_000);
    let states: Vec<(u32, u64)> = problem.start.states.iter().map(|&(s, w)| (problem.game.raw[s as usize], w)).collect();
    // the levels in that program are higher by one
    let model = |agent: usize, level: usize, rows: Vec<(u32, Rc<Model>, f64)>| -> Rc<Model> {
        let belief: Option<Rc<Belief>> = (level > 0).then(|| belief::from_rows(rows).unwrap());
        belief::model(&belief::frame(agent, level, physics), belief)
    };
    let noise = [model(0, 0, vec![]), model(1, 0, vec![])];
    let zero = model(0, 1, states.iter().map(|&(s, w)| (s, noise[1].clone(), w as f64)).collect());
    let theirs: Vec<[Rc<Model>; 3]> = problem.start.known.iter().map(|k| {
        let same = |m: &Rc<Model>| states.iter().zip(&problem.start.known).filter(|(_, l)| *l == k).map(|(&(s, w), _)| (s, m.clone(), w as f64)).collect();
        [noise[1].clone(), model(1, 1, same(&noise[0])), model(1, 2, same(&zero))]
    }).collect();
    let (mut worst, mut n, mut left) = (0f64, 0, 0);
    let mut hold = |old: &mut Exact, m: &Rc<Model>, q: &[f64]| match old.q_values(m, horizon) {
        Ok(right) => {
            right.iter().zip(q).for_each(|(a, b)| worst = worst.max((a - b).abs()));
            n += right.len();
        }
        Err(belief::Error::Unsupported(_)) => left += 1,
        Err(e) => panic!("{e}"),
    };
    for (own, other) in models.iter().zip(&theirs) {
        for k in 1..3 {
            let b = mine.belief(own[k]);
            let q = mine.plan(1, &b, horizon);
            hold(&mut old, &other[k], &q);
        }
    }
    for planner in ["full", "one", "one or noise", "zero", "noise"] {
        for w in 0..6 {
            let types = held_types(planner, w).unwrap();
            let b = Planner::new(&mut mine, &problem.start, &models, types).belief(&mut mine, &[]).unwrap();
            let q = mine.plan(0, &b, horizon);
            let rows = states.iter().zip(&theirs).flat_map(|(&(s, p), m)| (0..3).filter(|&k| types[k] > 0).map(move |k| (s, m[k].clone(), p as f64 * types[k] as f64))).collect();
            hold(&mut old, &model(0, 3, rows), &q);
        }
    }
    (worst, n, left)
}
