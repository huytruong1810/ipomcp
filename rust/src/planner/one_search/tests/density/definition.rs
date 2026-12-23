//! What a plan of agent i returns against the worst behavior of the other agent, once more from the events alone: beside `Joined::returned`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use super::{Joined, ME};
use crate::num::min;
use crate::planner::one_search::Minds;

/// Whether numbers are compared; how many were (every thread adds to it), and the observations met that no settled model can cause.
pub(in crate::planner::one_search) static COMPARE: AtomicBool = AtomicBool::new(false);
pub(in crate::planner::one_search) static COMPARED: AtomicU64 = AtomicU64::new(0);
pub(in crate::planner::one_search) static UNFORESEEN: AtomicU64 = AtomicU64::new(0);

/// Agent i repeats an action whatever it sees, and the other agent does the worst in every state.
fn repeated(minds: &mut Minds, r: usize, s: u32, a: usize, others: usize) -> f64 {
    if r == 0 {
        return 0.0;
    }
    (0..others).map(|b| repeated_after(minds, r, s, a, b, others)).fold(f64::INFINITY, min)
}

fn repeated_after(minds: &mut Minds, r: usize, s: u32, a: usize, b: usize, others: usize) -> f64 {
    let event = minds.side[ME].event(s, a, b);
    let (reward, next): (f64, Vec<(u32, f64)>) = (event.reward, event.next.iter().map(|x| (x.to, x.p * x.own.iter().map(|y| y.1).sum::<f64>())).collect());
    reward + minds.gamma * next.into_iter().map(|(to, p)| p * repeated(minds, r - 1, to, a, others)).sum::<f64>()
}

impl Joined {
    /// The action of the lower plan at a history that is laid out; elsewhere, and where an action was not opened, the present one repeated to the end.
    fn by_definition(&self, minds: &mut Minds, n: u32, a: usize, s: u32, b: usize, unforeseen: &mut u64) -> f64 {
        let (node, others) = (&self.nodes[n as usize], self.others);
        if !node.acts[a].opened {
            return repeated_after(minds, node.r, s, a, b, others);
        }
        let event = minds.side[ME].event(s, a, b);
        let reward = event.reward;
        let next: Vec<_> = event.next.iter().flat_map(|x| x.own.iter().map(move |y| (x.to, x.p * y.1, y.0))).collect();
        let mut value = 0.0;
        for (to, p, o) in next {
            value += p * match node.acts[a].kids.iter().find(|k| k.0 == o) {
                Some(&(_, kid, ..)) => (0..others).map(|c| self.by_definition(minds, kid, self.nodes[kid as usize].act_lo, to, c, unforeseen)).fold(f64::INFINITY, min),
                None => {
                    *unforeseen += 1;
                    repeated(minds, node.r - 1, to, a, others)
                }
            };
        }
        reward + minds.gamma * value
    }

    pub(super) fn compare_with_the_definition(&self, minds: &mut Minds, n: u32, a: usize, s: u32, b: usize, x: f64) {
        if !COMPARE.load(Relaxed) {
            return;
        }
        let mut unforeseen = 0;
        let right = self.by_definition(minds, n, a, s, b, &mut unforeseen);
        assert!((x - right).abs() <= 1e-9 * minds.largest[ME], "a plan returns {right} by the definition, not {x}");
        COMPARED.fetch_add(1, Relaxed);
        UNFORESEEN.fetch_add(unforeseen, Relaxed);
    }
}
