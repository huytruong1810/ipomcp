//! What the last state of a search proves by itself.
//!
//! A search keeps the largest margin of all its rounds, since a proof does not expire. A proof file (`proof.rs`) tells only the last state, and
//! the lower policy may have changed since a margin was largest. So before a file is written every search in it goes on until its last state
//! proves again, by itself, what is used of it.

use super::{differences, Tree, Work};
use super::super::{bits, undecided, Minds, Verdict};
use crate::belief::Error;

/// What is used of a search.
#[derive(Clone, Copy)]
pub enum Claim {
    /// No action outside `may` is best, and those in `sure` are.
    Set { may: u32, sure: u32 },
    /// This action is a best one.
    Action(usize),
}

impl Claim {
    /// `table`: by `[x * n + b]` a lower bound on value(x) - value(b) and how many thresholds it has passed, 1 if x is as good as b up to the
    /// tolerance for ties, 2 if it is better. Is the claim proven: the actions that may be best by it. Else the pairs that are not proven
    /// far enough, those to work on first at the front.
    fn proven(self, table: &[(f64, u32)], n: usize) -> Result<u32, Vec<(usize, usize)>> {
        let others = |a: usize| (0..n).filter(move |&b| b != a);
        let worse = |b: usize| others(b).any(|x| table[x * n + b].1 == 2);
        let not_as_good = |x: usize| {
            let mut pairs: Vec<(usize, usize)> = others(x).filter(|&b| table[x * n + b].1 == 0).map(|b| (x, b)).collect();
            pairs.sort_by(|p, q| table[p.0 * n + p.1].0.total_cmp(&table[q.0 * n + q.1].0));
            pairs
        };
        match self {
            Claim::Action(x) => {
                let missing = not_as_good(x);
                match missing.is_empty() {
                    true => Ok((1 << n) - 1),
                    false if others(x).all(worse) => Ok(1 << x),
                    false => Err(missing),
                }
            }
            Claim::Set { may, sure } => {
                let mut missing = Vec::new();
                for b in (0..n).filter(|&b| may >> b & 1 == 0 && !worse(b)) {
                    let mut pairs: Vec<(usize, usize)> = others(b).map(|x| (x, b)).collect();
                    pairs.sort_by(|p, q| table[q.0 * n + b].0.total_cmp(&table[p.0 * n + b].0));
                    missing.extend(pairs);
                }
                if may.count_ones() > 1 {
                    missing.extend(bits(sure).flat_map(not_as_good));
                }
                if missing.is_empty() { Ok(may) } else { Err(missing) }
            }
        }
    }
}

/// The histories that the plans of a search reach, the shallowest first. What an update of the belief has opened at the last step is no plan.
pub fn reached(t: &Tree) -> Vec<u32> {
    let (mut order, mut seen, mut k) = (vec![0u32], vec![false; t.nodes.len()], 0);
    while k < order.len() {
        let node = &t.nodes[order[k] as usize];
        for &(_, kid, _) in node.acts.iter().filter(|_| node.r > 1).flat_map(|act| act.kids.iter()) {
            if !std::mem::replace(&mut seen[kid as usize], true) {
                order.push(kid);
            }
        }
        k += 1;
    }
    order.sort_by_key(|&n| (std::cmp::Reverse(t.nodes[n as usize].r), n));
    order
}

impl Minds {
    /// Goes on with a search until its last state proves the claim, by margins that are worked out afresh. The actions that may be best by
    /// the claim. What the search had proven before stays with it.
    pub fn stand(&mut self, t: &mut Tree, claim: Claim) -> Result<u32, Error> {
        let n = self.side[t.agent].n;
        let all = (1 << n) - 1;
        // Meanwhile nothing counts as proven, so the parts in the differences of all pairs of actions are kept, and no margin is looked at.
        let verdict = std::mem::replace(&mut t.verdict, Verdict { possible: all, certain: 0 });
        let audited = std::mem::replace(&mut t.audited, vec![f64::INFINITY; n * n]);
        (t.again, t.news, t.plans) = Default::default();
        self.settle(t)?;
        for e in 0..t.nodes[0].entries.len() {
            self.refresh(t, 0, e, all, all, 0);
        }
        self.anew(t);
        let may = loop {
            self.join_waves(t)?;
            match claim.proven(&self.table(t), n) {
                Ok(may) => break may,
                Err(pairs) => self.toward(t, &pairs)?,
            }
        };
        (t.verdict, t.audited) = (verdict, audited);
        (t.again, t.news, t.plans) = Default::default();
        Ok(may)
    }

    /// `Claim::proven`'s table for the present state.
    fn table(&mut self, t: &mut Tree) -> Vec<(f64, u32)> {
        let n = self.side[t.agent].n;
        let mut table = vec![(f64::INFINITY, 2); n * n];
        // What waits in the past has to be weighed for one pair after the other.
        let groups: Vec<Vec<(usize, usize)>> = match Self::waits(t) {
            true => (0..n).flat_map(|b| (0..b).map(move |x| vec![(x, b), (b, x)])).collect(),
            false => vec![differences(u32::MAX, u32::MAX, (1 << n) - 1).collect()],
        };
        for pairs in groups {
            if Self::waits(t) {
                self.weigh(t, pairs[0].0, pairs[0].1);
            }
            let (margins, ends, reach) = self.afresh(t, &pairs);
            for (&(x, b), margin) in pairs.iter().zip(margins) {
                table[x * n + b] = (margin, self.passed(t, margin, ends, reach));
            }
        }
        table
    }

    /// One piece of work on the first of these pairs that has an open part.
    fn toward(&mut self, t: &mut Tree, pairs: &[(usize, usize)]) -> Result<(), Error> {
        for &(x, b) in pairs {
            if Self::waits(t) {
                self.compare(t, x, b);
            }
            for narrow in [self.narrow[t.agent] * self.reach(t).0, 0.0] {
                let work = self.choose(t, &[(x, Some(b))], narrow);
                if !work.is_empty() {
                    return self.work(t, work, &[(x, Some(b))], false).map(|_| ());
                }
            }
        }
        let first = t.past.first().map(|x| Work::Item(x, self.items[x as usize].possible.trailing_zeros() as usize));
        let work = first.or_else(|| pairs.iter().find_map(|&(x, b)| self.anything(t, &[x, b]))).ok_or_else(undecided)?;
        self.work(t, vec![work], &[], false).map(|_| ())
    }

    /// A file says of a model whether its mass waits at a history, all of it or none. Where some has gone on and some that came later waits,
    /// this goes on as well.
    fn join_waves(&mut self, t: &mut Tree) -> Result<(), Error> {
        let halved = |t: &Tree, n: u32| {
            let node = &t.nodes[n as usize];
            if node.r == 1 || node.at.len() == node.entries.len() {
                return None;
            }
            let part = |a: usize, item: u32, went: u32| node.entries.iter().any(|e| e.item == item && e.passed >> a & 1 == went);
            (0..node.acts.len()).find(|&a| node.acts[a].opened && node.entries.iter().any(|e| part(a, e.item, 0) && part(a, e.item, 1))).map(|a| (n, a))
        };
        while let Some((n, a)) = reached(t).into_iter().find_map(|n| halved(t, n)) {
            self.push(t, n, a)?;
            self.settle(t)?;
        }
        Ok(())
    }
}
