//! A list that only grows, of which copies share what they have in common.

use std::rc::Rc;

#[derive(Clone)]
pub struct Log<T> {
    /// All up to `start`.
    before: Option<Rc<Log<T>>>,
    start: usize,
    own: Vec<T>,
}

impl<T> Default for Log<T> {
    fn default() -> Log<T> {
        Log { before: None, start: 0, own: Vec::new() }
    }
}

impl<T: Copy> Log<T> {
    pub fn len(&self) -> usize {
        self.start + self.own.len()
    }

    pub fn push(&mut self, x: T) {
        self.own.push(x);
    }

    /// A copy that goes on alone.
    pub fn fork(&mut self) -> Log<T> {
        if !self.own.is_empty() {
            let start = self.len();
            self.own.shrink_to_fit();
            self.before = Some(Rc::new(std::mem::take(self)));
            self.start = start;
        }
        self.clone()
    }

    /// What has come to this list and to the other one since they were one; None if they never were.
    pub fn apart(&self, other: &Log<T>) -> Option<(Vec<T>, Vec<T>)> {
        let (mut mine, mut its, mut news) = (self, other, (Vec::new(), Vec::new()));
        while !std::ptr::eq(mine, its) {
            // The one that starts later is no part of the other.
            let (list, news) = if its.start > mine.start { (&mut its, &mut news.1) } else { (&mut mine, &mut news.0) };
            news.extend_from_slice(&list.own);
            *list = list.before.as_deref()?;
        }
        Some(news)
    }
}

impl Log<u32> {
    /// What came at place `from` or later, each once.
    pub fn since(&self, from: usize) -> Vec<u32> {
        let (mut log, mut news) = (self, Vec::new());
        loop {
            news.extend_from_slice(&log.own[from.saturating_sub(log.start).min(log.own.len())..]);
            match &log.before {
                Some(before) if log.start > from => log = before,
                _ => break,
            }
        }
        news.sort_unstable();
        news.dedup();
        news
    }
}

impl<T> Drop for Log<T> {
    /// One part after the other: a long list has many.
    fn drop(&mut self) {
        let mut before = self.before.take();
        while let Some(mut log) = before.and_then(|log| Rc::try_unwrap(log).ok()) {
            before = log.before.take();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::PyRandom;

    /// Copies that go their own ways, against plain lists.
    #[test]
    fn what_has_come_since_two_lists_were_one() {
        let mut rng = PyRandom::from_text("one-search/log");
        // With each list the plain one, and by list how long the two were when they were one.
        let mut all: Vec<(Log<u32>, Vec<u32>, usize)> = vec![Default::default(), (Log::default(), Vec::new(), 1)];
        let mut one: Vec<Vec<Option<usize>>> = vec![vec![None, None], vec![None, None]];
        let mut compared = 0;
        for x in 0..4000 {
            let which = rng.choice(all.len());
            if all.len() < 12 && rng.choice(20) == 0 {
                let copy = (all[which].0.fork(), all[which].1.clone(), all.len());
                let mut row = one[which].clone();
                row[which] = Some(copy.1.len());
                one.iter_mut().zip(&row).for_each(|(known, &x)| known.push(x));
                row.push(None);
                one.push(row);
                all.push(copy);
            }
            let which = rng.choice(all.len());
            all[which].0.push(x);
            all[which].1.push(x);
            let (a, b) = (rng.choice(all.len()), rng.choice(all.len()));
            if a != b {
                let sorted = |mut list: Vec<u32>| {
                    list.sort_unstable();
                    list
                };
                let found = all[a].0.apart(&all[b].0).map(|x| (sorted(x.0), sorted(x.1)));
                // Lists that were one before anything came to them are held to be two.
                let expected = one[a][b].filter(|&k| k > 0).map(|k| (all[a].1[k..].to_vec(), all[b].1[k..].to_vec()));
                assert_eq!(found, expected);
                compared += found.is_some() as u32;
            }
        }
        assert!(compared > 500);
    }
}
