//! Sums without rounding.

/// A sum that numbers join and leave. It is kept as numbers that add up to it exactly, as in Python's `math.fsum`, so it depends on the numbers
/// that are in it and not on what came and went: one that stays the same need not be touched.
///
/// The list stays short, because each number in it is what rounding takes from the one before and so lies 53 binary places lower: two numbers for
/// parts whose sizes differ by less than a factor of 10^12, three up to 10^24. A change reads the whole list, and that is counted.
#[derive(Clone, Debug, Default)]
pub struct Sum {
    /// The largest first, up to the first 0.
    few: [f64; 4],
    /// All of them if there are more.
    many: Box<[f64]>,
}

/// The rounded sum of two numbers, and what rounding took from it.
fn both(x: f64, y: f64) -> (f64, f64) {
    let sum = x + y;
    let part = sum - x;
    (sum, (x - (sum - part)) + (y - part))
}

/// The list `old`, the largest number first, with `v` in the sum: its numbers go to `put`.
fn joined(old: &[f64], v: f64, rest: &mut [f64], mut put: impl FnMut(f64)) {
    // From the smallest up: what rounding takes stays behind. Then down again, until each number is what rounding takes from the one before.
    let mut x = v;
    old.iter().zip(rest.iter_mut()).rev().for_each(|(&y, rest)| (x, *rest) = both(x, y));
    for &y in rest.iter() {
        let (sum, low) = both(x, y);
        x = sum;
        if low != 0.0 {
            put(x);
            x = low;
        }
    }
    if x != 0.0 {
        put(x);
    }
}

impl Sum {
    /// How many numbers of the list were read.
    pub fn add(&mut self, v: f64) -> usize {
        let old = self.parts();
        let read = old.len();
        if old.len() < self.few.len() {
            let (mut few, mut kept) = ([0.0; 4], 0);
            joined(old, v, &mut [0.0; 4][..old.len()], |x| {
                few[kept] = x;
                kept += 1;
            });
            (self.few, self.many) = (few, Box::default());
        } else {
            let mut list = Vec::with_capacity(read + 1);
            joined(old, v, &mut vec![0.0; old.len()], |x| list.push(x));
            let few = list.len() <= self.few.len();
            self.few = std::array::from_fn(|k| if few { list.get(k).copied().unwrap_or(0.0) } else { 0.0 });
            self.many = if few { Box::default() } else { list.into() };
        }
        read
    }

    pub fn take(&mut self, v: f64) -> usize {
        self.add(-v)
    }

    /// The part `old` is `new` from now on: at one reading of the list.
    pub fn change(&mut self, old: f64, new: f64) -> usize {
        let (more, lost) = both(new, -old);
        let read = self.add(more);
        if lost != 0.0 {
            self.add(lost);
        }
        read
    }

    /// The numbers that are kept.
    pub fn parts(&self) -> &[f64] {
        let end = self.few.iter().position(|&x| x == 0.0).unwrap_or(self.few.len());
        if self.many.is_empty() { &self.few[..end] } else { &self.many }
    }

    /// The nearest floating-point number, what `fsum` gives for the numbers in the sum.
    pub fn value(&self) -> f64 {
        let Some((&largest, rest)) = self.parts().split_first() else { return 0.0 };
        let mut value = largest;
        for (k, &x) in rest.iter().enumerate() {
            let (sum, lost) = both(value, x);
            value = sum;
            if lost != 0.0 {
                // Two numbers can be equally near to what is added up so far. Then the next one in the list decides.
                if rest.get(k + 1).is_some_and(|&next| (next < 0.0) == (lost < 0.0)) && (value + 2.0 * lost) - value == 2.0 * lost {
                    value += 2.0 * lost;
                }
                break;
            }
        }
        value
    }

    /// Whether both are the same sum.
    #[cfg(test)]
    pub fn same(&self, other: &Sum) -> bool {
        let mut rest = self.clone();
        other.parts().iter().for_each(|&x| _ = rest.take(x));
        rest.parts().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::fsum;
    use crate::rng::PyRandom;

    #[test]
    fn a_sum_is_that_of_its_parts_whatever_came_and_went() {
        let mut rng = PyRandom::from_text("one-search/sum");
        let mut most = [0; 4];
        for round in 0..8000 {
            // Parts whose sizes differ by up to 2^40, 2^80, 2^120 and 2^800; every fourth with few digits, so that ties between two numbers come.
            let sizes = [40, 80, 120, 800][round % 4];
            let number = |rng: &mut PyRandom| {
                let (size, v) = (2f64.powi(rng.choice(sizes) as i32 - sizes as i32 / 2), 2.0 * rng.random() - 1.0);
                size * if rng.choice(4) == 0 { (v * 4.0).round() } else { v }
            };
            let (mut sum, mut parts) = (Sum::default(), Vec::new());
            assert_eq!(sum.value(), 0.0);
            for _ in 0..rng.choice(60) + 2 {
                let k = rng.choice(parts.len().max(1));
                match rng.choice(5) {
                    0 if !parts.is_empty() => _ = sum.take(parts.swap_remove(k)),
                    1 if !parts.is_empty() => {
                        let old = std::mem::replace(&mut parts[k], number(&mut rng));
                        sum.change(old, parts[k]);
                    }
                    _ => {
                        parts.push(number(&mut rng));
                        sum.add(parts[parts.len() - 1]);
                    }
                }
                assert_eq!(sum.value().to_bits(), fsum(parts.iter().copied()).to_bits());
                most[round % 4] = most[round % 4].max(sum.parts().len());
            }
            let mut again = Sum::default();
            parts.iter().rev().for_each(|&v| _ = again.add(v));
            assert!(sum.same(&again));
            again.add(f64::MIN_POSITIVE);
            assert!(!sum.same(&again));
            parts.iter().for_each(|&v| _ = sum.take(v));
            assert_eq!((sum.parts().len(), sum.value().to_bits()), (0, 0));
        }
        println!("numbers kept for parts of 40, 80, 120 and 800 binary sizes: at most {most:?}");
        assert!(most[0] <= 2 && most[1] <= 3 && most[2] <= 4 && most[3] > 4);
    }
}
