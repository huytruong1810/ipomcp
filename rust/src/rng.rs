//! CPython's `random.Random`: the same seeding and the same draws (see port/spec/primitives.py).

use sha2::{Digest, Sha512};

const N: usize = 624;
const M: usize = 397;

#[derive(Clone)]
pub struct PyRandom {
    mt: [u32; N],
    index: usize,
    #[cfg(feature = "trace")]
    name: String,
}

impl PyRandom {
    /// `random.Random(s)` for a string: the integer of the bytes of s followed by SHA-512(s), big-endian.
    pub fn from_text(s: &str) -> Self {
        let mut bytes = s.as_bytes().to_vec();
        bytes.extend(Sha512::digest(s.as_bytes()));
        let key: Vec<u32> = bytes.rchunks(4).map(|word| word.iter().fold(0, |k, &b| k << 8 | u32::from(b))).collect();
        Self::from_key(key, s)
    }

    /// `random.Random(n)` for an integer: its absolute value in 32-bit words.
    pub fn from_int(n: i64) -> Self {
        let size = n.unsigned_abs();
        Self::from_key(vec![size as u32, (size >> 32) as u32], &n.to_string())
    }

    /// `init_by_array`; `key` holds the least significant word first.
    fn from_key(mut key: Vec<u32>, _seed: &str) -> Self {
        while key.len() > 1 && key.last() == Some(&0) {
            key.pop();
        }
        let mut mt = [0u32; N];
        mt[0] = 19650218;
        for i in 1..N {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ mt[i - 1] >> 30).wrapping_add(i as u32);
        }
        let (mut i, mut j) = (1, 0);
        for _ in 0..N.max(key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ mt[i - 1] >> 30).wrapping_mul(1664525)).wrapping_add(key[j]).wrapping_add(j as u32);
            (i, j) = (i + 1, (j + 1) % key.len());
            if i == N {
                (mt[0], i) = (mt[N - 1], 1);
            }
        }
        for _ in 0..N - 1 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ mt[i - 1] >> 30).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i == N {
                (mt[0], i) = (mt[N - 1], 1);
            }
        }
        mt[0] = 0x8000_0000;
        Self {
            mt,
            index: N,
            #[cfg(feature = "trace")]
            name: stream_name(_seed),
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index == N {
            for k in 0..N {
                let y = self.mt[k] & 0x8000_0000 | self.mt[(k + 1) % N] & 0x7fff_ffff;
                self.mt[k] = self.mt[(k + M) % N] ^ y >> 1 ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= y << 7 & 0x9d2c_5680;
        y ^= y << 15 & 0xefc6_0000;
        y ^ y >> 18
    }

    fn uniform(&mut self) -> f64 {
        let (a, b) = (self.next_u32() >> 5, self.next_u32() >> 6);
        (f64::from(a) * 67108864.0 + f64::from(b)) * (1.0 / 9007199254740992.0)
    }

    /// `random()`
    pub fn random(&mut self) -> f64 {
        let x = self.uniform();
        self.trace(|| format!("random {}", crate::num::float_hex(x)));
        #[cfg(test)]
        crate::tests::drawn("a number alone");
        x
    }

    /// `getrandbits(k)` for 1 <= k <= 32
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        self.next_u32() >> (32 - k)
    }

    /// The index that `choice` picks in a sequence of n > 0 elements.
    pub fn choice(&mut self, n: usize) -> usize {
        let bits = usize::BITS - n.leading_zeros();
        loop {
            let r = self.getrandbits(bits) as usize;
            if r < n {
                self.trace(|| format!("choice {n} {r}"));
                return r;
            }
        }
    }

    /// The k indices that `choices(population, weights=weights, k=k)` picks.
    pub fn choices(&mut self, weights: &[f64], k: usize) -> Vec<usize> {
        let mut total = 0.0;
        let cumulative: Vec<f64> = weights.iter().map(|w| { total += w; total }).collect();
        self.choices_cumulative(&cumulative, k)
    }

    /// The index that `choices(population, weights=weights, k=1)` picks, without a list: the running sum is formed twice, in the same order.
    pub fn choose(&mut self, weights: impl ExactSizeIterator<Item = f64> + Clone) -> usize {
        let last = weights.len() - 1;
        let total = weights.clone().fold(0.0, |sum, w| sum + w);
        let x = self.uniform() * total;
        let mut sum = 0.0;
        let picked = weights.take(last).take_while(|w| { sum += w; sum <= x }).count();
        self.trace(|| format!("choices {} {} {picked}", last + 1, crate::num::float_hex(total)));
        picked
    }

    /// The index that `choices(population, cum_weights=cumulative, k=1)` picks, without a list.
    pub fn choose_cumulative(&mut self, cumulative: &[f64]) -> usize {
        let last = cumulative.len() - 1;
        let total = cumulative[last] + 0.0;
        let x = self.uniform() * total;
        let picked = cumulative[..last].partition_point(|&c| c <= x);
        self.trace(|| format!("choices {} {} {picked}", last + 1, crate::num::float_hex(total)));
        picked
    }

    /// The k indices that `choices(population, cum_weights=cumulative, k=k)` picks; `cumulative` never decreases.
    pub fn choices_cumulative(&mut self, cumulative: &[f64], k: usize) -> Vec<usize> {
        let last = cumulative.len() - 1;
        let (inner, total) = (&cumulative[..last], cumulative[last] + 0.0);
        // bisect_right(cumulative, x, 0, n - 1)
        let picked: Vec<usize> = (0..k).map(|_| { let x = self.uniform() * total; inner.partition_point(|&c| c <= x) }).collect();
        self.trace(|| format!("choices {} {} {}", last + 1, crate::num::float_hex(total), join(&picked)));
        #[cfg(test)]
        crate::tests::drawn(if k == 1 { "a list for one draw" } else { "a list" });
        picked
    }

    /// The k indices that `choices(population, k=k)` picks without weights.
    pub fn choices_uniform(&mut self, n: usize, k: usize) -> Vec<usize> {
        let picked: Vec<usize> = (0..k).map(|_| (self.uniform() * n as f64).floor() as usize).collect();
        self.trace(|| format!("choices {n} - {}", join(&picked)));
        picked
    }

    #[inline(always)]
    fn trace(&self, _line: impl FnOnce() -> String) {
        #[cfg(feature = "trace")]
        crate::trace::event("draws", || format!("{} {}", self.name, _line()));
    }
}

fn join(picked: &[usize]) -> String {
    picked.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" ")
}

/// A stream's name in a trace: the first 12 characters of its seed, and a quote for each earlier stream with the same seed.
#[cfg(feature = "trace")]
fn stream_name(seed: &str) -> String {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local!(static SEEN: RefCell<HashMap<String, usize>> = RefCell::default());
    let earlier = SEEN.with_borrow_mut(|seen| {
        let count = seen.entry(seed.to_string()).or_insert(0);
        *count += 1;
        *count - 1
    });
    let short: String = seed.chars().take(12).map(|c| if c == ' ' { '_' } else { c }).collect();
    short + &"'".repeat(earlier)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A generator whose next two words are these: the tempering of `next_u32` undone.
    fn with_words(words: [u32; 2]) -> PyRandom {
        let mut rng = PyRandom::from_int(5);
        rng.uniform();
        for (k, y) in words.into_iter().enumerate() {
            let y = y ^ y >> 18;
            let y = y ^ y << 15 & 0xefc6_0000;
            let x = (0..4).fold(y, |x, _| y ^ x << 7 & 0x9d2c_5680);
            rng.mt[rng.index + k] = (0..2).fold(x, |w, _| x ^ w >> 11);
        }
        rng
    }

    #[test]
    fn one_draw_without_a_list_is_the_draw_of_choices() {
        let ends = [[0, 0], [0, 64], [32, 0], [u32::MAX, u32::MAX], [u32::MAX, u32::MAX - 64], [1 << 31, 0]];
        assert_eq!(ends.map(|w| with_words(w).uniform()), [0.0, f64::EPSILON / 2.0, f64::EPSILON * 33554432.0, 1.0 - f64::EPSILON / 2.0, 1.0 - f64::EPSILON, 0.5]);
        let mut made = PyRandom::from_int(11);
        let mut picked = [0; 3];
        for round in 0..30_000 {
            let n = 1 + made.choice(if round % 2 == 0 { 4 } else { 40 });
            let kind = made.choice(3);
            let mut weights: Vec<f64> = (0..n).map(|_| match kind { 0 => made.uniform(), 1 => 1.0 / n as f64, _ => made.uniform() * 1e-17f64.powi(made.choice(3) as i32) }).collect();
            for w in weights.iter_mut() {
                if made.choice(3) == 0 {
                    *w = 0.0;
                }
            }
            let cumulative: Vec<f64> = weights.iter().scan(0.0, |sum, w| { *sum += w; Some(*sum) }).collect();
            for mut one in [with_words(ends[round % ends.len()]), PyRandom::from_int(round as i64)] {
                let (mut list, mut sums) = (one.clone(), one.clone());
                let k = one.choose(weights.iter().copied());
                assert_eq!([k, k], [list.choices(&weights, 1)[0], sums.choose_cumulative(&cumulative)], "{weights:?}");
                assert!(one.mt == list.mt && one.index == list.index && one.mt == sums.mt && one.index == sums.index);
                picked[if n == 1 { 0 } else if k == n - 1 { 1 } else { 2 }] += 1;
            }
        }
        assert!(picked.iter().all(|&count| count > 1_000), "{picked:?}");
    }
}
