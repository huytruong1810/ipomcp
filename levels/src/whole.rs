//! Whole numbers: 512 bits with sign, for the exact decision of a tie, and remainders modulo 2^61 - 1, by which equal beliefs are recognized.

use std::cmp::Ordering;

/// A whole number of at most 512 bits, in two's complement, lowest word first. A result that does not fit stops the program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Int([u64; 8]);

impl Int {
    pub const ZERO: Int = Int([0; 8]);

    pub fn new(x: i128) -> Int {
        let mut words = [if x < 0 { u64::MAX } else { 0 }; 8];
        words[0] = x as u64;
        words[1] = (x >> 64) as u64;
        Int(words)
    }

    pub fn negative(self) -> bool {
        self.0[7] >> 63 == 1
    }

    fn turned(self) -> Int {
        let mut words = self.0.map(|x| !x);
        for w in words.iter_mut() {
            let (next, more) = w.overflowing_add(1);
            *w = next;
            if !more {
                break;
            }
        }
        Int(words)
    }

    pub fn plus(self, other: Int) -> Int {
        let (mut words, mut carry) = ([0; 8], 0u128);
        for (i, w) in words.iter_mut().enumerate() {
            let sum = self.0[i] as u128 + other.0[i] as u128 + carry;
            *w = sum as u64;
            carry = sum >> 64;
        }
        let sum = Int(words);
        assert!(self.negative() != other.negative() || sum.negative() == self.negative(), "a whole number of more than 512 bits");
        sum
    }

    pub fn minus(self, other: Int) -> Int {
        self.plus(other.turned())
    }

    pub fn times(self, k: i64) -> Int {
        let size = if self.negative() { self.turned() } else { self };
        let (mut words, mut carry) = ([0; 8], 0u128);
        for (i, w) in words.iter_mut().enumerate() {
            let product = size.0[i] as u128 * k.unsigned_abs() as u128 + carry;
            *w = product as u64;
            carry = product >> 64;
        }
        assert!(carry == 0 && words[7] >> 63 == 0, "a whole number of more than 512 bits");
        if self.negative() != (k < 0) { Int(words).turned() } else { Int(words) }
    }

    /// The nearest double, up to a few units of the last place.
    pub fn float(self) -> f64 {
        let size = if self.negative() { self.turned() } else { self };
        let value = size.0.iter().rev().fold(0.0, |sum, &w| sum * 2f64.powi(64) + w as f64);
        if self.negative() { -value } else { value }
    }
}

impl PartialOrd for Int {
    fn partial_cmp(&self, other: &Int) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Int {
    fn cmp(&self, other: &Int) -> Ordering {
        other.negative().cmp(&self.negative()).then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}

/// The prime 2^61 - 1.
pub const PRIME: u64 = (1 << 61) - 1;

pub fn add_mod(a: u64, b: u64) -> u64 {
    let sum = a + b;
    if sum >= PRIME { sum - PRIME } else { sum }
}

pub fn mul_mod(a: u64, b: u64) -> u64 {
    let product = a as u128 * b as u128;
    add_mod(product as u64 & PRIME, (product >> 61) as u64)
}

/// 1 / a modulo the prime.
pub fn inverse(a: u64) -> u64 {
    assert!(!a.is_multiple_of(PRIME), "no inverse of zero");
    let (mut out, mut square, mut power) = (1, a % PRIME, PRIME - 2);
    while power > 0 {
        if power & 1 == 1 {
            out = mul_mod(out, square);
        }
        square = mul_mod(square, square);
        power >>= 1;
    }
    out
}

pub fn lcm(a: u64, b: u64) -> u64 {
    a / gcd(a, b) * b
}

pub fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The sum of doubles that carries its correction along (Knuth's exact error of every addition, added up beside the sum).
#[derive(Clone, Copy, Default, Debug)]
pub struct Sum {
    main: f64,
    rest: f64,
}

impl Sum {
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        let sum = self.main + x;
        let part = sum - self.main;
        self.rest += (self.main - (sum - part)) + (x - part);
        self.main = sum;
    }

    #[inline(always)]
    pub fn get(self) -> f64 {
        self.main + self.rest
    }
}

pub fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut out = Sum::default();
    values.into_iter().for_each(|x| out.add(x));
    out.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_numbers() {
        let a = Int::new(-123456789012345678901234567890);
        assert_eq!(a.times(-7), Int::new(864197523086419752308641975230));
        assert_eq!(a.minus(a), Int::ZERO);
        assert_eq!(a.plus(Int::new(1)).minus(a), Int::new(1));
        assert!(a < Int::ZERO && Int::ZERO < Int::new(1) && a.times(2) < a && a.times(-1) > Int::new(5));
        let mut big = Int::new(3);
        for _ in 0..40 {
            big = big.times(1000);
        }
        assert!((big.float() / 3e120 - 1.0).abs() < 1e-14 && (big.times(-1).float() / 3e120 + 1.0).abs() < 1e-14);
        assert_eq!(big.times(-1).times(-1), big);
    }

    #[test]
    #[should_panic(expected = "more than 512 bits")]
    fn too_large() {
        let mut big = Int::new(1);
        for _ in 0..512 {
            big = big.times(2);
        }
    }

    #[test]
    fn remainders() {
        for a in [1, 2, 3, 19, 960000, PRIME - 1, 1 << 53] {
            assert_eq!(mul_mod(a, inverse(a)), 1);
        }
        assert_eq!(mul_mod(PRIME - 1, PRIME - 1), 1);
        assert_eq!(lcm(400, 6), 1200);
    }

    #[test]
    fn sums() {
        assert_eq!(sum([1.0, 1e-17, 1e-17, 1e-17, -1.0]), 3e-17);
        assert_eq!(sum((0..1000).map(|_| 0.1)), 100.0);
    }
}
