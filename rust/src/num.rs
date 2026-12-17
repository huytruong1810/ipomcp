//! Python's float arithmetic where Rust's differs from it, bit for bit. `a + b`, `a * b` and `sqrt` need nothing special.

use std::hint::black_box;

/// Built-in `sum` of a list of floats (Python 3.12): Neumaier's compensated sum. Python's `+=` in a loop is a plain addition.
pub fn py_sum(values: &[f64]) -> f64 {
    let Some((&first, rest)) = values.split_first() else { return 0.0 };
    // Python starts from the integer 0, and 0 + first is a plain addition (it turns -0.0 into 0.0).
    let (mut sum, mut c) = (0.0 + first, 0.0);
    for &x in rest {
        let t = sum + x;
        c += if sum.abs() >= x.abs() { (sum - t) + x } else { (x - t) + sum };
        sum = t;
    }
    if c != 0.0 && c.is_finite() { sum + c } else { sum }
}

/// `math.fsum`: the exact sum, rounded once (half to even), so the order of the values does not matter.
pub fn fsum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::with_capacity(8);
    for mut x in values {
        debug_assert!(x.is_finite());
        let mut kept = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        if x != 0.0 {
            partials.push(x);
        }
    }
    let Some(mut hi) = partials.pop() else { return 0.0 };
    let mut lo = 0.0;
    while let Some(y) = partials.pop() {
        let x = hi;
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0.0 {
            break;
        }
    }
    // The discarded tail can decide a tie between two floats.
    if let Some(&next) = partials.last()
        && ((lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0))
    {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    hi
}

/// Python's `x ** y`: the C library's `pow`. The compiler would turn a constant exponent such as 0.5 or 2.0 into another operation,
/// whose last bit can differ, so the exponent is hidden from it.
pub fn pow(x: f64, y: f64) -> f64 {
    x.powf(black_box(y))
}

/// The index that Python's `max` picks: the first of equal values. (`Iterator::max_by` returns the last, and `f64::max` may return
/// either of 0.0 and -0.0.)
pub fn argmax(values: impl IntoIterator<Item = f64>) -> Option<usize> {
    first_best(values, |x, best| x > best)
}

/// The index that Python's `min` picks: the first of equal values.
pub fn argmin(values: impl IntoIterator<Item = f64>) -> Option<usize> {
    first_best(values, |x, best| x < best)
}

fn first_best(values: impl IntoIterator<Item = f64>, better: impl Fn(f64, f64) -> bool) -> Option<usize> {
    let mut best = None;
    for (k, x) in values.into_iter().enumerate() {
        match best {
            Some((_, b)) if !better(x, b) => {}
            _ => best = Some((k, x)),
        }
    }
    best.map(|(k, _)| k)
}

/// Python's `max(a, b)`: a unless b is larger.
pub fn max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's `min(a, b)`: a unless b is smaller.
pub fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `float.hex()` of a finite float.
pub fn float_hex(x: f64) -> String {
    let bits = x.to_bits();
    let sign = if bits >> 63 == 1 { "-" } else { "" };
    let (exponent, fraction) = ((bits >> 52 & 0x7ff) as i64, bits & ((1 << 52) - 1));
    match (exponent, fraction) {
        (0, 0) => format!("{sign}0x0.0p+0"),
        (0, _) => format!("{sign}0x0.{fraction:013x}p-1022"),
        _ => format!("{sign}0x1.{fraction:013x}p{:+}", exponent - 1023),
    }
}
