//! `cells/exact.rs` by itself: whole numbers, numbers that are no input, and questions whose answers are known.

use super::super::super::aims;
use super::super::super::cells::exact::{Exact, NoAnswer, Whole};
use super::cases::game;
use super::*;
use crate::pyval::V;

/// Sums, differences, products and shifts against those of 128 bits, and against the laws of numbers where 128 bits are not enough.
#[test]
fn whole_numbers() {
    let mut seed = 1u64;
    let mut random = |bits: u32| {
        // xorshift; the sign is one of its bits.
        (seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17);
        let size = (seed as u128 * 0x9e37_79b9_7f4a_7c15 % (1 << bits)) as i128;
        if seed >> 40 & 1 == 0 { size } else { -size }
    };
    for _ in 0..20_000 {
        let (x, y, z) = (random(60), random(60), random(50));
        let (a, b, c) = (Whole::of(x), Whole::of(y), Whole::of(z));
        assert_eq!(a.plus(b), Whole::of(x + y));
        assert_eq!(a.minus(b), Whole::of(x - y));
        assert_eq!(a.times(b).unwrap(), Whole::of(x * y));
        assert_eq!((a.less(b), a.float()), (x < y, x as f64));
        // Three hundred bits: (x y + z) x y z is x y x y z + z x y z, and what is doubled is multiplied.
        let (p, q) = (a.times(b).unwrap(), a.times(b).unwrap().times(c).unwrap());
        assert_eq!(p.plus(c).times(q).unwrap(), p.times(q).unwrap().plus(c.times(q).unwrap()));
        assert_eq!(q.doubled(97).unwrap(), q.times(Whole::of(1 << 97)).unwrap());
        assert!((p.times(q).unwrap().float() / ((x * y) as f64 * (x * y) as f64 * z as f64) - 1.0).abs() < 1e-14 || p == Whole::ZERO || q == Whole::ZERO);
    }
    // A product that could need more than there is room for is no answer.
    let long = Whole::of(1).doubled(300).unwrap();
    assert_eq!(long.times(long), Err(NoAnswer("a number with too many bits")));
    assert_eq!(long.doubled(201), Err(NoAnswer("a number with too many bits")));
}

/// What the first actions of the other agent return with two steps to go, for its aims g and h: it sees where it is. A leads to a place where it may have g or
/// h. B leads to one where it gets both. C to one where it gets g, D to one where it gets nothing. So with the weights x and y, but for the discount: max(x,
/// y), x + y, x, 0. `both`: otherwise B is as bad as D.
fn known(g: f64, half: f64, both: bool) -> Rc<dyn Physics> {
    let least = -4.0;
    let moves = move |s: usize, joint: Joint| match (s, joint[1]) {
        (0, 0) => vec![(1, 1.0)],
        (0, 1) if both => vec![(2, 0.5), (3, half)],
        (0, 2) => vec![(4, 1.0)],
        (0, _) => vec![(5, 1.0)],
        _ => vec![(s as u8, 1.0)],
    };
    let rewards = move |s: usize, joint: Joint| {
        let own = match (s, joint[1]) {
            (1, 0) | (4, _) => g,
            (1, 1) => -1.0,
            (2, _) => 2.0,
            (3, _) => -2.0,
            (0, _) => 0.0,
            _ => least,
        };
        [0.0, own]
    };
    let physics = game(6, [1, 4], 6, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], moves, |s, _, _| (0..6).map(|o| (o == s) as u8 as f64).collect(), rewards);
    // What the domain pays above 0, and what it takes, but for the least.
    aims::over(physics, "tiger+gain+cost-1").unwrap()
}

const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 4;
const D: u32 = 8;

fn asked(physics: &Rc<dyn Physics>) -> (Exact, u32) {
    let mut exact = Exact::new(physics, 1, 0.95, 2, 4.0);
    let belief = exact.first(&[(physics.initial()[0].0, 1.0)]).unwrap();
    (exact, belief)
}

/// A wrong tie, one of whose actions is best at the corners and nowhere else; an action that is best everywhere without a plan that is; and actions that are
/// out.
#[test]
fn a_tie_needs_one_plan_for_each_action() {
    let (mut exact, belief) = asked(&known(1.0, 0.5, true));
    let corners: [&[f64]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];
    let mut settled = |corners: &[&[f64]], set: u32| exact.settled(belief, corners, set, 1e-3).unwrap();
    // A and B are level at both corners. Between them B is ahead.
    assert_eq!((settled(&corners, A | B), settled(&corners, A), settled(&corners, B)), (None, None, Some(0.0)));
    // At one corner A, B and C are one tie. On the way to the other one they are not.
    let side: [&[f64]; 2] = [&[1.0, 0.0], &[1.0 - 1e-6, 1e-6]];
    assert_eq!((settled(&side, A | B | C), settled(&side, A | C), settled(&side, B)), (None, None, Some(0.0)));
    let mut nowhere = |corners: &[&[f64]], set: u32| [true, false].map(|doubles| exact.nowhere(belief, corners, set, 1e-3, doubles).unwrap());
    for set in [A, C, D, A | C | D] {
        assert!(nowhere(&corners, set).iter().all(|lost| lost.is_some_and(|lost| lost < 1e-9)), "{set}");
    }
    assert_eq!((nowhere(&corners, B), nowhere(&corners, B | D)), ([None; 2], [None; 2]));
    // The doubles do not say what they cannot tell, and whole numbers do.
    let thin: [&[f64]; 2] = [&[1.0, 0.0], &[1.0 - 1.0 / (1u64 << 45) as f64, 1.0 / (1u64 << 45) as f64]];
    assert_eq!(nowhere(&thin, C), [None, Some(0.0)]);
}

/// If B is not there, A is a best action everywhere, but none of its plans is: that is not certified. On one side of the middle A and C are level, on the other
/// one A is alone. check 085.
#[test]
fn one_action_with_two_plans() {
    let (mut exact, belief) = asked(&known(1.0, 0.5, false));
    let (first, last, middle): (&[f64], &[f64], &[f64]) = (&[1.0, 0.0], &[0.0, 1.0], &[0.5, 0.5]);
    let mut settled = |corners: [&[f64]; 2], set: u32| exact.settled(belief, &corners, set, 1e-3).unwrap();
    assert_eq!((settled([first, last], A), settled([first, last], A | C)), (None, None));
    assert_eq!((settled([first, middle], A), settled([first, middle], A | C)), (None, Some(0.0)));
    assert_eq!((settled([middle, last], A), settled([middle, last], A | C)), (Some(0.0), None));
    // What A leaves behind everywhere is out although no plan of A is best everywhere, but for a thin part. C is not out.
    let mut nowhere = |corners: [&[f64]; 2], set: u32| [true, false].map(|doubles| exact.nowhere(belief, &corners, set, 1e-3, doubles).unwrap().is_some_and(|lost| lost < 1e-9));
    assert_eq!((nowhere([first, last], B | D), nowhere([first, last], C)), ([true; 2], [false; 2]));
    assert_eq!((nowhere([first, middle], C), nowhere([middle, last], C)), ([false; 2], [true; 2]));
}

/// What a certificate leaves out is no less than the part in which it is wrong, and no more than there is room for. A returns the larger one of x and y, C
/// returns x.
#[test]
fn what_is_left_out_is_told() {
    let (mut exact, belief) = asked(&known(1.0, 0.5, false));
    for e in [2f64.powi(-30), 2f64.powi(-20), 2f64.powi(-12)] {
        // From one corner to a place a little beyond the middle: C is as good as A but for the last bit, which is the part e / (1/2 + e) of all.
        let (left, wrong) = ([&[1.0, 0.0][..], &[0.5 - e, 0.5 + e]], e / (0.5 + e));
        // The corners are drawn in four times as far from one attempt to the next.
        let lost = exact.settled(belief, &left, A | C, 0.1).unwrap().unwrap();
        assert!(wrong <= lost && lost <= 8.1 * wrong, "{e:e}: {lost:e}, {wrong:e}");
        assert_eq!((exact.settled(belief, &left, A | C, wrong), exact.settled(belief, &left, A | B | C, 0.1)), (Ok(None), Ok(None)));
        // From a place a little before the middle to the other corner: C is behind but for the first bit.
        let right = [&[0.5 + e, 0.5 - e][..], &[0.0, 1.0]];
        for doubles in [true, false] {
            let lost = exact.nowhere(belief, &right, C, 0.1, doubles).unwrap().unwrap();
            assert!(wrong <= lost && lost <= 40.0 * wrong, "{e:e}: {lost:e}, {wrong:e}");
            assert_eq!(exact.nowhere(belief, &right, C, wrong / 2.0, doubles), Ok(None));
        }
    }
    // Where C is as good as A in a large part there is no answer, however the simplex is cut.
    for doubles in [true, false] {
        assert_eq!(exact.nowhere(belief, &[&[0.6, 0.4], &[0.0, 1.0]], C, 1e-3, doubles), Ok(None));
    }
}

/// A single model takes actions for equally good up to 1e-9: C returns 0.95 x, B 0.95 (x + y).
#[test]
fn single_models_have_their_own_tolerance() {
    let (mut exact, belief) = asked(&known(1.0, 0.5, true));
    assert_eq!(exact.of_one(belief, &[1.0, 0.0]).unwrap(), A | B | C);
    assert_eq!(exact.of_one(belief, &[1.0 - 1.05e-9, 1.05e-9]).unwrap(), A | B | C);
    assert_eq!(exact.of_one(belief, &[1.0 - 1.06e-9, 1.06e-9]).unwrap(), B);
    assert_eq!(exact.of_one(belief, &[0.5, 0.5]).unwrap(), B);
}

/// Numbers that are no fractions with a small denominator, laws that do not add up, weights that say nothing: there is no answer.
#[test]
fn wrong_fractions() {
    let corners: [&[f64]; 2] = [&[1.0, 0.0], &[0.0, 1.0]];
    let answer = |physics: Rc<dyn Physics>| {
        let (mut exact, belief) = asked(&physics);
        exact.settled(belief, &corners, B, 1e-3)
    };
    assert_eq!(answer(known(1.0, 0.5, true)), Ok(Some(0.0)));
    // The next double after 1.
    assert_eq!(answer(known(1.0 + f64::EPSILON, 0.5, true)), Err(NoAnswer("an input is no fraction with a small denominator")));
    assert_eq!(answer(known(1.0, 0.4, true)), Err(NoAnswer("a law that does not add up to 1")));
    let physics = known(1.0, 0.5, true);
    let (mut exact, belief) = asked(&physics);
    let start = physics.initial()[0].0;
    let behind = physics.transition(start, [0, 2])[0].to;
    // 32,760,007 / 65,520,001 looks like one half and is none.
    assert_eq!(exact.first(&[(start, 32_760_007.0 / 65_520_001.0)]), Err(NoAnswer("an input is no fraction with a small denominator")));
    for (one, other, right) in [(1.0 / 3.0, 2.0 / 3.0, true), (1.0 / 3.0, 1.0 / 3.0, false), (1.0, 0.25, false), (1.25, -0.25, false), (0.0, 0.0, false), (0.0, 1.0, true)] {
        let first = exact.first(&[(start, one), (behind, other)]);
        assert!(if right { first.is_ok() } else { first == Err(NoAnswer("masses that are no belief")) }, "{one}, {other}: {first:?}");
    }
    for (one, other) in [(0.0, 0.0), (0.5, 0.25), (1.0, 1.0), (1.0, 1e-8)] {
        assert_eq!(exact.settled(belief, &[&[1.0, 0.0], &[one, other]], B, 1e-3), Err(NoAnswer("weights that do not add up to 1")), "{one}, {other}");
    }
    for bad in [-0.5, f64::NAN, f64::INFINITY] {
        assert!(exact.settled(belief, &[&[1.0, 0.0], &[0.5, bad]], B, 1e-3).is_err(), "{bad}");
    }
}

/// The observations that a belief holds possible are a set: none may be missing, none may be there twice, and no other one.
#[test]
fn observations_are_a_set() {
    let physics = known(1.0, 0.5, true);
    let (mut exact, belief) = asked(&physics);
    let ids: Vec<u32> = (0..6).map(|o| physics.obs_id(&V::Int(o))).collect();
    let mut sees = |a: usize, seen: &[usize]| exact.sees(belief, a, &seen.iter().map(|&o| ids[o]).collect::<Vec<_>>()).unwrap();
    assert!(sees(1, &[2, 3]) && sees(1, &[3, 2]) && sees(0, &[1]));
    for wrong in [&[2][..], &[3], &[], &[2, 2], &[3, 3], &[2, 3, 3], &[2, 4], &[2, 3, 4], &[1]] {
        assert!(!sees(1, wrong), "{wrong:?}");
    }
}

/// How likely agent i's observations are at most: no less than that, whatever was rounded. It sees a sign with the probability 1/10 after every move, so n of
/// them have the probability 10^-n.
#[test]
fn a_chance_is_rounded_up() {
    let of = |chances: [f64; 2]| {
        let seen = move |_: usize, _: Joint, agent: usize| if agent == 0 { chances.to_vec() } else { vec![1.0, 0.0] };
        let physics = game(1, [1, 2], 2, &[1.0], |_, _| vec![(0, 1.0)], seen, |_, joint| [0.0, joint[1] as f64]);
        let (start, sign) = (physics.initial()[0].0, physics.obs_id(&V::Int(0)));
        let exact = asked(&physics).0;
        move |n: usize| exact.chance(&[(start, 1.0)], &vec![(0, sign); n])
    };
    let chance = of([0.1, 0.9]);
    for n in 1..=12 {
        let (found, size) = (chance(n), 10f64.powi(n as i32));
        // The rest of the product to the last digit.
        assert!(found.mul_add(size, -1.0) >= 0.0 && found * size < 1.0 + 1e-13, "{n}: {found:e}");
    }
    // What is no law says nothing.
    assert_eq!(of([0.1, 0.8])(3), 1.0);
}
