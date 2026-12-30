//! What the guards do by themselves, and what a decision says that did not end as it should (check 080, section 3).

use super::super::super::density::whole::{joining, row};
use super::super::super::density::{self, begin, begin_joined, decide, divided, losses, states_at_first, LOSS};
use super::super::super::guards::{above, apart, below, compound, over, rescaled, times, Guard, NO_LAW, TOO_MUCH};
use super::cases::{beliefs, game, E, THREE};
use super::*;
use crate::physics::Trans;
use crate::planner::inputs::Inputs;
use crate::run::Args;
use serde_json::Value as J;

fn args(text: &str) -> Args {
    Args::parse(&text.split_whitespace().map(str::to_string).collect::<Vec<_>>())
}

#[test]
fn numbers_are_close_in_proportion() {
    let mut guard = Guard::default();
    let mut close = |x: f64, y: f64| guard.close([(0.5, 0.5), (x, y)].into_iter(), String::new).is_some();
    let step = 1.0 / (1u64 << 46) as f64;
    assert!(close(0.25, 0.25 + 0.25 * step) && close(1e-300, 1e-300 * (1.0 + step)) && close(0.0, 0.0));
    // A small number is not close to another small one, nor to 0, and what is no number is close to nothing.
    assert!(!close(1e-300, 1.1e-300) && !close(0.0, 1e-300) && !close(0.25, 0.25 + step) && !close(f64::NAN, 0.25) && !close(0.25, f64::NAN) && !close(f64::NAN, f64::NAN));
    assert_eq!((guard.asked, guard.refused), (9, 6));
    assert!(guard.first.is_some() && guard.widest <= 2.0 * step);
}

/// What one guard refuses stands in the row, with its place and the first time in words, and is counted.
#[test]
fn every_refusal_is_told() {
    let made = problem_of("small", 2, 2, 1, 0).unwrap();
    let mut minds = Minds::new(&made.physics, made.horizon, crate::run::GAMMA, density::asked(&args("--at-once --vectors 2")));
    let guards = &mut minds.guards;
    let mut all = vec![("signals", &mut guards.signals), ("ties", &mut guards.ties), ("alone", &mut guards.alone), ("masks", &mut guards.masks), ("singles", &mut guards.singles), ("cuts", &mut guards.cuts), ("books", &mut guards.books)];
    all.extend([("regions", &mut guards.regions), ("steps", &mut guards.steps), ("points", &mut guards.points), ("children", &mut guards.children), ("covers", &mut guards.covers), ("uppers", &mut guards.uppers), ("rivals", &mut guards.rivals)]);
    all.extend([("masses", &mut guards.masses), ("signs", &mut guards.signs), ("charges", &mut guards.charges), ("inputs", &mut guards.inputs), ("beliefs", &mut minds.floor[1].same)]);
    let names: Vec<&str> = all.iter().map(|x| x.0).collect();
    for (k, (name, guard)) in all.into_iter().enumerate() {
        guard.says(true, 0.25, || unreachable!());
        (0..=k).for_each(|n| assert!(!guard.says(false, 1.0, || format!("{name}, time {n}"))));
    }
    let told = minds.guarded(0.0);
    for (k, name) in names.iter().enumerate() {
        assert_eq!((&told[name]["asked"], &told[name]["refused"], &told[name]["widest"], &told[name]["first"]), (&J::from(k + 2), &J::from(k + 1), &J::from(0.25), &J::from(format!("{name}, time 0"))));
    }
    assert_eq!(told["refused"], (1..=names.len()).sum::<usize>());
    // Everything in the row that has a number of refusals was refused here, but for what is asked in the tables over states.
    assert_eq!(told.as_object().unwrap().iter().filter(|x| !x.1["asked"].is_null() && x.0 != "pairs").count(), names.len());
    assert_eq!((&told["pairs"]["refused"], minds.refused()), (&J::from(0), (1..=names.len()).sum::<usize>() as u64));
    minds.side[1].pairs.refused += 1;
    assert_eq!((&minds.guarded(0.0)["pairs"]["refused"], minds.refused()), (&J::from(1), (1..=names.len()).sum::<usize>() as u64 + 1));
}

/// A decision whose charges do not cover what was taken for the same shows nothing, whatever it can lose.
#[test]
fn a_failed_end_test_takes_the_proof_away() {
    for seed in 0..4 {
        for taken in [0.0, 1e-9] {
            belief::reset();
            let made = problem_of("small", 2, 2, 1, seed).unwrap();
            let new = || Minds::new(&made.physics, made.horizon, crate::run::GAMMA, density::asked(&args("--at-once --vectors 2")));
            let (mut minds, mut also) = (new(), new());
            let mut tree = begin(&mut minds, &made, None).unwrap();
            minds.floor[1].same.widest = taken;
            let (_, loss, end) = decide(&mut minds, &mut tree, &states_at_first(&made), |_, _| {});
            belief::reset();
            let (rule, shape) = joining(&args("--joined --threshold 4")).unwrap();
            let mut search = begin_joined(&mut also, &made, None, rule, shape).unwrap();
            also.floor[1].same.widest = taken;
            let joined = search.decide(&mut also, LOSS).map(|_| ());
            assert!(loss <= LOSS && search.loss <= LOSS);
            for end in [end, joined] {
                match end {
                    Ok(()) => assert_eq!(taken, 0.0),
                    Err(e) => assert!(taken > 0.0 && e.to_string().contains(TOO_MUCH), "{e}"),
                }
            }
        }
    }
}

/// The same in a row. The other agent starts with one of two beliefs that are apart by the part r, less than 2^-45. So they are kept as one, but a margin may
/// need them more often than the charge allows.
#[test]
fn a_row_without_its_charges_shows_nothing() {
    let made = |r: f64| {
        let mut made = beliefs(&[0.75, 0.25], &THREE, 0, 0.625);
        let first = &mut made.families[0];
        let other = |corner: &Vec<(u32, f64)>| vec![(corner[0].0, 0.75 * (1.0 - r / 3.0)), (corner[1].0, 0.25 * (1.0 + r))];
        let second = Family { prior: first.prior.split_off(1), corners: first.corners.iter().map(other).collect() };
        made.families.push(second);
        made
    };
    for form in ["--joined --threshold 4", "--joined --settle", "--threshold 4", "--settle"] {
        for (r, kept) in [(0.0, true), (1e-15, true), (2.7e-14, false)] {
            belief::reset();
            let found = J::from(density::row(&made(r), &args(&format!("--at-once --vectors 2 {form}")), 0).unwrap());
            belief::reset();
            let game = J::from(row(made(r), &args(&format!("--game --at-once --vectors 2 {form}")), None).unwrap());
            let shown = ["returned_action", "possible_actions", "loss"].map(|x| !found[x].is_null());
            println!("{form}, apart by {r:e}: {}, proven {}, shown {shown:?}; the game: {}", found["end"], found["proven"], game["error"]);
            assert_eq!((&found["proven"], shown), (&J::from(kept), [kept; 3]));
            // If no rival is left there is no margin either.
            assert!(kept || found["margin"].is_null() && found["margins"].is_null());
            assert_eq!((game["error"].is_null(), game["game"].is_null()), (kept, !kept));
            assert!(kept || [&found["end"], &game["error"]].iter().all(|x| x.as_str().unwrap().contains(TOO_MUCH)) && game["until_then"]["limit"] == false);
            assert_eq!(found["guards"]["charges"]["refused"], !kept as u64);
        }
    }
}

/// A limit is asked for before a step only. If the last step goes over it, the decision stands and says so.
#[test]
fn a_last_step_over_the_limit_is_told() {
    let mut over = 0;
    for seed in 0..4 {
        for form in ["--threshold 4", "--joined --threshold 4"] {
            let decided = |limit: u64| {
                belief::reset();
                J::from(density::row(&problem_of("small", 2, 2, 1, seed).unwrap(), &args(&format!("--at-once --vectors 2 --limit {limit} {form}")), 0).unwrap())
            };
            let whole = decided(u64::MAX - 1);
            assert_eq!((&whole["proven"], &whole["guards"]["over_the_limit"]), (&J::from(true), &J::from(false)));
            // The smallest limit with which the search still ends.
            let (mut stopped, mut ended) = (0, 4 * whole["everything"].as_u64().unwrap());
            while ended - stopped > 1 {
                let limit = (ended + stopped) / 2;
                *(if decided(limit)["proven"] == true { &mut ended } else { &mut stopped }) = limit;
            }
            let (last, before) = (decided(ended), decided(stopped));
            assert_eq!((&last["returned_action"], &last["everything"]), (&whole["returned_action"], &whole["everything"]));
            assert!(before["returned_action"].is_null() && before["margin"].is_null() && before["proven"] == false, "{before}");
            over += (last["guards"]["over_the_limit"] == true) as usize;
        }
    }
    println!("{over} of 8 decisions ended with a step over the limit");
    assert!(over > 0);
}

/// If a later decision is stopped, the row has the decisions before it and nothing of this one.
#[test]
fn a_stopped_game_keeps_its_first_decisions() {
    let (mut stopped, mut kept) = (0, 0);
    for form in ["--joined --threshold 4", "--joined --settle", "--threshold 4"] {
        let played = |limit: u64| {
            belief::reset();
            J::from(row(beliefs(&[E, 1.0 - E], &THREE, 3, 0.4375), &args(&format!("--game --at-once --vectors 2 --limit {limit} {form}")), None).unwrap())
        };
        let whole = played(u64::MAX - 1);
        let (game, everything) = (whole["game"].as_array().unwrap(), whole["game"][3]["everything"].as_u64().unwrap());
        assert_eq!(game.len(), 4);
        for part in 0..100 {
            // The limit is on a part of what is counted, so a game may end.
            let found = played(everything * part / 100);
            let ended = found["error"].is_null();
            let until = (if ended { &found["game"] } else { &found["until_then"]["game"] }).as_array().unwrap();
            assert!(if ended { until.len() == 4 } else { found["game"].is_null() && found["error"].as_str().unwrap().contains(&format!("after {} steps", until.len())) }, "{found}");
            assert!(until.iter().zip(game).all(|(x, y)| (&x["returned_action"], &x["proven"], &x["everything"]) == (&y["returned_action"], &y["proven"], &y["everything"])));
            // What it had counted when it stopped, and why it did.
            let counted = |x: &J| x["everything"].as_u64().unwrap();
            assert!(ended || found["until_then"]["limit"] == true && counted(&found["until_then"]) >= (everything * part / 100).max(until.last().map_or(0, counted)));
            (stopped, kept) = (stopped + !ended as usize, kept + (!ended && !until.is_empty()) as usize);
        }
    }
    println!("{stopped} of 300 games were stopped, {kept} of them after a decision");
    assert!(stopped > 50 && kept > 20);
}

/// Every number on the way to a charge is rounded to the side that says more, and only by the last digits.
#[test]
fn charges_are_rounded_to_the_safe_side() {
    let mut rng = PyRandom::from_text("guards/charges");
    for _ in 0..50_000 {
        let mut random = || (0.5 + rng.random()) * 2f64.powi(rng.choice(60) as i32 - 55);
        let (x, y) = (random(), random());
        let (big, small) = (max(x, y), min(x, y));
        // A sum and a difference in doubles, and what rounding took from them, which is a double too.
        let (sum, less) = (big + small, big - small);
        let (rest, lack) = (small - (sum - big), (big - less) - small);
        assert!(above([x, y]) - sum >= rest && below([x, y]) - sum <= rest && apart(x, y) - less >= lack && apart(y, x) == apart(x, y));
        // `mul_add` rounds once, so the sign is right.
        assert!(x.mul_add(y, -times(x, y)) <= 0.0 && over(x, y).mul_add(y, -x) >= 0.0);
        assert!(compound(x, y) >= above([x, y]) && compound(x, y) >= x + y + x * y);
        let near = |found: f64, right: f64| (found - right).abs() <= 4.0 * f64::EPSILON * right;
        assert!(near(above([x, y]), sum) && near(below([x, y]), sum) && near(times(x, y), x * y) && near(over(x, y), x / y) && near(compound(x, y), x + y + x * y));
    }
    // What is nothing stays nothing, and what nobody knows is without a bound.
    assert_eq!((above([]), above([0.0, 0.25]), below([0.25, 0.0]), times(0.0, 3.0), over(0.0, 0.0), apart(0.1, 0.1), compound(0.0, 0.1)), (0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.1));
    assert!([over(1.0, 0.0), over(1.0, -1.0), over(1.0, f64::NAN)].iter().all(|&x| x == f64::INFINITY) && above([f64::NAN, 1.0]).is_nan());
    let mut guards = Minds::new(&problem_of("small", 2, 2, 1, 0).unwrap().physics, 2, GAMMA, config(false)).guards;
    for (part, lost) in [(0.0, 0.0), (0.25, 0.25), (0.5, 0.75f64.next_up()), (0.5, 1.0)] {
        guards.lose(part);
        assert_eq!(guards.lost, lost);
    }
    guards.lost = 0.0;
    guards.lose(f64::NAN);
    assert_eq!(guards.lost, 1.0);
}

/// A mass takes the place of another one and is scaled to its size. How far it is from the mass that is meant then, as a part of that, is no more than the charge.
#[test]
fn a_change_of_scale_is_charged() {
    // In units of 2^-40: what has come before, what comes now, and what has come with another observation and takes its place.
    let apart = |old: &[i128], here: &[i128], there: &[i128]| {
        let all = |x: &[i128], y: &[i128]| x.iter().chain(y).sum::<i128>();
        let (right, kept) = (all(old, here), all(old, there));
        let off: i128 = (0..old.len()).map(|k| ((old[k] + there[k]) * right - (old[k] + here[k]) * kept).abs()).sum();
        let far: i128 = here.iter().zip(there).map(|(x, y)| (x - y).abs()).sum();
        (off as f64 / (kept * right) as f64, rescaled(far as f64, all(there, &[]) as f64), far as f64 / all(there, &[]) as f64)
    };
    // check 092: apart by 7 d, and the differences before the scale are 16 d / 3.
    let one = 1i128 << 40;
    let (off, charge, before) = apart(&[0, one / 16], &[one / 32, 5 * one / 32], &[one / 32 + 8, 5 * one / 32]);
    let d = 8.0 / one as f64;
    assert!((off / d - 7.0).abs() < 1e-6 && off < charge && before < off, "{off:e}, {charge:e}, {before:e}");
    let (mut rng, mut widest, mut more) = (PyRandom::from_text("guards/scales"), 0.0, 0);
    for _ in 0..20_000 {
        let n = 1 + rng.choice(5);
        let shape = [1usize, 1 << 10, 1 << 30][rng.choice(3)];
        let old: Vec<i128> = (0..n).map(|_| rng.choice(shape) as i128).collect();
        let sizes: Vec<usize> = (0..n).map(|_| 1 << [4, 20, 30][rng.choice(3)]).collect();
        let here: Vec<i128> = sizes.into_iter().map(|size| 1 + rng.choice(size) as i128).collect();
        let there: Vec<i128> = here.iter().map(|&x| (x + rng.choice(9) as i128 - 4).max(0)).collect();
        if there.iter().sum::<i128>() == 0 {
            continue;
        }
        let (off, charge, before) = apart(&old, &here, &there);
        assert!(off <= charge, "{old:?}, {here:?}, {there:?}: {off:e}, {charge:e}");
        (widest, more) = (max(widest, if charge > 0.0 && charge < f64::INFINITY { off / charge } else { 0.0 }), more + (off > before) as usize);
    }
    println!("at most {widest:.3} of the charge is needed; the differences before the scale are too small in {more} of 20,000 cases");
    assert!(widest > 0.9 && more > 100);
}

/// Which numbers are a law: fractions that add up to 1, and other doubles up to their rounding, which is told. Nothing else.
#[test]
fn laws_add_up_to_one() {
    let start = |chances: &[f64]| {
        let mut inputs = Inputs::default();
        inputs.start(chances.iter().copied());
        (inputs.wrong.is_some(), inputs.other.is_some(), inputs.off)
    };
    let e = 2f64.powi(-30);
    assert_eq!((start(&[0.25, 0.75]), start(&[0.3, 0.3, 0.4]), start(&[1.0])), ((false, false, 0.0), (false, false, 0.0), (false, false, 0.0)));
    for fine in [&[e, 1.0 - e][..], &[0.6 / 1.1, 0.5 / 1.1], &[0.5 + 2e-12, 0.5 - 2e-12]] {
        let (wrong, other, off) = start(fine);
        assert!(!wrong && other && 0.0 < off && off <= 4.0 * f64::EPSILON, "{fine:?}: {off:e}");
    }
    for bad in [&[0.25, 0.5][..], &[0.5, 0.5, 1e-14], &[0.5, 0.5 - 1e-14], &[1.25, -0.25], &[f64::NAN, 1.0], &[f64::INFINITY], &[0.0], &[], &[e, 1.0]] {
        assert!(start(bad).0, "{bad:?}");
    }
    let signals = |law: &[(u32, f64)]| {
        let mut inputs = Inputs::default();
        inputs.signals(law);
        inputs.wrong.is_some()
    };
    assert_eq!([signals(&[(0, 0.5), (1, 0.5)]), signals(&[(0, 0.5), (0, 0.5)]), signals(&[(0, 0.5), (1, 0.25)])], [false, true, true]);
    let moves = |p: f64, reward: f64| {
        let mut inputs = Inputs::default();
        inputs.moves(&[Trans { to: 0, p, r: [reward, f64::NAN] }, Trans { to: 1, p: 0.5, r: [0.0; 2] }], 0);
        (inputs.wrong.is_some(), inputs.other.is_some(), inputs.off)
    };
    assert_eq!((moves(0.5, -4.25), moves(0.5, 1.0 / 7.0), moves(0.5, 1.0 / 11.0)), ((false, false, 0.0), (false, false, 0.0), (false, true, 0.0)));
    assert!(moves(0.25, 1.0).0 && moves(0.5, f64::NAN).0 && moves(0.5, f64::INFINITY).0);
}

/// A domain one of whose laws does not add up to 1 proves nothing, in any form. The probabilities are those of the first state at the start and after a move, and of
/// the first observation of each agent.
#[test]
fn a_domain_without_laws_proves_nothing() {
    let made = |start: f64, next: f64, seen: [f64; 2]| {
        let rewards = |s: usize, joint: Joint| [(joint[0] == s) as u8 as f64, (joint[1] == s) as u8 as f64];
        let physics = game(2, [2, 2], 2, &[start, 0.5], move |_, _| vec![(0, next), (1, 0.5)], move |_, _, agent| vec![seen[agent], 0.5], rewards);
        let states: Vec<u32> = physics.initial().iter().map(|x| x.0).collect();
        // The other agent believes in one of the two states, or in the other one.
        let family = Family { prior: physics.initial().to_vec(), corners: states.iter().map(|&s| vec![(s, 1.0)]).collect() };
        Problem { name: "made".into(), physics, horizon: 2, families: vec![family], history: Vec::new(), unknown: 0.0 }
    };
    let more = 0.5 + 1e-9;
    for form in ["--joined --threshold 4", "--joined --settle", "--threshold 4", "--settle"] {
        for (k, (start, next, seen)) in [(0.5, 0.5, [0.5, 0.5]), (more, 0.5, [0.5, 0.5]), (0.5, more, [0.5, 0.5]), (0.5, 0.5, [more, 0.5]), (0.5, 0.5, [0.5, more])].into_iter().enumerate() {
            belief::reset();
            let found = J::from(density::row(&made(start, next, seen), &args(&format!("--at-once --vectors 2 {form}")), 0).unwrap());
            println!("{form}, law {k}: {}, proven {}, {}", found["end"], found["proven"], found["guards"]["inputs"]["first"]);
            assert_eq!((found["proven"] == true, !found["returned_action"].is_null(), found["guards"]["inputs"]["refused"] == 0), (k == 0, k == 0, k == 0));
            assert!(k == 0 || found["end"].as_str().unwrap().contains(NO_LAW));
        }
    }
}

/// The bound for agent i's own sums grows with their length, and when it is worth nothing there is no proof.
#[test]
fn sums_without_a_bound_prove_nothing() {
    for (longest, proven) in [(0, true), (1 << 20, true), (1 << 46, false)] {
        for seed in 0..4 {
            belief::reset();
            let made = problem_of("small", 2, 2, 1, seed).unwrap();
            let new = || Minds::new(&made.physics, made.horizon, GAMMA, density::asked(&args("--at-once --vectors 2")));
            let (mut minds, mut also) = (new(), new());
            let mut tree = begin(&mut minds, &made, None).unwrap();
            minds.guards.adds(longest);
            let (_, loss, end) = decide(&mut minds, &mut tree, &states_at_first(&made), |_, _| {});
            belief::reset();
            let (rule, shape) = joining(&args("--joined --threshold 4")).unwrap();
            let mut search = begin_joined(&mut also, &made, None, rule, shape).unwrap();
            also.guards.adds(longest);
            let joined = search.decide(&mut also, LOSS).map(|_| ());
            for (minds, proves) in [(&minds, end.is_ok() && loss <= LOSS), (&also, joined.is_ok())] {
                assert_eq!(proves, proven, "sums of {longest}, seed {seed}");
                // What every step can do: eight sums of so many numbers.
                let least = 8.0 * longest as f64 * f64::EPSILON / 2.0;
                assert!(!proven || minds.guards.rounding > least && (longest == 0 || minds.guards.rounding < 100.0 * least), "{:e}", minds.guards.rounding);
            }
        }
    }
}

/// Every margin of the older search is charged when it is proven, with what is lost and seen then. So it is never more than the margin itself.
#[test]
fn margins_are_charged_when_they_are_proven() {
    let mut proven = 0;
    for seed in 0..30 {
        belief::reset();
        let made = problem_of("small", 2, 2, 1, seed).unwrap();
        let mut minds = Minds::new(&made.physics, made.horizon, GAMMA, density::asked(&args("--at-once --vectors 2")));
        let mut tree = begin(&mut minds, &made, None).unwrap();
        decide(&mut minds, &mut tree, &states_at_first(&made), |minds, tree| {
            // For what was seen at least and at most. The charge of an earlier margin is not above that of now for a probability of 1.
            let (least, most) = (minds.rounding[0] * tree.arrived, 1.001 * (minds.rounding[0] + minds.beyond() + minds.slips(1)));
            for (sure, margin) in tree.sure.iter().zip(&tree.proven).filter(|x| x.1.is_finite()) {
                assert!((least..=most).contains(&(margin - sure)), "{sure:e}, {margin:e}, {least:e}, {most:e}");
                proven += 1;
            }
            assert!(tree.sure.iter().zip(&tree.proven).all(|(sure, margin)| margin.is_finite() || sure == margin));
        })
        .2
        .unwrap();
    }
    assert!(proven > 50, "only {proven} margins");
}

/// The ends of a loss and of a quotient are the least and the most over all that is possible, but for the rounding outwards.
#[test]
fn ends_of_losses_and_of_quotients() {
    // check 092: the third action loses more against the second one than against the first, which is proven to be the best up to a tolerance.
    let example = losses(&[(0.0, 0.0), (-0.0000008, -0.0000008), (0.0000996, 0.0000996)]);
    assert!(example.iter().zip([0.0000008, 0.0, 0.0001004]).all(|(x, right)| x.0 <= right && right <= x.1 && x.1 - x.0 < 1e-18), "{example:?}");
    let mut rng = PyRandom::from_text("guards/ends");
    for _ in 0..5_000 {
        // Numbers with few digits, so that all differences here are exact.
        let mut ends = |from: i64, width: usize| {
            let low = from + rng.choice(41) as i64;
            (low as f64 / 64.0, (low + rng.choice(width) as i64) as f64 / 64.0)
        };
        let by: Vec<(f64, f64)> = (0..4).map(|b| if b == 0 { (0.0, 0.0) } else { ends(-20, 9) }).collect();
        for (a, (least, most)) in losses(&by).into_iter().enumerate() {
            let at = |picked: usize| (0..4).map(|b| if picked >> b & 1 == 1 { by[b].1 } else { by[b].0 }).collect::<Vec<f64>>();
            let lost: Vec<f64> = (0..16).map(|picked| at(picked).iter().map(|x| at(picked)[a] - x).fold(0.0, max)).collect();
            let (low, high) = (lost.iter().copied().fold(f64::INFINITY, |x, y| if y < x { y } else { x }), lost.iter().copied().fold(0.0, max));
            assert!(least <= low && low <= least.next_up().next_up() && high <= most && most <= high.next_up().next_up(), "{a} of {by:?}: {least:e} to {most:e}, not {low:e} to {high:e}");
        }
        let ((low, high), (least, most)) = (ends(-20, 9), ends(1, 9));
        let (first, last) = divided((low, high), (least, most)).unwrap();
        // `mul_add` rounds once, so the sign is right.
        assert!([least, most].iter().all(|&p| first.mul_add(p, -low) <= 0.0 && last.mul_add(p, -high) >= 0.0), "{low} to {high} by {least} to {most}: {first:e} to {last:e}");
        let near = |end: f64, x: f64| [least, most].iter().any(|p| (end - x / p).abs() <= 4.0 * f64::EPSILON * (x / p).abs() + 1e-300);
        assert!(near(first, low) && near(last, high));
    }
    let nothing = [((0.0, 1.0), (0.0, 1.0)), ((0.0, 1.0), (-0.5, 1.0)), ((1.0, 0.0), (0.5, 1.0)), ((0.0, f64::NAN), (0.5, 1.0)), ((f64::NAN, 1.0), (0.5, 1.0)), ((0.0, 1.0), (f64::NAN, 1.0)), ((0.0, f64::INFINITY), (0.5, 1.0)), ((0.0, 1.0), (1.0, 0.5))];
    assert!(nothing.iter().all(|&(x, p)| divided(x, p).is_none()));
}

/// `--values`: for every own action the least and the most that it loses against the best one, by the exact values, also where the ends are far apart; and nothing at
/// all if the search was stopped by the limit, which it has for itself.
#[test]
fn what_an_action_loses_lies_between_its_ends() {
    let (mut told, mut stopped, mut wide) = (0, 0, 0);
    for (name, corners, seeds) in [("small", 2, 0..14), ("small", 3, 0..3), ("tiger-joint-v1+own+friend", 2, 0..2), ("uav-v4+own,post00x10+own,post22x10", 2, 0..2)] {
        for seed in seeds {
            belief::reset();
            let Some(made) = problem_of(name, corners, 2, 1, seed) else { continue };
            let (pieces, open) = all_pieces(&made).unwrap();
            let (q, probability) = exact_values(&made, &pieces, 0).unwrap();
            let best = q.iter().copied().fold(f64::NEG_INFINITY, max);
            let action = |x: &J| made.physics.action_index(0, x.as_str().unwrap()).unwrap();
            let up_to = |width: f64, more: &str| {
                belief::reset();
                J::from(density::row(&made, &args(&format!("--at-once --vectors 2 --threshold 4 --values --width {width:e} {more}")), 0).unwrap())
            };
            let asked = |more: &str| up_to(2e-6, more);
            let whole = asked("");
            let values = &whole["values"];
            if whole["guards"]["refused"] != 0 || values["guards"]["refused"] != 0 {
                continue;
            }
            assert_eq!((&whole["proven"], &values["end"], &values["complete"]), (&J::from(true), &J::from("every difference"), &J::from(true)), "{name}, seed {seed}");
            let (largest, charge) = (values["largest"].as_f64().unwrap(), values["charge"].as_f64().unwrap());
            let slack = (EPS + 4.0 * open) * largest / probability;
            let leader = action(&whole["returned_action"]);
            assert!((0.0..1e-6 * largest / probability).contains(&charge) && whole["worse_by"].as_array().unwrap().len() + 1 == q.len(), "{charge:e}");
            for row in whole["worse_by"].as_array().unwrap() {
                let (b, least, most) = (action(&row[0]), row[1].as_f64().unwrap(), row[2].as_f64().unwrap());
                let behind = q[leader] - q[b];
                assert!(least <= most && least - charge - slack <= behind && behind <= most + charge + slack, "{name}, seed {seed}: {b} is behind by {behind}: {row}");
            }
            let losses = values["loss"].as_array().unwrap();
            assert_eq!(losses.iter().map(|x| action(&x[0])).collect::<Vec<_>>(), (0..q.len()).collect::<Vec<_>>());
            for (row, q) in losses.iter().zip(&q) {
                let (least, most) = (row[1].as_f64().unwrap(), row[2].as_f64().unwrap());
                assert!(0.0 <= least && least <= most && most - least <= 6e-6 * largest / probability + 4.0 * charge, "{row}");
                assert!(least - slack <= best - q && best - q <= most + slack, "{name}, seed {seed}: loses {}: {row}", best - q);
                told += 1;
            }
            for width in [0.01, 0.1, 0.3] {
                let found = up_to(width, "");
                assert_eq!(found["values"]["complete"], true);
                for (row, q) in found["values"]["loss"].as_array().unwrap().iter().zip(&q) {
                    let (least, most) = (row[1].as_f64().unwrap(), row[2].as_f64().unwrap());
                    assert!(0.0 <= least && least - slack <= best - q && best - q <= most + slack && most - least <= 3.0 * width * largest / probability, "{name}, seed {seed}, width {width}: loses {}: {row}", best - q);
                    wide += (most - least > 0.001 * largest) as usize;
                }
            }
            // The smallest limit with which the decision is still proven leaves less than the second search needs, or not.
            let everything = whole["everything"].as_u64().unwrap();
            let (mut less, mut enough) = (0, 4 * everything);
            while enough - less > 1 + everything / 1000 {
                let limit = (less + enough) / 2;
                *(if asked(&format!("--limit {limit}"))["proven"] == true { &mut enough } else { &mut less }) = limit;
            }
            let found = asked(&format!("--limit {enough}"));
            let values = &found["values"];
            assert_eq!((&found["proven"], &found["returned_action"]), (&J::from(true), &whole["returned_action"]));
            if values["complete"] == true {
                assert_eq!((&found["worse_by"], &values["loss"], &values["end"]), (&whole["worse_by"], &whole["values"]["loss"], &J::from("every difference")));
            } else {
                assert!(values["end"] != "every difference" && values["complete"] == false && [&found["worse_by"], &values["loss"], &values["charge"]].iter().all(|x| x.is_null()), "{values}");
                stopped += 1;
            }
            // Without a proven action there is nothing to compare.
            let found = asked("--limit 1");
            assert!(found["proven"] == true || found["worse_by"].is_null() && found["values"].is_null(), "{found}");
        }
    }
    println!("{told} losses, {wide} more with ends far apart, {stopped} searches stopped by their own limit");
    assert!(wide > 20);
    assert!(told > 30 && stopped > 2);
}

/// `--ties` has the limit of the row for itself. Without an answer the row says so and goes on.
#[test]
fn best_actions_of_single_models_have_a_limit() {
    let (mut stopped, mut kept, mut later) = (0, 0, 0);
    for (seed, form) in (0..6).flat_map(|seed| ["--threshold 4", "--joined --threshold 4", "--joined --settle"].map(|form| (seed, form))) {
        let played = |limit: u64| {
            belief::reset();
            J::from(row(problem_of("small", 2, 2, 2, seed).unwrap(), &args(&format!("--game --ties {form} --grid 3 --at-once --vectors 2 --limit {limit}")), Some(Points::Grid(3))).unwrap())
        };
        let whole = played(u64::MAX - 1);
        let Some(game) = whole["game"].as_array() else { continue };
        // The smallest limit with which the game still ends.
        let (mut less, mut enough) = (0, 4 * game.last().unwrap()["everything"].as_u64().unwrap());
        while enough - less > 1 {
            let limit = (less + enough) / 2;
            *(if played(limit)["error"].is_null() { &mut enough } else { &mut less }) = limit;
        }
        for limit in [enough, less, enough / 2, enough / 4, 2 * enough, 4 * enough] {
            let found = played(limit);
            let steps = if found["error"].is_null() { &found["game"] } else { &found["until_then"]["game"] };
            let mut open = false;
            for (step, right) in steps.as_array().unwrap().iter().zip(game) {
                assert_eq!((&step["returned_action"], &step["proven"]), (&right["returned_action"], &right["proven"]));
                later += open as usize;
                open = !step["ties_end"].is_null();
                if open {
                    assert!(step["best"].is_null() && right["ties_end"].is_null());
                    stopped += 1;
                } else {
                    assert!(step["best"] == right["best"] && !step["best"].is_null());
                    kept += 1;
                }
            }
        }
    }
    println!("{kept} answers, {stopped} questions without one, {later} decisions after one of these");
    assert!(stopped > 10 && kept > 50 && later > 0);
}

/// Single models have a certificate only with `--at-once`. With aims nothing else is asked for; without aims the row says that it rests on bounds.
#[test]
fn single_models_without_a_certificate_are_refused_or_told() {
    // With AT_ONCE in the environment every test runs as if `--at-once` was there.
    let always = density::config(false).at_once;
    for points in [Points::Mean, Points::Grid(2), Points::Drawn(5, 0), Points::Even(5, 0)] {
        let words = match points {
            Points::Mean => "--mean",
            Points::Grid(_) => "--grid 2",
            Points::Drawn(..) => "--points 5",
            _ => "--points 5 --even",
        };
        for form in ["--joined", "--joined --settle", "--threshold 4", "--settle"] {
            for (name, aims) in [("small", false), ("tiger-joint-v1+own+friend", true)] {
                for once in ["", "--at-once --vectors 2"] {
                    belief::reset();
                    let made = || problem_of(name, 2, 2, 1, 1).unwrap();
                    let decided = density::row(&made(), &args(&format!("{words} {form} {once}")), 0).map(J::from);
                    belief::reset();
                    let game = row(made(), &args(&format!("--game {words} {form} {once}")), Some(points)).map(J::from);
                    if aims && once.is_empty() && !always {
                        assert!([decided, game].iter().all(|x| x.as_ref().is_err_and(|e| e.contains("no certificate without --at-once"))), "{name} {words} {form}");
                        continue;
                    }
                    let (decided, game) = (decided.unwrap(), game.unwrap());
                    let guards = [&decided["guards"], if game["error"].is_null() { &game["game"][1]["guards"] } else { &game["until_then"]["guards"] }];
                    assert!(guards.iter().all(|x| (x["on_bounds"] == 0) == aims), "{name} {words} {form} {once}: {guards:?}");
                }
            }
        }
    }
}
