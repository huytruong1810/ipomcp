//! `cells/regions.rs` by itself. Most faults here leave every part of the mixtures as large as it should be: only what lies in it is another one (check 092).

use super::*;
use crate::belief;
use crate::planner::one_search::aims;
use crate::planner::one_search::density::{asked, begin, decide, families, states_at_first, Problem};
use crate::run::{Args, GAMMA};

fn corner(place: &[f64]) -> Rc<Corner> {
    let spot = Spot { position: Rc::from(place), tile: 0, parts: Vec::new(), slip: f64::NAN, seen: 0, up: Vec::new(), best: 0, reach: 0.0, values: Vec::new() };
    Rc::new(Corner { place: Rc::from(place), weight: 1.0, spot: RefCell::new(spot) })
}

fn simplex(corners: Vec<Rc<Corner>>, volume: f64) -> Simplex {
    Simplex { corners, volume, possible: 3, sure: 3, ask: None, seen: 0 }
}

/// The whole of all aims, a new corner in it, and the pieces of the cut.
fn cut(at: &[f64]) -> (Simplex, Rc<Corner>, Vec<Simplex>) {
    let (whole, new) = (simplex((0..at.len()).map(|c| corner(&vertex(at.len(), c))).collect(), 1.0), corner(at));
    let piece = |(c, &volume): (usize, &f64)| {
        let mut piece = Simplex { volume, ..whole.clone() };
        piece.corners[c] = new.clone();
        piece
    };
    let pieces = at.iter().enumerate().filter(|x| *x.1 > 0.0).map(piece).collect();
    (whole, new, pieces)
}

fn turned(x: &Simplex) -> Simplex {
    Simplex { corners: x.corners.iter().map(|c| corner(&c.place.iter().rev().copied().collect::<Vec<_>>())).collect(), ..x.clone() }
}

#[test]
fn the_pieces_of_a_cut_cover_it_once() {
    type Fault = (&'static str, fn(&mut Rc<Corner>, &mut Vec<Simplex>));
    let faults: [Fault; 9] = [
        ("two volumes are exchanged", |_, x| (x[0].volume, x[1].volume) = (x[1].volume, x[0].volume)),
        ("one piece twice, with both volumes", |_, x| x[1].corners = x[0].corners.clone()),
        ("the corners of a piece in another order", |_, x| x[0].corners.reverse()),
        ("a piece in the mirror", |_, x| x[0] = turned(&x[0])),
        ("all pieces in the mirror", |_, x| x.iter_mut().for_each(|x| *x = turned(x))),
        ("a piece is missing", |_, x| drop(x.pop())),
        ("a piece more, without a volume", |_, x| x.push(Simplex { volume: 0.0, ..x[0].clone() })),
        ("one volume holds that of two", |_, x| (x[0].volume, x[1].volume) = (x[0].volume + x[1].volume, 0.0)),
        ("the new corner is another one", |new, _| *new = corner(&new.place.to_vec())),
    ];
    for at in [&[0.25, 0.75][..], &[0.625, 0.375], &[0.25, 0.125, 0.625], &[0.0, 0.25, 0.75], &[0.1, 0.2, 0.7]] {
        let says = |change: fn(&mut Rc<Corner>, &mut Vec<Simplex>)| {
            let ((whole, mut new, mut pieces), mut guards) = (cut(at), Guards::default());
            change(&mut new, &mut pieces);
            guards.cut(&whole, &new, &pieces);
            (guards.cuts.refused, guards.lost)
        };
        let (refused, lost) = says(|_, _| {});
        assert!(refused == 0 && lost < 1e-13, "{at:?}: {lost:e}");
        for (name, fault) in &faults {
            assert_eq!(says(*fault), (1, 1.0), "{at:?}: {name}");
        }
        // The pieces of another cut, with the volumes of this one.
        let ((whole, _, right), (_, new, mut pieces), mut guards) = (cut(at), cut(&vec![1.0 / at.len() as f64; at.len()]), Guards::default());
        pieces.truncate(right.len());
        pieces.iter_mut().zip(&right).for_each(|(x, y)| x.volume = y.volume);
        guards.cut(&whole, &new, &pieces);
        assert_eq!((guards.cuts.refused, guards.lost), (1, 1.0), "{at:?}: another corner");
    }
}

/// What rounding does to a cut passes and is lost: a volume that is a little off, and a corner that lies a little outside.
#[test]
fn what_rounding_does_to_a_cut_is_lost() {
    let off = 1e-13;
    let (whole, new, mut pieces) = cut(&[0.25, 0.125, 0.625]);
    pieces[1].volume += off;
    let mut guards = Guards::default();
    guards.cut(&whole, &new, &pieces);
    assert!(guards.cuts.refused == 0 && off * 0.99 < guards.lost && guards.lost < 3.0 * off, "{:e}", guards.lost);
    let (whole, new, pieces) = cut(&[-off, 0.5, 0.5 + off]);
    let mut guards = Guards::default();
    guards.cut(&whole, &new, &pieces);
    assert!(pieces.len() == 2 && guards.cuts.refused == 0 && off < guards.lost && guards.lost < 3.0 * off, "{:e}", guards.lost);
    // Far outside.
    let (whole, new, pieces) = cut(&[-0.25, 1.25]);
    let mut guards = Guards::default();
    guards.cut(&whole, &new, &pieces);
    assert_eq!((guards.cuts.refused, guards.lost), (1, 1.0));
}

fn made(k: usize, simplices: &[(&[f64], f64)]) -> Made {
    let numbers = (0..k).map(|_| 1.0).chain(simplices.iter().flat_map(|x| x.0.iter().copied())).collect();
    Made { given: (0..k).map(|k| (k as u32, 1.0)).collect(), numbers, volumes: simplices.iter().map(|x| x.1).collect(), exact: Some(0), item: 0 }
}

/// A known cell for a new one: what changes sides is lost, and what is another cell is refused, however large its parts are.
#[test]
fn cells_are_compared_by_their_corners() {
    let (left, right): (&[f64], &[f64]) = (&[1.0, 0.0, 0.5, 0.5], &[0.5, 0.5, 0.0, 1.0]);
    let known = made(2, &[(left, 0.5), (right, 0.5)]);
    let says = |new: Made| {
        let mut guards = Guards::default();
        (guards.region(&known, &new), guards.lost)
    };
    assert_eq!(says(made(2, &[(left, 0.5), (right, 0.5)])), (true, 0.0));
    let d = 1e-14;
    let (passes, lost) = says(made(2, &[(&[1.0, 0.0, 0.5 - d, 0.5 + d], 0.5 + d), (right, 0.5)]));
    // The corner has moved by d of all mixtures, and the volume is another one by as much.
    assert!(passes && 2.0 * d < lost && lost < 3.1 * d, "{lost:e}");
    let halves = |x: &'static [f64], y: &'static [f64]| made(2, &[(x, 0.5), (y, 0.5)]);
    let wrong = [
        ("exchanged", halves(&[0.5, 0.5, 0.0, 1.0], &[1.0, 0.0, 0.5, 0.5])),
        ("one twice", halves(&[1.0, 0.0, 0.5, 0.5], &[1.0, 0.0, 0.5, 0.5])),
        ("in the mirror", halves(&[0.0, 1.0, 0.5, 0.5], &[0.5, 0.5, 1.0, 0.0])),
        ("one is missing", made(2, &[(left, 0.5)])),
        ("other beliefs", Made { given: Rc::from([(0, 1.0), (2, 1.0)]), ..halves(&[1.0, 0.0, 0.5, 0.5], &[0.5, 0.5, 0.0, 1.0]) }),
        ("other likelihoods", Made { given: Rc::from([(0, 1.0), (1, 1.0 - 1e-15)]), ..halves(&[1.0, 0.0, 0.5, 0.5], &[0.5, 0.5, 0.0, 1.0]) }),
        ("another belief in whole numbers", Made { exact: Some(1), ..halves(&[1.0, 0.0, 0.5, 0.5], &[0.5, 0.5, 0.0, 1.0]) }),
    ];
    for (name, new) in wrong {
        assert!(!says(new).0, "{name}");
    }
    // One model has no room to move.
    let one = |x: f64| made(2, &[(&[x, 1.0 - x, x, 1.0 - x], 1.0)]);
    assert!(Guards::default().region(&one(0.5), &one(0.5)) && !Guards::default().region(&one(0.5), &one(0.5 + 1e-15)));
}

/// What becomes of the simplices of a cell: every piece of every cut, once, in its place.
#[test]
fn a_ledger_is_followed() {
    let (whole, _, pieces) = cut(&[0.25, 0.125, 0.625]);
    let (_, _, others) = cut(&[0.5, 0.25, 0.25]);
    let set = |x: &Simplex, possible: u32| Simplex { possible, sure: possible, ..x.clone() };
    let closed = |x: &Simplex, possible: u32| (Mark::Closed, set(x, possible));
    let follow = |left: Vec<(Mark, Simplex)>, cuts: Vec<(Simplex, Vec<Simplex>)>| {
        let (mut ledger, mut list) = (Ledger { had: Vec::new(), cuts: cuts.into(), left: left.into() }, Vec::new());
        (ledger.follow(whole.clone(), &mut list) && ledger.cuts.is_empty() && ledger.left.is_empty()).then(|| list.iter().map(|x| (x.0 == Mark::Closed, x.1.possible, x.1.volume)).collect::<Vec<_>>())
    };
    let one = || vec![(whole.clone(), pieces.clone())];
    // Not cut at all; cut into parts with different actions; cut into parts that are one again.
    assert_eq!(follow(vec![closed(&whole, 1)], Vec::new()), Some(vec![(true, 1, 1.0)]));
    assert_eq!(follow(vec![closed(&pieces[0], 1), closed(&pieces[1], 2), closed(&pieces[2], 1)], one()), Some(vec![(true, 1, 0.25), (true, 2, 0.125), (true, 1, 0.625)]));
    assert_eq!(follow(pieces.iter().map(|x| closed(x, 2)).collect(), one()), Some(vec![(true, 2, 1.0)]));
    let wrong = [
        ("two parts exchanged", vec![closed(&pieces[1], 1), closed(&pieces[0], 1), closed(&pieces[2], 1)]),
        ("one part twice", vec![closed(&pieces[0], 1), closed(&pieces[0], 1), closed(&pieces[2], 1)]),
        ("a part is missing", vec![closed(&pieces[0], 1), closed(&pieces[1], 1)]),
        ("a part more", pieces.iter().chain([&pieces[0]]).map(|x| closed(x, 1)).collect()),
        ("a part of another cut", vec![closed(&others[0], 1), closed(&pieces[1], 1), closed(&pieces[2], 1)]),
        ("a part in the mirror", vec![closed(&turned(&pieces[0]), 1), closed(&pieces[1], 1), closed(&pieces[2], 1)]),
        ("more than its certificate leaves", vec![(Mark::Closed, Simplex { possible: 3, sure: 1, ..pieces[0].clone() }), closed(&pieces[1], 1), closed(&pieces[2], 1)]),
    ];
    for (name, left) in wrong {
        assert_eq!(follow(left, one()), None, "{name}");
    }
    // The cut of somebody else.
    assert_eq!(follow(others.iter().map(|x| closed(x, 1)).collect(), vec![(simplex(whole.corners.clone(), 0.5), others.clone())]), None);
}

/// A search that has decided, between aims.
fn searched(name: &str, corners: usize) -> Minds {
    belief::reset();
    let physics = aims::physics(name).unwrap();
    let problem = Problem { name: name.into(), horizon: 3, families: families(&*physics, name, corners).unwrap(), history: Vec::new(), unknown: 0.0, physics };
    let args = Args::parse(&["--at-once".to_string(), "--vectors".to_string(), "2".to_string()]);
    let mut minds = Minds::new(&problem.physics, problem.horizon, GAMMA, asked(&args));
    let mut tree = begin(&mut minds, &problem, None).unwrap();
    decide(&mut minds, &mut tree, &states_at_first(&problem), |_, _| {}).2.unwrap();
    minds
}

/// Changes of the simplices of a cell that leave their volumes, or their number, as they were. False if there is nothing to change.
type Change = (&'static str, fn(&mut Vec<Simplex>) -> bool);
const CHANGES: [Change; 7] = [
    ("the first one in the mirror", |x| {
        let new = turned(&x[0]);
        let other = new.corners.iter().zip(&x[0].corners).any(|(x, y)| x.place != y.place);
        x[0] = new;
        other
    }),
    ("a corner in the middle", |x| {
        let k = x[0].corners.len();
        let middle: Vec<f64> = (0..k).map(|d| x[0].corners.iter().map(|c| c.place[d]).sum::<f64>() / k as f64).collect();
        x[0].corners[0] = corner(&middle);
        true
    }),
    ("two exchanged", |x| {
        let last = x.len() - 1;
        x.swap(0, last);
        last > 0
    }),
    ("one twice", |x| {
        let last = x.len() - 1;
        x[last].corners = x[0].corners.clone();
        last > 0
    }),
    ("one is missing", |x| x.pop().is_some()),
    ("one more", |x| {
        x.push(Simplex { volume: 0.0, ..x[0].clone() });
        true
    }),
    ("another volume", |x| {
        x[0].volume *= 0.5;
        true
    }),
];

/// Cells of a search: what they were made for, what follows them, and what a judgment leaves. Each question is asked once as it is, and once for every change.
#[test]
fn a_cell_with_other_models_is_refused() {
    let mut asked = [[0; CHANGES.len()]; 3];
    for (name, corners) in [("tiger-joint-v1+own+friend", 2), ("uav-v4+own,post00x10+own,post22x10", 2), ("uav-v2+own,post00x10+own,post02x10+own,post22x10", 3)] {
        let mut minds = searched(name, corners);
        assert_eq!(minds.refused(), 0);
        let cells: Vec<(u32, usize)> = (0..minds.items.len() as u32).filter_map(|x| if minds.items[x as usize].agent != 1 { None } else if let Kind::Cell(id) = minds.items[x as usize].kind { Some((x, id as usize)) } else { None }).collect();
        for (x, id) in cells.into_iter().filter(|x| !minds.cells[1].cells[x.1].simplices.is_empty()).collect::<Vec<_>>() {
            let (right, done, action) = (minds.cells[1].cells[id].simplices.clone(), minds.items[x as usize].done, minds.items[x as usize].possible.trailing_zeros() as usize);
            let made = minds.cells[1].cells[id].made.clone();
            let after = if done { minds.cells_after(x, action).unwrap() } else { Vec::new() };
            let mark = if done { Mark::Closed } else { Mark::Open };
            for change in std::iter::once(None).chain((0..CHANGES.len()).map(Some)) {
                let mut other = right.clone();
                if change.is_some_and(|k| !(CHANGES[k].1)(&mut other)) {
                    continue;
                }
                minds.cells[1].cells[id].simplices = other;
                let told = |minds: &Minds| [&minds.guards.regions, &minds.guards.steps, &minds.guards.books].map(|x| (x.asked, x.refused));
                let before = told(&minds);
                if let Some(made) = made.clone() {
                    minds.holds(1, made);
                }
                if done {
                    minds.follows(x, action, &after);
                }
                (minds.cells[1].ledger.had, minds.cells[1].ledger.left) = (right.clone(), right.iter().map(|x| (mark, x.clone())).collect());
                minds.balance(x);
                for (k, (new, old)) in told(&minds).into_iter().zip(before).enumerate() {
                    assert_eq!(new.1 - old.1, if change.is_some() { new.0 - old.0 } else { 0 }, "{name}, item {x}, question {k}: {:?}", change.map(|k| CHANGES[k].0));
                    if let Some(change) = change {
                        asked[k][change] += new.0 - old.0;
                    }
                }
            }
            minds.cells[1].cells[id].simplices = right;
            // Observations: one is missing, one comes twice, two are exchanged.
            if after.len() > 1 {
                let mut turned = after.clone();
                (turned[0].1, turned[1].1) = (after[1].1, after[0].1);
                for wrong in [after[1..].to_vec(), after.iter().chain(&after[..1]).copied().collect(), [&after[..1], &after[..1], &after[2..]].concat()] {
                    assert!(!minds.follows(x, action, &wrong), "{name}, item {x}: {wrong:?} in the place of {after:?}");
                }
                assert_eq!(minds.follows(x, action, &turned), after[0].1 == after[1].1);
            }
        }
    }
    println!("questions by guard (new cells, successors, judgments) and change: {asked:?}");
    assert!(asked.iter().flatten().all(|&n| n > 0));
}

/// The start of a game is every mixture of the aims once, or the single models that were asked for.
#[test]
fn a_game_starts_with_all_models() {
    let mut minds = searched("uav-v4+own,post00x10+own,post22x10", 2);
    let cells: Vec<Rc<Made>> = minds.cells[1].cells.iter().filter_map(|x| x.made.clone()).collect();
    let mut refused = |item: u32, exact: Option<u32>, places: Option<&[Vec<f64>]>| {
        let before = minds.guards.regions.refused;
        minds.starts(item, exact, 2, places);
        minds.guards.regions.refused > before
    };
    let first = &cells[0];
    assert!(!refused(first.item, first.exact, None));
    // Another belief; one model for all of them.
    assert!(refused(first.item, first.exact.map(|x| x + 1), None) && refused(first.item, None, None) && refused(first.item, first.exact, Some(&[vec![0.5, 0.5]])));
    // The other cells hold the models of another place, or what is left of them after some moves: a part of them, in one piece or in several.
    let whole = |x: &Made| x.volumes == [1.0] && x.numbers == first.numbers;
    let (mut parts, mut others) = (0, 0);
    for made in &cells[1..] {
        assert_eq!((refused(made.item, first.exact, None), refused(made.item, made.exact, None)), (made.exact != first.exact || !whole(made), !whole(made)));
        (parts, others) = (parts + !whole(made) as usize, others + whole(made) as usize);
    }
    assert!(parts > 5 && others > 0, "{parts}, {others}");
}
