//! The worked examples E1 to E9 and the three test games of annex 2, section 7: the numbers printed there against this program, in whole numbers where the annex gives a value of a model, else in doubles.

use crate::block::{self, Line, PLANNERS, check, tables, write};
use crate::fault::fault;
use crate::game::{Domain, Event, Game, MATCH, PURSE, Rules, Small, TIES};
use crate::play::{Got, Planner, Real, always_random};
use crate::solve::{NOISE, Solver, Start, best_in_doubles, best_in_whole_numbers, members};
use crate::whole::{Int, sum};
use std::rc::Rc;

/// How far a double may be from a printed fraction.
const NEAR: f64 = 1e-12;

fn fraction(text: &str) -> (i64, i64) {
    match text.split_once('/') {
        Some((n, d)) => (n.parse().unwrap(), d.parse().unwrap()),
        None => match text.split_once('.') {
            Some((n, d)) => {
                let low = 10i64.pow(d.len() as u32);
                let sign = if n.starts_with('-') { -1 } else { 1 };
                (n.parse::<i64>().unwrap() * low + sign * d.parse::<i64>().unwrap(), low)
            }
            None => (text.parse().unwrap(), 1),
        },
    }
}

pub fn float(text: &str) -> f64 {
    let (n, d) = fraction(text);
    n as f64 / d as f64
}

/// The tests in their order; the first difference of each.
#[derive(Default)]
pub struct Report {
    pub done: usize,
    pub wrong: Vec<String>,
}

impl Report {
    fn is(&mut self, what: &str, got: f64, right: &str) {
        self.done += 1;
        if (got - float(right)).abs() > NEAR * float(right).abs().max(1.0) {
            self.wrong.push(format!("{what}: {got}, right is {right}"));
        }
    }
    fn holds(&mut self, what: &str, ok: bool, got: impl std::fmt::Debug) {
        self.done += 1;
        if !ok {
            self.wrong.push(format!("{what}: {got:?}"));
        }
    }
    /// The values of a model for some steps, exactly the fractions of the annex, and the doubles beside them.
    fn values(&mut self, solver: &mut Solver, what: &str, model: u32, agent: usize, steps: usize, right: &[&str]) {
        let belief = solver.belief(model);
        let q = solver.plan(agent, &belief, steps);
        let (whole, one) = solver.whole_values(model, steps);
        for (a, text) in right.iter().enumerate() {
            let (n, d) = fraction(text);
            self.holds(&format!("{what}, action {a}, whole numbers"), whole[a].times(d) == one.times(n), whole[a].float() / one.float());
            self.is(&format!("{what}, action {a}"), q[a], text);
        }
    }
}

struct Own<'a>(&'a Domain);

impl Rules for Own<'_> {
    fn actions(&self) -> [usize; 2] {
        self.0.actions()
    }
    fn step(&self, state: u32, joint: [usize; 2]) -> Vec<Event> {
        self.0.step(state, joint)
    }
    fn known(&self, state: u32) -> u32 {
        self.0.known(state)
    }
}

fn set(mask: u8) -> Vec<usize> {
    members(mask).collect()
}

fn tiger(report: &mut Report) {
    let d = Domain::tiger();
    let (left, right) = (d.tiger_state(0), d.tiger_state(1));
    let seen = |g: usize, c: usize| d.physics.all_observations(0)[3 * g + c];          // growl GL or GR, creak CL, CR or S
    // E1 and E2
    let (game, start) = tables(&Own(&d), &[(left, 7), (right, 3)]);
    let mut s = Solver::new(game.clone(), 1);
    let zero = s.types(&start, false)[0][1];
    report.values(&mut s, "E1", zero, 1, 1, &["-1", "-64", "-16"]);
    let share = |s: &mut Solver, model: u32| -> f64 { let b = s.belief(model); sum(b.iter().filter(|e| s.of_pair(1, e.0).0 == game.state(left)).map(|e| e.1)) };
    for (what, o, text) in [("(GL, S)", seen(0, 2), "289/313"), ("(GL, CL)", seen(0, 0), "289/338"), ("(GR, S)", seen(1, 2), "3/11")] {
        let next = s.after(zero, 0, game.class(1, 0, o).unwrap());
        let p = share(&mut s, next);
        report.is(&format!("E2 after {what}"), p, text);
    }
    // E3, E4 and E5
    let (game, start) = tables(&Own(&d), &[(left, 1), (right, 1)]);
    let mut s = Solver::new(game.clone(), 3);
    let models = s.types(&start, false);
    let [_, zero, one] = models[0];
    report.values(&mut s, "E3, one step", zero, 1, 1, &["-1", "-40", "-40"]);
    report.values(&mut s, "E3, two steps", zero, 1, 2, &["9/10", "-40.95", "-40.95"]);
    report.values(&mut s, "E3, three steps", zero, 1, 3, &["2001987/800000", "-39.145", "-39.145"]);
    let next = s.after(zero, 0, game.class(1, 0, seen(0, 2)).unwrap());
    let p = sum(s.belief(next).iter().filter(|e| s.of_pair(1, e.0).0 == game.state(left)).map(|e| e.1));
    report.is("E3 after L and (GL, S)", p, "17/20");
    report.values(&mut s, "E3 after L and (GL, S), two steps", next, 1, 2, &["147473/40000", "-82.95", "1.05"]);
    report.values(&mut s, "E4", one, 1, 3, &["961906387/64000000", "-117924989/3200000", "-117924989/3200000"]);
    let mut full = Planner::new(&mut s, &start, &models, block::true_types(2));
    let belief = full.belief(&mut s, &[(0, game.class(0, 0, seen(0, 0)).unwrap())]).unwrap_or_default();
    for (level, text) in [(None, "5/8"), (Some(0), "9/64"), (Some(1), "15/64")] {
        let p = sum(belief.iter().filter(|e| s.level(s.of_pair(0, e.0).1) == level).map(|e| e.1));
        report.is(&format!("E5, probability of level {level:?}"), p, text);
    }
}

fn uav(report: &mut Report) {
    let d = Domain::uav();
    let (game, start) = tables(&Own(&d), &[(d.uav_state((2, 0), (1, 0)), 1), (d.uav_state((2, 0), (2, 1)), 1)]);
    let mut s = Solver::new(game, 1);
    let [_, zero, one] = s.types(&start, false)[0];
    let mine = start.states.iter().map(|&(state, w)| (s.pair(0, state, NOISE), w)).collect();
    let mine = s.begin(0, 0, mine);
    report.values(&mut s, "E6, the UAV at level 0", mine, 0, 1, &["6"; 5]);
    report.values(&mut s, "E6, the target at level 0", zero, 1, 1, &["0", "-20", "0", "-20", "-10"]);
    report.values(&mut s, "E6, the target at level 1", one, 1, 1, &["0", "-20", "0", "-20", "-10"]);
    let best = s.policy(0, mine);
    report.holds("E6, the best actions of the UAV", set(best) == [0, 1, 2, 3, 4], set(best));
    let best = s.policy(1, zero);
    report.holds("E6, the best actions of the target", set(best) == [0, 2], set(best));
    for own in 0..5 {
        let belief = s.belief(mine);
        let on = sum(s.step(0, &belief, own).iter().flat_map(|kid| kid.1.iter().map(|e| e.1)));
        report.is(&format!("E6, the UAV meets the target after action {own}"), 1.0 - on, "1/5");
    }
}

fn pursuit(report: &mut Report) {
    let d = Domain::pursuit();
    let (game, start) = tables(&Own(&d), &[(d.pursuit_state(20, 13, 5), 3), (d.pursuit_state(20, 13, 2), 1)]);
    let mut s = Solver::new(game.clone(), 2);
    let models = s.types(&start, false);
    let low = start.states.iter().map(|&(state, w)| (s.pair(0, state, NOISE), w)).collect();
    let chaser = s.begin(0, 0, low);
    report.values(&mut s, "E7, chaser", chaser, 0, 2, &["54571/1280", "-8643/1280", "6709/1280", "6709/1280"]);
    for (goal, level, right, best) in [
        (0, 1, ["100", "657/8", "-1.95", "-1223/32"], &[0][..]),
        (0, 2, ["100", "-96", "-1.95", "-100"], &[0]),
        (1, 1, ["-1.95", "-501/64", "-1.95", "-1223/32"], &[0, 2]),
        (1, 2, ["-1.95", "-96", "-1.95", "-100"], &[0, 2]),
    ] {
        let (what, model) = (format!("E7, runner with goal {}, level {}", [5, 2][goal], level - 1), models[goal][level]);
        report.values(&mut s, &what, model, 1, 2, &right);
        let got = s.policy(1, model);
        report.holds(&format!("{what}, the best actions"), set(got) == best, set(got));
    }
    let got = s.policy(0, chaser);
    report.holds("E7, the best actions of the chaser", set(got) == [0], set(got));
    let belief = s.belief(chaser);
    let kids = s.step(0, &belief, 0);
    report.is("E7, the game goes on after N", sum(kids.iter().flat_map(|k| k.1.iter().map(|e| e.1))), "9/16");
    // the chaser in 12 hears the runner, or hears nothing
    let law = |chaser: i64, runner: i64| { let t = d.tables_pursuit().state_id((runner, chaser, 0, 0, 5)); d.physics.observe(t, [0, 0], 0)[0].0 };
    let (hears, nothing) = (game.class(0, 0, law(12, 13)), game.class(0, 0, law(12, 56)));
    let next = hears.map_or(NOISE, |c| s.after(chaser, 0, c));
    report.holds("E7, after N the chaser hears the runner", next != NOISE, next);
    if next != NOISE {
        let belief = s.belief(next);
        for (cell, goal, text) in [(13, 5, "1/3"), (14, 5, "1/3"), (5, 2, "1/9"), (13, 2, "1/9"), (14, 2, "1/9")] {
            let state = game.state(d.pursuit_state(12, cell, goal));
            report.is(&format!("E7, after N the runner in {cell} with goal {goal}"), sum(belief.iter().filter(|e| s.of_pair(0, e.0).0 == state).map(|e| e.1)), text);
        }
    }
    // an observation that never occurs in the tables has no class; any other class than the one that follows is one that the chaser holds impossible
    let other = nothing.unwrap_or(u16::MAX);
    let got = s.after(chaser, 0, other);
    report.holds("E7, a chaser that hears nothing after N is lost", got == NOISE, got);
}

/// The columns of the tables of E8: noise, level 0, level 1, mean, ties against and for it, agent 0 lost, with a rescue, j lost.
type Row = (&'static str, [&'static str; 9]);

fn test_game(report: &mut Report, name: &str, rules: &Small, start: u32, horizon: usize, variation: bool, first: [usize; 2], value: Option<&str>, rows: &[Row]) {
    let (game, start) = tables(rules, &[(start, 1)]);
    let mut s = Solver::new(game, horizon);
    let models = s.types(&start, variation);
    for (k, level) in [(1, 0), (2, 1)] {
        let got = s.policy(1, models[0][k]);
        report.holds(&format!("E8, {name}, first action of j at level {level}"), set(got) == [first[level]], set(got));
    }
    let ws: &[usize] = if variation { &[2] } else { &[0, 1, 2, 3, 4, 5] };
    let lines = block::lines(&mut s, &start, variation, ws, |_, _, _| ());
    for (planner, right) in rows {
        let (by_type, got) = if *planner == "almost" {
            almost(&mut s, &start, variation)
        } else {
            let l = lines.iter().find(|l| l.planner == *planner && l.w == 2).unwrap();
            (l.by_type, l.got)
        };
        let numbers = [by_type[0], by_type[1], by_type[2], got.mean, got.ties[0], got.ties[1], got.lost[0], got.rescue, got.lost[1]];
        let names = ["against noise", "against level 0", "against level 1", "mean", "ties against it", "ties for it", "agent 0 lost", "with a rescue", "j lost"];
        for ((x, text), what) in numbers.into_iter().zip(right).zip(names) {
            report.is(&format!("E8, {name}, {planner}, {what}"), x, text);
        }
        let (added, rescue) = (got.gain, float(right[7]) - float(right[3]));
        report.holds(&format!("E8, {name}, {planner}, what a rescue adds, summed up directly"), (added - rescue).abs() <= NEAR, (added, rescue));
    }
    if let Some(text) = value {
        report.is(&format!("E8, {name}, value of the full belief"), lines.iter().find(|l| l.planner == "full" && l.w == 2).unwrap().value.unwrap(), text);
    }
    let checked = check(&lines, variation);
    report.holds(&format!("E8, {name}, checks 2 to 9"), checked.is_ok(), &checked);
    let folder = std::env::temp_dir().join(format!("levels-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let written = write(&folder, "test", horizon, variation, &lines, ws);
    report.holds(&format!("E8, {name}, the file"), written.is_ok(), &written);
    std::fs::remove_dir_all(&folder).unwrap();
}

/// "Almost level 1 only" holds noise with probability 10^-12 and level 1 with the rest.
fn almost(s: &mut Solver, start: &Start, variation: bool) -> ([f64; 3], Got) {
    let models = s.types(start, variation);
    let mut planner = Planner::new(s, start, &models, [1, 0, 999_999_999_999]);
    let by_type = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(|t| { let real = Real::new(s, start, &models, t); planner.play(s, &real).mean });
    let real = Real::new(s, start, &models, block::true_types(2));
    (by_type, planner.play(s, &real))
}

#[rustfmt::skip]
fn test_games(report: &mut Report) {
    test_game(report, "game 1", &MATCH, 0, 2, false, [0, 1], Some("8/5"), &[
        ("full", ["43/32", "39/16", "6/5", "8/5", "8/5", "8/5", "0", "8/5", "0"]),
        ("one", ["369/320", "19/32", "137/80", "253/200", "253/200", "253/200", "2/5", "291/200", "1/2"]),
        ("one or noise", ["97/80", "19/16", "137/80", "291/200", "291/200", "291/200", "0", "291/200", "1/2"]),
        ("zero", ["449/320", "39/16", "27/32", "1147/800", "1147/800", "1147/800", "3/5", "8/5", "0"]),
        ("noise", ["117/80", "39/16", "39/80", "507/400", "507/400", "507/400", "0", "507/400", "0"]),
        ("random", ["39/32", "39/32", "39/32", "39/32", "39/32", "39/32", "0", "39/32", "1/4"]),
        ("almost", ["97/80", "19/16", "137/80", "291/200", "291/200", "291/200", "0", "291/200", "1/2"]),
    ]);
    test_game(report, "game 1 with the variation", &MATCH, 0, 2, true, [0, 1], None, &[
        ("full", ["97/80", "19/16", "35/16", "677/400", "677/400", "677/400", "0", "677/400", "0"]),
        ("one", ["369/320", "19/32", "35/16", "601/400", "601/400", "601/400", "2/5", "677/400", "0"]),
        ("one or noise", ["97/80", "19/16", "35/16", "677/400", "677/400", "677/400", "0", "677/400", "0"]),
        ("zero", ["449/320", "39/16", "27/32", "1147/800", "1147/800", "1147/800", "3/5", "8/5", "0"]),
        ("noise", ["117/80", "39/16", "39/80", "507/400", "507/400", "507/400", "0", "507/400", "0"]),
        ("random", ["39/32", "39/32", "39/32", "39/32", "39/32", "39/32", "0", "39/32", "0"]),
        ("almost", ["97/80", "19/16", "35/16", "677/400", "677/400", "677/400", "0", "677/400", "0"]),
    ]);
    test_game(report, "game 2", &TIES, 0, 2, false, [0, 1], None, &[
        ("full", ["39/40", "19/20", "39/20", "291/200", "291/200", "291/200", "0", "291/200", "0"]),
        ("one", ["43/48", "19/60", "39/20", "1499/1200", "1499/1200", "1499/1200", "2/5", "291/200", "0"]),
        ("one or noise", ["39/40", "19/40", "39/20", "21/16", "117/100", "291/200", "0", "21/16", "0"]),
        ("zero", ["43/48", "39/20", "19/60", "369/400", "369/400", "369/400", "3/5", "251/200", "0"]),
        ("noise", ["39/40", "39/40", "39/40", "39/40", "99/200", "291/200", "0", "39/40", "0"]),
        ("random", ["13/20", "13/20", "13/20", "13/20", "13/20", "13/20", "0", "13/20", "1/6"]),
        ("almost", ["39/40", "19/40", "39/20", "21/16", "117/100", "291/200", "0", "21/16", "0"]),
    ]);
    test_game(report, "game 3", &PURSE, 0, 3, false, [0, 1], Some("2537/500"), &[
        ("full", ["4143/800", "2281/400", "931/200", "2537/500", "2537/500", "2537/500", "0", "2537/500", "0"]),
        ("one", ["143/32", "2643/800", "4507/800", "18807/4000", "18807/4000", "18807/4000", "2/5", "39647/8000", "1/2"]),
        ("one or noise", ["4107/800", "1483/400", "4507/800", "39647/8000", "39647/8000", "39647/8000", "0", "39647/8000", "1/2"]),
        ("zero", ["1357/320", "2281/400", "2603/800", "16743/4000", "66611/16000", "67333/16000", "13/20", "80823/16000", "1/4"]),
        ("noise", ["4143/800", "2281/400", "931/200", "2537/500", "2537/500", "2537/500", "0", "2537/500", "0"]),
        ("random", ["3023/800", "3023/800", "3023/800", "3023/800", "3023/800", "3023/800", "0", "3023/800", "3/8"]),
        ("almost", ["4107/800", "1483/400", "4507/800", "39647/8000", "39647/8000", "39647/8000", "0", "39647/8000", "1/2"]),
    ]);
}

/// E9: two actions with given values, in units of 10^-11. One state, and j has one action only.
fn ties(report: &mut Report) {
    const UNIT: i64 = 100_000_000_000;
    let table = [
        (UNIT, UNIT - 100, &[0, 1][..], true),
        (UNIT, UNIT - 105, &[0], true),
        (UNIT, UNIT - 120, &[0], false),
        (0, -100, &[0, 1], true),
        (0, -120, &[0], false),
        (100 * UNIT, 100 * UNIT - 10_000, &[0, 1], true),
        (100 * UNIT, 100 * UNIT - 12_000, &[0], false),
        (-100 * UNIT, -100 * UNIT - 10_000, &[0, 1], true),
    ];
    for (k, (a, b, right, flagged)) in table.into_iter().enumerate() {
        let what = format!("E9, line {}", k + 1);
        let exact = best_in_whole_numbers(&[Int::new(a as i128), Int::new(b as i128)], Int::new(UNIT as i128));
        report.holds(&format!("{what}, whole numbers"), set(exact) == right, set(exact));
        let (sure, near) = best_in_doubles(&[a as f64 / UNIT as f64, b as f64 / UNIT as f64]);
        report.holds(&format!("{what}, flagged"), near.is_empty() != flagged, (sure, near));
        // the same through a whole decision of a model in a game
        let game = Rc::new(Game::new(&Two { pay: [a, b] }, &[0]));
        let mut s = Solver::new(game, 1);
        let pair = s.pair(0, 0, NOISE);
        let model = s.begin(0, 0, vec![(pair, 1)]);
        let got = s.policy(0, model);
        report.holds(&format!("{what}, as a decision"), set(got) == right && s.flags.len() == flagged as usize, (set(got), s.flags.len()));
    }
}

struct Two {
    pay: [i64; 2],
}

impl Rules for Two {
    fn actions(&self) -> [usize; 2] {
        [2, 1]
    }
    fn unit(&self) -> i64 {
        100_000_000_000
    }
    fn step(&self, state: u32, joint: [usize; 2]) -> Vec<Event> {
        vec![Event { to: state, p: (1, 1), pay: [self.pay[joint[0]], 0], ended: false, see: [vec![(0, (1, 1))], vec![(0, (1, 1))]] }]
    }
}

/// All tests. A program that stops within one of them has noticed something too.
pub fn all() -> Report {
    let mut report = Report::default();
    for (name, part) in [("E1 to E5", tiger as fn(&mut Report)), ("E6", uav), ("E7", pursuit), ("E8", test_games), ("E9", ties)] {
        let mut own = Report::default();
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| part(&mut own)));
        report.done += own.done;
        report.wrong.append(&mut own.wrong);
        if let Err(cause) = ended {
            let text = cause.downcast_ref::<String>().cloned().or(cause.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            report.wrong.push(format!("{name} stops: {text}"));
        }
    }
    report
}

/// Every fault of annex 3, section 6, and the first test that fails with it.
#[cfg(feature = "faults")]
pub fn faults() -> usize {
    std::panic::set_hook(Box::new(|_| ()));
    let mut missed = 0;
    for name in crate::fault::NAMES {
        crate::fault::set(name);
        let report = all();
        missed += report.wrong.is_empty() as usize;
        println!("{name} | {} of {} | {}", report.wrong.len(), report.done, report.wrong.first().map_or("NOT NOTICED", |w| w));
        assert!(fault(name));
    }
    crate::fault::set("");
    println!("{} faults, {missed} not noticed", crate::fault::NAMES.len());
    missed
}

#[allow(unused)]
fn unused(_: &Line) {
    let _ = (PLANNERS, always_random as fn(&mut Solver, &Real) -> Got, fault("a line is missing"));
}
