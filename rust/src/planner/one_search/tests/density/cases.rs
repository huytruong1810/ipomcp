//! Small games made by hand in which numbers that are nearly the same are not the same (check 076, 079, 080): beliefs, rows of signals, ties, rivals, limits.
//! The search may give up. It may not call an action proven that loses more than `LOSS`. A second table holds games in which nothing is refused.

use super::super::super::aims;
use super::super::super::density::whole::row;
use super::super::super::density::{self, families};
use super::super::super::floor::Floor;
use super::*;
use crate::run::Args;
use serde_json::Value as J;

/// A domain by its laws: next states by (state, own action, other action); the law of each agent's observations by (next state, both actions, agent); both
/// rewards.
pub fn game(
    states: usize,
    actions: [usize; 2],
    observations: usize,
    start: &[f64],
    moves: impl Fn(usize, Joint) -> Vec<(u8, f64)>,
    seen: impl Fn(usize, Joint, usize) -> Vec<f64>,
    rewards: impl Fn(usize, Joint) -> [f64; 2],
) -> Rc<dyn Physics> {
    let rows: Vec<(usize, Joint)> = (0..states).flat_map(|s| (0..actions[0]).flat_map(move |a| (0..actions[1]).map(move |b| (s, [a, b])))).collect();
    let small = Small {
        seed: 0,
        states,
        actions,
        observations,
        ends: false,
        moves: rows.iter().map(|&(s, joint)| moves(s, joint)).collect(),
        seen: rows.iter().flat_map(|&(s, joint)| [seen(s, joint, 0), seen(s, joint, 1)]).collect(),
        rewards: rows.iter().map(|&(s, joint)| rewards(s, joint)).collect(),
        goals: vec![[0.0; 2]; states],
    };
    Rc::new(crate::physics::Tables::new(Started(small, start.to_vec()), "made"))
}

/// The same with another belief at the start.
struct Started(Small, Vec<f64>);

impl Native for Started {
    type S = u8;
    fn identity(&self) -> (&'static str, &'static str, V) {
        ("tests", "Started", V::Int(0))
    }
    fn actions(&self, agent: usize) -> &'static [&'static str] {
        self.0.actions(agent)
    }
    fn initial(&self) -> Vec<(u8, f64)> {
        self.1.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(s, &p)| (s as u8, p)).collect()
    }
    fn transition(&self, state: &u8, joint: Joint) -> Vec<(u8, f64)> {
        self.0.transition(state, joint)
    }
    fn observation(&self, following: &u8, joint: Joint, agent: usize) -> Vec<(V, f64)> {
        self.0.observation(following, joint, agent)
    }
    fn reward(&self, state: &u8, joint: Joint, following: &u8, agent: usize) -> f64 {
        self.0.reward(state, joint, following, agent)
    }
    fn terminal(&self, _: &u8) -> bool {
        false
    }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) {
        self.0.reward_bounds(agent)
    }
    fn all_observations(&self, agent: usize) -> Vec<V> {
        self.0.all_observations(agent)
    }
    fn value(&self, state: &u8) -> V {
        self.0.value(state)
    }
}

/// The other agent has two aims: its reward, and half of the part of it that is above 0.
fn problem(physics: Rc<dyn Physics>, horizon: usize, history: &[(usize, i64)]) -> Problem {
    between("tiger+own+gain0.5", physics, horizon, history)
}

fn between(aims: &str, physics: Rc<dyn Physics>, horizon: usize, history: &[(usize, i64)]) -> Problem {
    let physics = aims::over(physics, aims).unwrap();
    let families = families(&*physics, "tiger", 2).unwrap();
    let history = history.iter().map(|&(a, o)| (a, physics.obs_id(&V::Int(o)))).collect();
    Problem { name: "made".into(), physics, horizon, families, history, unknown: 0.0 }
}

const FORMS: [&str; 5] = ["--joined --threshold 4", "--joined --settle", "--joined --threshold 1e300 --every", "--threshold 4", "--settle"];

/// What the program said in one form: the action if it is called proven, and the guards that refused something.
struct Said {
    form: String,
    action: Option<String>,
    refused: Vec<String>,
}

/// What it says at the last decision, in every form.
fn said(made: impl Fn() -> Problem, more: &str) -> Vec<Said> {
    let one = |form: &&str| {
        belief::reset();
        let text = format!("--game --at-once --vectors 2 --limit 100000000 {form} {more}");
        let args = Args::parse(&text.split_whitespace().map(str::to_string).collect::<Vec<_>>());
        let points = more.contains("--mean").then_some(Points::Mean);
        let found = row(made(), &args, points).map(J::from).unwrap_or_else(|e| serde_json::json!({ "error": e }));
        let last = found["game"].as_array().and_then(|x| x.last().cloned()).unwrap_or(J::Null);
        let (end, guards) = if last.is_null() { (found["error"].to_string(), &found["until_then"]["guards"]) } else { (format!("proven {}, {}", last["proven"], last["returned_action"]), &last["guards"]) };
        let first: Vec<String> = guards.as_object().into_iter().flatten().filter(|x| !x.1["first"].is_null()).map(|x| format!("{} {} times, first: {}", x.0, x.1["refused"], x.1["first"])).collect();
        println!("  {text}: {end}. Refused: {first:?}");
        let refused = guards.as_object().into_iter().flatten().filter(|x| x.1["refused"].as_u64() > Some(0)).map(|x| x.0.clone()).collect();
        Said { form: text, action: if last["proven"] == true { Some(last["returned_action"].as_str().unwrap().to_string()) } else { None }, refused }
    };
    FORMS.iter().map(one).collect()
}

/// No form may call another action proven, at least so many forms prove this one, and the guard that is meant refuses something in at least one form.
fn check(name: &str, right: &str, least: usize, meant: Option<&str>, said: Vec<Said>) -> Vec<String> {
    let mut wrong: Vec<String> = said.iter().filter_map(|x| x.action.as_ref().filter(|a| *a != right).map(|a| format!("{name}: {} calls {a} proven in the place of {right}", x.form))).collect();
    let (proven, seen) = (said.iter().filter(|x| x.action.is_some()).count(), said.iter().filter(|x| meant.is_none_or(|meant| x.refused.iter().any(|y| y == meant))).count());
    let refused = meant.map_or(String::new(), |meant| format!("; the guard {meant} refused something in {seen}"));
    println!("{name}: {proven} of {} forms with a proof, {} wrong{refused}", said.len(), wrong.len());
    if wrong.is_empty() && proven < least {
        wrong.push(format!("{name}: only {proven} forms prove {right}"));
    }
    if seen == 0 {
        wrong.push(format!("{name}: the guard {meant:?} refused nothing"));
    }
    wrong
}

/// One observation, the same for all.
fn nothing(observations: usize) -> Vec<f64> {
    (0..observations).map(|o| (o == 0) as u8 as f64).collect()
}

/// What agent i sees has a small probability p, so all margins are small. Its rewards do not depend on the other agent.
fn rivals(rewards: [f64; 3], p: f64) -> Problem {
    let seen = move |_: usize, _: Joint, agent: usize| if agent == 0 { vec![p, 1.0 - p] } else { nothing(2) };
    let physics = game(1, [3, 2], 2, &[1.0], |_, _| vec![(0, 1.0)], seen, move |_, joint| [rewards[joint[0]], (joint[1] == 0) as u8 as f64]);
    problem(physics, 1, &[(2, 0)])
}

/// The other agent guesses which of two states it is in. Its belief in the first one is tiny, and one signal hardly changes it, but the next one does.
pub fn beliefs(first: &[f64], signals: &'static [[f64; 4]; 2], history: usize, safe: f64) -> Problem {
    let seen = move |s: usize, _: Joint, agent: usize| if agent == 0 { [vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]][s].clone() } else { signals[s].to_vec() };
    // Agent i sees the state. It takes what is safe, or bets that the other agent guesses the first state.
    let rewards = move |s: usize, joint: Joint| [if joint[0] == 0 { safe } else { (joint[1] == 0) as u8 as f64 }, (joint[1] == s) as u8 as f64];
    let physics = game(2, [2, 2], 4, first, |s, _| vec![(s as u8, 1.0)], seen, rewards);
    problem(physics, 1, &vec![(0, 0); history])
}

/// The same signals, but nothing has been played: they come while both agents look ahead. Agent i knows the state. Its first action leads to what is safe, or
/// to the bet, three steps later.
fn beliefs_ahead(first: &[f64], signals: &'static [[f64; 4]; 2], safe: f64) -> Problem {
    // A state is the one that the other agent guesses, the steps so far, and what agent i has chosen.
    let id = |s: usize, steps: usize, bet: usize| if steps == 0 { s } else { 4 * steps - 2 + 2 * bet + s };
    let of = |x: usize| if x < 2 { (x, 0, 0) } else { ((x - 2) % 2, (x + 2) / 4, (x - 2) / 2 % 2) };
    assert!((0..14).all(|x| { let (s, steps, bet) = of(x); id(s, steps, bet) == x }));
    let moves = move |x: usize, joint: Joint| match of(x) {
        (s, 0, _) => vec![(id(s, 1, joint[0]) as u8, 1.0)],
        (s, steps, bet) => vec![(id(s, usize::min(steps + 1, 3), bet) as u8, 1.0)],
    };
    let seen = move |x: usize, _: Joint, agent: usize| if agent == 0 { nothing(4) } else { signals[of(x).0].to_vec() };
    let rewards = move |x: usize, joint: Joint| {
        let own = match of(x) {
            (_, 3, 0) => safe,
            (_, 3, _) => (joint[1] == 0) as u8 as f64,
            _ => 0.0,
        };
        [own, (joint[1] == of(x).0) as u8 as f64]
    };
    let start: Vec<f64> = first.iter().copied().chain(std::iter::repeat_n(0.0, 12)).collect();
    let mut made = problem(game(14, [2, 2], 4, &start, moves, seen, rewards), 4, &[]);
    // Agent i is sure of the first state, and the other one believes what it did.
    made.families[0].prior.truncate(1);
    made.families[0].prior[0].1 = 1.0;
    made
}

/// The models of the other agent mix two beliefs, and both are wrong. In a tenth of all cases, and only behind the third action of agent i, they observe what
/// they hold impossible, and nobody knows what they do then: if it is their second action, agent i's third one is the best, else its first one. Before the
/// search looks at the third action it knows what the models do after the other observations. `two`: there are two of these, and different beliefs follow.
fn impossible(two: bool) -> Problem {
    // 0 and 1 are where the models are, and 3 to 6 what comes next there; 2 is where agent i is. Its actions lead to 7, to 8, and to 9 or 10.
    let moves = |x: usize, joint: Joint| match (x, joint[0]) {
        (0 | 1, _) => vec![(3 + x as u8, 0.5), (5 + x as u8, 0.5)],
        (2, 2) => vec![(9, 0.9), (10, 0.1)],
        (2, a) => vec![(7 + a as u8, 1.0)],
        _ => vec![(x as u8, 1.0)],
    };
    let seen = move |x: usize, _: Joint, agent: usize| {
        let sign = if agent == 0 { 0 } else if x == 10 { 2 } else { (two && matches!(x, 5 | 6 | 8)) as usize };
        (0..3).map(|o| (o == sign) as u8 as f64).collect()
    };
    let rewards = |x: usize, joint: Joint| {
        let own = if x < 7 { 0.0 } else { [[0.95, 0.98], [0.93, 0.99], [0.97, 0.97], [0.0, 0.96]][x - 7][joint[1]] };
        [own, (x == joint[1] || x == 3 + joint[1] || x == 5 + joint[1]) as u8 as f64]
    };
    let start: Vec<f64> = (0..11).map(|x| if x < 3 { [0.25, 0.25, 0.5][x] } else { 0.0 }).collect();
    let physics = game(11, [3, 2], 3, &start, moves, seen, rewards);
    let state = |k: usize| physics.initial()[k].0;
    let family = Family { prior: vec![(state(2), 1.0)], corners: vec![vec![(state(0), 1.0)], vec![(state(1), 1.0)]] };
    Problem { name: "made".into(), horizon: 2, families: vec![family], history: Vec::new(), unknown: 0.0, physics }
}

/// The second action of the other agent pays less by d. Agent i takes 3/4, or bets on the first one.
fn ties(d: f64) -> Problem {
    let rewards = move |_: usize, joint: Joint| [if joint[0] == 0 { 0.75 } else { (joint[1] == 0) as u8 as f64 }, if joint[1] == 0 { 1.0 } else { 1.0 - d }];
    problem(game(1, [2, 2], 1, &[1.0], |_, _| vec![(0, 1.0)], |_, _, _| vec![1.0], rewards), 1, &[])
}

/// The first action of the other agent pays it 1/2, and it wants that, or the opposite. Agent i sees what it did, and it was the first one: so it is one of those that
/// want it, and does so again. Agent i takes 3/4, or bets on that. With the models of the other half in the place of these, which are as many, the bet would be
/// lost (check 092).
fn other_half() -> Problem {
    let seen = |_: usize, joint: Joint, agent: usize| if agent == 0 && joint[1] == 1 { vec![0.0, 1.0] } else { vec![1.0, 0.0] };
    let rewards = |_: usize, joint: Joint| [if joint[0] == 0 { 0.75 } else { (joint[1] == 0) as u8 as f64 }, if joint[1] == 0 { 0.5 } else { 0.0 }];
    between("tiger+own+foe", game(1, [2, 2], 2, &[1.0], |_, _| vec![(0, 1.0)], seen, rewards), 2, &[(0, 0)])
}

pub const E: f64 = 1.0 / (1u64 << 47) as f64;
const HALF_E: f64 = 1.0 / (1u64 << 48) as f64;

/// Signals U, W, V, and one that says nothing.
pub static THREE: [[f64; 4]; 2] = [[0.5, 0.25, 0.25, 0.0], [0.125, 0.25, E / 2.0, 0.625 - E / 2.0]];

/// Rows of signals: the two informative ones say the opposite about the last two states, and hardly ever come in the first one.
fn signals() -> Problem {
    let rows = [[HALF_E, HALF_E, 1.0 - 2.0 * HALF_E], [0.75, 0.25, 0.0], [0.25, 0.75, 0.0]];
    let seen = move |s: usize, joint: Joint, agent: usize| if agent == 1 && joint[1] == 2 { rows[s].to_vec() } else { nothing(3) };
    // Two guesses, or 3/16 and a signal. Agent i takes 1/2, or bets on the third one.
    let own = |s: usize, b: usize| if b == 2 { 0.1875 } else { (s == b + 1) as u8 as f64 };
    let rewards = move |s: usize, joint: Joint| [if joint[0] == 0 { 0.5 } else { (joint[1] == 2) as u8 as f64 }, own(s, joint[1])];
    problem(game(3, [2, 3], 3, &[1.0 / 3.0; 3], |s, _| vec![(s as u8, 1.0)], seen, rewards), 2, &[])
}

/// Two beliefs whose difference is just too large in truth and just small enough as it is worked out (check 080).
#[test]
fn beliefs_at_the_edge() {
    let mut floor = Floor::new(&density::asked(&Args::parse(&[])));
    let a = 5.0001e-14;
    let (p, q) = (vec![(0, 0.5), (1, 0.5)], vec![(0, 0.5 + a), (1, 0.5 - a)]);
    assert_eq!(floor.model(p.clone(), 2), floor.model(p.clone(), 2));
    assert_ne!(floor.model(p, 2), floor.model(q, 2));
}

/// One move and then the last one. Agent i is in one of two states and never sees which, so it has to guess. Behind own action "a" the first guess pays 1/2 and
/// a little. Behind "b" it pays 1/2, and the second one pays a little more than that of "a".
fn just_the_largest() -> Problem {
    let rewards = |s: usize, joint: Joint| [[[0.0, 0.0], [0.0, 0.0], [1.0 + 4.8e-11, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0 + 1e-10]][s][joint[0]], (joint[1] == 0) as u8 as f64];
    let moves = |s: usize, joint: Joint| vec![((if s > 1 { s } else { 2 + 2 * joint[0] + s }) as u8, 1.0)];
    problem(game(6, [2, 2], 1, &[0.5, 0.5, 0.0, 0.0, 0.0, 0.0], moves, |_, _, _| vec![1.0], rewards), 2, &[])
}

/// One move and then the last one. Agent i is in one of two states and never sees which, so it has to guess: the first guess is worth a little more, and one
/// state is likelier by 4e-12. Its second action leads to where the first guess is right in this state, the first one to where it is wrong; but the first one
/// pays 4e-12 at once.
fn nearly_the_same_next() -> Problem {
    let rewards = |s: usize, joint: Joint| [[[4e-12, 0.0], [4e-12, 0.0], [1.0, -1.0], [-1.0, 1.0 - 4e-9]][s][joint[0]], (joint[1] == 0) as u8 as f64];
    let moves = |s: usize, joint: Joint| vec![(if s > 1 { s as u8 } else { 2 + (s == joint[0]) as u8 }, 1.0)];
    let mut made = problem(game(4, [2, 2], 1, &[0.5, 0.5, 0.0, 0.0], moves, |_, _, _| vec![1.0], rewards), 2, &[]);
    // The other agent holds both for equally likely.
    (made.families[0].prior[0].1, made.families[0].prior[1].1) = (0.5 + 2e-12, 0.5 - 2e-12);
    made
}

/// Own action "b" is the best one, by far less than `LOSS`. "a" may be returned, but "b" is not out (check 079, the fourth small test).
#[test]
fn the_best_own_action_is_never_out() {
    let mut out = Vec::new();
    for (name, made) in [("just the largest", just_the_largest as fn() -> Problem), ("nearly the same next", nearly_the_same_next)] {
        for form in FORMS {
            belief::reset();
            let args = Args::parse(&format!("--at-once --vectors 2 {form}").split_whitespace().map(str::to_string).collect::<Vec<_>>());
            let found = J::from(density::row(&made(), &args, 0).unwrap());
            println!("{name}, {form}: {}, {}, possible {}", found["end"], found["returned_action"], found["possible_actions"]);
            if found["proven"] != true || !found["possible_actions"].as_array().unwrap().contains(&J::from("b")) {
                out.push(format!("{name}, {form}"));
            }
        }
    }
    assert!(out.is_empty(), "{out:#?}");
}

#[test]
fn numbers_that_are_nearly_the_same() {
    let all = || {
        let mut wrong = Vec::new();
        let (d, unlikely) = (1.0 / (1u64 << 20) as f64, 1.0 / (1u64 << 40) as f64);
        // The three rewards in every order.
        for (k, best) in [([0, 1, 2], "c"), ([0, 2, 1], "b"), ([1, 0, 2], "c"), ([1, 2, 0], "b"), ([2, 0, 1], "a"), ([2, 1, 0], "a")] {
            let of = |rewards: [f64; 3]| k.map(|k| rewards[k]);
            let meant = if best == "c" { Some("rivals") } else { None };
            wrong.extend(check(&format!("rivals, what is seen has probability 2^-40, order {k:?}"), best, 5, meant, said(|| rivals(of([0.5, 0.0, 1.0]), unlikely), "")));
            wrong.extend(check(&format!("rivals, a loss of 2^-19, order {k:?}"), best, 5, None, said(|| rivals(of([1.0 - 2.0 * d, 1.0 - 3.0 * d, 1.0]), 1.0 / (1u64 << 16) as f64), "")));
        }
        // Signals U, V: after both the first state is the likelier one, in either order.
        static TWO: [[f64; 4]; 2] = [[0.5, 0.5, 0.0, 0.0], [0.125, E, 0.875 - E, 0.0]];
        wrong.extend(check("beliefs after two signals", "b", 5, None, said(|| beliefs(&[E, 1.0 - E], &TWO, 2, 0.625), "")));
        // Signals U, W, V: the same belief twice, but for its last digits.
        static TURNED: [[f64; 4]; 2] = [[0.25, 0.5, 0.25, 0.0], [0.25, 0.125, E / 2.0, 0.625 - E / 2.0]];
        for (name, signals) in [("one order", &THREE), ("the other order", &TURNED)] {
            let truth = guesses(&[E, 1.0 - E], signals, 3);
            assert_eq!(truth, 0.53125);
            wrong.extend(check(&format!("beliefs after three signals, {name}"), "b", 5, Some("beliefs"), said(|| beliefs(&[E, 1.0 - E], signals, 3, 0.4375), "")));
            wrong.extend(check(&format!("the same three steps ahead, {name}"), "b", 5, Some("beliefs"), said(|| beliefs_ahead(&[E, 1.0 - E], signals, 0.4375), "")));
        }
        for d in [6e-13, HALF_E * 32.0, 1e-14, f64::EPSILON / 2.0] {
            wrong.extend(check(&format!("a tie but for {d:e}"), "b", 0, Some("ties"), said(|| ties(d), "")));
        }
        wrong.extend(check("a tie", "a", 5, None, said(|| ties(0.0), "")));
        // The gap of the second aim is half of that of the first one.
        for d in [1e-10, 1.9e-9, 2.1e-9] {
            wrong.extend(check(&format!("a single model at the tolerance for ties, apart by {d:e}"), "a", 0, Some("singles"), said(|| ties(d), "--mean")));
        }
        wrong.extend(check("rows of signals", "b", 0, Some("signals"), said(signals, "")));
        wrong.extend(check("the other half of the models", "b", 5, None, said(other_half, "")));
        for two in [false, true] {
            wrong.extend(check(&format!("an observation that the models hold impossible, {two}"), "nothing", 0, Some("covers"), said(|| impossible(two), "")));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    };
    std::thread::Builder::new().stack_size(64 << 20).spawn(all).unwrap().join().unwrap();
}

/// How likely the other agent guesses the first state after so many signals, if this is the state.
fn guesses(first: &[f64], signals: &[[f64; 4]; 2], count: usize) -> f64 {
    let after = |list: Vec<(f64, f64, f64)>| list.into_iter().flat_map(|(p, x, y)| (0..4).filter(|&o| signals[0][o] > 0.0).map(move |o| (p * signals[0][o], x * signals[0][o], y * signals[1][o]))).collect::<Vec<_>>();
    (0..count).fold(vec![(1.0, first[0], first[1])], |list, _| after(list)).iter().filter(|x| x.1 > x.2).map(|x| x.0).sum()
}

/// A search that is stopped by its limit calls nothing proven and shows no action, wherever it is stopped.
#[test]
fn stopped_searches_show_nothing() {
    let all = || {
        let (mut stopped, mut called, mut showed, mut wrong) = (0, 0, 0, Vec::new());
        for seed in 0..6 {
            for form in FORMS {
                let decided = |limit: u64| {
                    belief::reset();
                    let made = problem_of("small", 2, 2, 1, seed).unwrap();
                    let args = Args::parse(&format!("--at-once --vectors 2 --limit {limit} {form}").split_whitespace().map(str::to_string).collect::<Vec<_>>());
                    J::from(density::row(&made, &args, 0).unwrap_or_else(|e| serde_json::Map::from_iter([("end".to_string(), J::from(e))])))
                };
                let whole = decided(u64::MAX - 1);
                assert_eq!(whole["proven"], true, "{whole}");
                let everything = whole["everything"].as_u64().unwrap();
                for part in 0..100 {
                    let found = decided(everything * part / 100);
                    let shown = ["returned_action", "possible_actions", "margin", "loss"].iter().any(|x| !found[*x].is_null());
                    let ended = found["end"] == "decision";
                    (stopped, called, showed) = (stopped + !ended as usize, called + (!ended && found["proven"] == true) as usize, showed + (!ended && shown) as usize);
                    if !ended && (shown || found["proven"] == true) || ended && (found["proven"] != true || found["returned_action"] != whole["returned_action"]) {
                        wrong.push(format!("seed {seed}, {form}, {part} percent of the work: proven {}, {}, {}", found["proven"], found["returned_action"], found["end"]));
                    }
                }
            }
        }
        println!("{stopped} searches stopped, {called} of them called proven, {showed} with an action or its margins");
        assert!(stopped > 500 && wrong.is_empty(), "{} rows, the first: {:?}", wrong.len(), wrong.first());
    };
    std::thread::Builder::new().stack_size(256 << 20).spawn(all).unwrap().join().unwrap();
}
