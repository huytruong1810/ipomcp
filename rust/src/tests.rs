//! Tests of what the clock of a decision covers: what a cold start empties and what it keeps, what IPF + RTS encodes and hashes, where the
//! clocks are read, and that no row depends on any of it. The counters are filled by lines of the sources that only the test build has.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use serde_json::{Map, Value as J};

use crate::belief::{self, Belief, Model};
use crate::domains::Joint;
use crate::exact::{self, Exact};
use crate::physics::{make_physics, Law, Physics, Trans};
use crate::pyval::V;
use crate::rts::{self, Rts};
use crate::run::{seconds_of, Args, Problem, GAMMA};

// ---------------------------------------------------------------- what the sources report

#[derive(Default)]
struct Seen {
    /// Per belief object (its address and its content): how often its atoms were encoded and sorted for the order alone, and for the digest.
    encoded: HashMap<(usize, u32), [usize; 2]>,
    /// Per content: how often it was hashed, and how often its digest went into a text.
    hashed: HashMap<u32, usize>,
    read: HashMap<u32, usize>,
    /// Per content: the level of the agent who holds the belief.
    level: HashMap<u32, usize>,
    events: Vec<&'static str>,
    /// The draws by kind, and how often IPF + RTS summed the probabilities of sampled observations.
    draws: HashMap<&'static str, usize>,
    laws: usize,
    /// By outcome of a transition (its address) and agent: how often it was asked whether the observation has more than one possible value, and
    /// how often the law was looked up for that.
    asked: HashMap<(usize, usize), [usize; 2]>,
    /// The rows of the particle updates that hold an updated model of the other agent; and for each such update (the model before it, the
    /// action, the observation) the addresses of the models that the rows hold.
    rows: usize,
    nested: HashMap<(u32, usize, u32), HashSet<usize>>,
    /// How often a row of the bounds' tables was asked for.
    bounds: usize,
}

thread_local! {
    static SEEN: RefCell<Seen> = RefCell::default();
    static KEEP_LAWS: Cell<bool> = const { Cell::new(false) };
}

/// The atoms of a belief are encoded and sorted: by `canonical_order`, or (`whole`) by `canonical_and_digest`, which hashes them too.
pub fn encoded(b: &Belief, whole: bool) {
    SEEN.with_borrow_mut(|seen| {
        seen.encoded.entry((b as *const Belief as usize, b.cid)).or_default()[whole as usize] += 1;
        seen.level.insert(b.cid, b.mass[0].1.frame.level + 1);
    });
    if whole {
        hashed(b);
    }
}

pub fn hashed(b: &Belief) {
    SEEN.with_borrow_mut(|seen| *seen.hashed.entry(b.cid).or_default() += 1);
}

pub fn digest_read(b: &Belief) {
    SEEN.with_borrow_mut(|seen| *seen.read.entry(b.cid).or_default() += 1);
}

pub fn event(name: &'static str) {
    SEEN.with_borrow_mut(|seen| seen.events.push(name));
}

pub fn drawn(kind: &'static str) {
    SEEN.with_borrow_mut(|seen| *seen.draws.entry(kind).or_default() += 1);
}

pub fn draws(kind: &str) -> usize {
    SEEN.with_borrow(|seen| seen.draws.get(kind).copied().unwrap_or(0))
}

/// The probabilities of these observations are about to be summed.
pub fn weighed(sampled: &[u32]) {
    assert!(!sampled.is_empty(), "a law that nobody reads");
    SEEN.with_borrow_mut(|seen| seen.laws += 1);
}

/// Whether AGENT's observation after this outcome has more than one possible value is asked, and its law is looked up for that (`looked_up`) or not.
pub fn asked(outcome: &Trans, agent: usize, looked_up: bool) {
    SEEN.with_borrow_mut(|seen| {
        let times = seen.asked.entry((outcome as *const Trans as usize, agent)).or_default();
        times[0] += 1;
        times[1] += looked_up as usize;
    });
}

/// A row of a particle update holds this model, the one after the nested update KEY.
pub fn nested(key: (u32, usize, u32), model: &Rc<Model>) {
    SEEN.with_borrow_mut(|seen| {
        seen.rows += 1;
        seen.nested.entry(key).or_default().insert(Rc::as_ptr(model) as usize);
    });
}

/// The rows, the nested updates behind them, and the model objects that the rows held.
pub fn nested_models() -> (usize, usize, usize) {
    SEEN.with_borrow(|seen| (seen.rows, seen.nested.len(), seen.nested.values().map(HashSet::len).sum()))
}

/// A row of the bounds' tables is asked for, stored already or not.
pub fn row_asked() {
    SEEN.with_borrow_mut(|seen| seen.bounds += 1);
}

pub fn rows_asked() -> usize {
    SEEN.with_borrow(|seen| seen.bounds)
}

/// Asked by `forget_laws`: whether this thread keeps the model's tables, as the program did before.
pub fn laws_kept() -> bool {
    event("laws forgotten");
    KEEP_LAWS.get()
}

pub fn start_counting() {
    SEEN.with_borrow_mut(|seen| *seen = Seen::default());
}

fn events() -> Vec<&'static str> {
    SEEN.with_borrow_mut(|seen| std::mem::take(&mut seen.events))
}

// ---------------------------------------------------------------- made problems

/// Problems that belong to no study: the level, or the seed and its history, is used nowhere else.
pub const MADE: [(&str, usize, usize, i64, usize); 7] = [
    ("uav", 2, 3, 993000, 5),
    ("uav", 3, 2, 970201, 2),
    ("wumpus3", 2, 2, 993201, 3),
    ("rc-cap4", 3, 2, 970001, 2),
    ("pe-r2-c35", 3, 2, 970001, 2),
    ("tiger-joint", 4, 2, 970001, 2),
    ("tiger-joint", 4, 2, 970207, 0),
];

fn words(text: &str) -> Args {
    Args::parse(&text.split_whitespace().map(str::to_string).collect::<Vec<_>>())
}

pub fn made((domain, level, horizon, seed, steps): (&str, usize, usize, i64, usize)) -> Map<String, J> {
    belief::reset();
    let flags = format!("--domain {domain} --level {level} --horizon {horizon} --seed {seed} --steps {steps}");
    let row = exact::reference_command(&words(&flags)).unwrap_or_else(|e| panic!("{flags}: {e}"));
    assert!(!row.contains_key("ended"), "{flags}");
    row
}

/// A problem without a history and without a solution.
fn unsolved(domain: &str, level: usize, horizon: usize) -> Map<String, J> {
    let text = format!(r#"{{"domain":"{domain}","level":{level},"horizon":{horizon},"seed":0,"steps":0,"history":[],"digest":"made for a test"}}"#);
    serde_json::from_str(&text).unwrap()
}

/// The row of one decision, without its CPU times; its keys are in the row's order.
fn row_of(problem: &Map<String, J>, flags: &str) -> String {
    belief::reset();
    let problem = Problem::from_json(problem.clone()).unwrap();
    let args = words(flags);
    let row = match args.get("planner").unwrap() {
        "intmcp" => crate::run::decide_intmcp(&problem, &args),
        planner => crate::decide::decide(problem, planner, &args),
    };
    let mut row = row.unwrap_or_else(|e| panic!("{flags}: {e}"));
    for (key, value) in row.iter_mut() {
        if key.ends_with("cpu_seconds") {
            *value = J::from("a time");
        }
    }
    serde_json::to_string(&row).unwrap()
}

/// i's model for IPF + RTS after the problem's history; `None` if the filter loses the belief on the way.
pub fn replayed(problem: &Map<String, J>, samples: usize, particles: usize) -> Option<(Rts, Rc<Model>)> {
    belief::reset();
    let problem = Problem::from_json(problem.clone()).unwrap();
    let mut rts = Rts::new(problem.physics.clone(), problem.horizon, samples, particles, 5, 200_000);
    let mut model = rts::build(&rts, &problem.physics, problem.level).unwrap();
    for &(action, observation) in &problem.history {
        model = rts.update(&model, action, observation, Some(false)).ok()?;
    }
    Some((rts, model))
}

/// i's model with its exact belief after the problem's history.
fn exact_model(problem: &Map<String, J>) -> Rc<Model> {
    belief::reset();
    let problem = Problem::from_json(problem.clone()).unwrap();
    let mut bank = Exact::new(problem.physics.clone(), problem.horizon, GAMMA, exact::REFERENCE_BRANCHES, 200_000);
    let mut model = exact::build(&problem.physics, problem.level);
    for &(action, observation) in &problem.history {
        let posterior = belief::update(&mut bank, &model, action, observation, Some(false)).unwrap();
        model = belief::model(&model.frame, Some(posterior.belief));
    }
    model
}

/// A belief and every belief nested in it, each once.
fn with_nested(b: &Rc<Belief>, out: &mut Vec<Rc<Belief>>) {
    if out.iter().any(|x| Rc::ptr_eq(x, b)) {
        return;
    }
    out.push(b.clone());
    for (_, m, _) in &b.mass {
        if let Some(nested) = &m.belief {
            with_nested(nested, out);
        }
    }
}

// ---------------------------------------------------------------- change 1: the order without a hash

#[test]
fn the_order_and_the_digest_are_those_of_one_pass() {
    let mut compared = 0;
    let mut check = |b: &Belief| {
        belief::forget_digests();
        let (order, digest) = belief::canonical_and_digest(b);
        belief::forget_digests();
        assert_eq!(belief::canonical_order(b), order);
        assert!(!belief::has_digest(b), "the order alone stores no digest");
        assert_eq!(belief::digest_in_order(b, &order), digest);
        assert!(belief::has_digest(b));
        // Stored now: the order is not looked at.
        assert_eq!(belief::digest_in_order(b, &[]), digest);
        assert_eq!(belief::digest_of(b), digest);
        compared += 1;
    };
    for problem in MADE.map(made) {
        // i's exact belief, and those of the particle filter where it keeps the belief.
        let mut models = vec![exact_model(&problem)];
        models.extend([64, 512].into_iter().filter_map(|particles| replayed(&problem, 4, particles)).map(|(_, model)| model));
        for model in models {
            let mut beliefs = Vec::new();
            with_nested(model.belief.as_ref().unwrap(), &mut beliefs);
            for b in &beliefs {
                check(b);
                // The same atoms, listed backwards, and with every atom twice: equal texts keep the order of the list.
                let backwards: Vec<_> = b.mass.iter().rev().cloned().collect();
                check(&Belief { mass: backwards.clone(), cid: u32::MAX - 1 });
                let twice: Vec<_> = b.mass.iter().cloned().chain(backwards).collect();
                check(&Belief { mass: twice, cid: u32::MAX - 2 });
            }
        }
    }
    println!("{compared} beliefs compared");
    assert!(compared > 100);
}

/// Runs `values` from a cold start and checks the counts: every object encoded at most once, every content hashed at most once, no order of
/// a level-1 belief, and no digest that nobody reads.
fn encoded_once(name: &str, rts: &mut Rts, model: &Rc<Model>) -> usize {
    rts.forget();
    start_counting();
    // The counts hold for a decision that loses a belief as well.
    let name = &if rts.values(model).is_ok() { name.to_string() } else { format!("{name} (lost)") };
    SEEN.with_borrow(|seen| {
        for ((_, content), [order, whole]) in &seen.encoded {
            assert!(order + whole == 1, "{name}: one object encoded {} times", order + whole);
            assert_eq!(*whole == 1, seen.level[content] == 1, "{name}: level {}", seen.level[content]);
        }
        assert!(seen.hashed.values().all(|&n| n == 1), "{name}: a content hashed twice");
        for content in seen.hashed.keys() {
            assert!(seen.read.get(content).is_some_and(|&n| n > 0), "{name}: a digest that nobody reads, level {}", seen.level[content]);
        }
        let mut contents: Vec<u32> = seen.encoded.keys().map(|k| k.1).collect();
        contents.sort_unstable();
        contents.dedup();
        let by_level = |l: usize| seen.encoded.keys().filter(|k| seen.level[&k.1] == l).count();
        println!(
            "{name}: objects encoded at level 1, 2, 3, 4: {}, {}, {}, {}; contents {}; hashed {}; digests read {}",
            by_level(1), by_level(2), by_level(3), by_level(4), contents.len(), seen.hashed.len(), seen.read.values().sum::<usize>()
        );
        seen.encoded.len()
    })
}

#[test]
fn a_cold_decision_encodes_and_hashes_each_belief_once() {
    for (case, problem) in MADE.iter().zip(MADE.map(made)) {
        let mut decisions = 0;
        for (samples, particles) in [(1, 16), (8, 16), (16, 64), (4, 512)] {
            let Some((mut rts, model)) = replayed(&problem, samples, particles) else { continue };
            encoded_once(&format!("{case:?}, K = {samples}, N = {particles}"), &mut rts, &model);
            decisions += 1;
        }
        assert!(decisions > 0, "{case:?}: every filter lost the belief");
    }
}

/// i at level 3 on tiger, with a belief that no history gives: two models of j at level 2, of unequal weights.
fn tiger_level_3(samples: usize, particles: usize, horizon: usize) -> (Rts, Rc<Model>) {
    belief::reset();
    let physics = make_physics("tiger-joint").unwrap();
    let mut rts = Rts::new(physics.clone(), horizon, samples, particles, 5, 200_000);
    let i = rts::build(&rts, &physics, 3).unwrap();
    let first = i.belief.as_ref().unwrap().mass.clone();
    let j = first[0].1.clone();
    assert_eq!(j.frame.level, 2);
    let listen = physics.action_index(1, "L").unwrap_or(0);
    let mut later = Vec::new();
    for &o in physics.all_observations(1).iter() {
        if let Ok(updated) = rts.update(&j, listen, o, Some(false)) {
            later.push(updated);
        }
    }
    assert!(later.len() >= 2);
    let states: Vec<u32> = first.iter().map(|a| a.0).collect();
    let rows = later.iter().enumerate().map(|(k, m)| (states[k % states.len()], m.clone(), 0.13 + 0.29 * k as f64));
    let b = belief::from_rows(rows).unwrap();
    (rts, belief::model(&i.frame, Some(b)))
}

#[test]
fn level_3_encodes_the_beliefs_of_level_2_once() {
    for (samples, particles, horizon) in [(1, 16, 3), (4, 16, 3), (8, 32, 2)] {
        let (mut rts, model) = tiger_level_3(samples, particles, horizon);
        let objects = encoded_once(&format!("tiger, level 3, H = {horizon}, K = {samples}, N = {particles}"), &mut rts, &model);
        assert!(objects > 10);
    }
}

// ---------------------------------------------------------------- change 3: a clock that cannot be read

#[test]
fn a_sampled_observation_has_the_probability_of_the_whole_law() {
    let mut compared = 0;
    for problem in MADE.map(made) {
        let Some((mut rts, model)) = replayed(&problem, 8, 64) else { continue };
        let (physics, me) = (model.frame.physics.clone(), model.frame.agent);
        let all = physics.all_observations(me);
        for action in 0..physics.n_actions(me) {
            // The policies of the other agent's models are asked for first, as `expected_rewards` does.
            let Ok(whole) = rts.observation_law(&model, action, &all) else { continue };
            assert!(whole.len() == all.len() && whole.values().sum::<f64>() < 1.0 + 1e-9);
            for (k, &o) in all.iter().enumerate().filter(|(_, o)| whole[o] > 0.0).take(20) {
                let pair = [o, all[(k + 1) % all.len()]];
                for sampled in [&pair[..1], &pair[..]] {
                    let law = rts.observation_law(&model, action, sampled).unwrap();
                    assert!(law.keys().all(|o| sampled.contains(o)));
                    assert_eq!(law[&o].to_bits(), whole[&o].to_bits());
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 100, "{compared}");
}

/// Tiger never ends, and each agent always has several possible observations: every sampled step takes one number for the other agent's.
#[test]
fn of_the_other_agents_observation_only_the_number_is_drawn() {
    let problem = made(("tiger-joint", 4, 2, 970001, 2));
    for (samples, particles) in [(8, 16), (3, 64)] {
        let (mut rts, model) = replayed(&problem, samples, particles).unwrap();
        start_counting();
        rts.values(&model).unwrap();
        let laws = SEEN.with_borrow(|seen| seen.laws);
        assert!(laws > 0);
        assert_eq!(draws("a number alone"), samples * laws);
    }
}

/// However often the question is asked, the law behind it is looked up once at most: not at all if the replay of the history asked before the count began.
fn looked_up_once(name: &str) {
    let (questions, laws, looked_up) = SEEN.with_borrow(|seen| (seen.asked.values().map(|times| times[0]).sum::<usize>(), seen.asked.len(), seen.asked.values().map(|times| times[1]).sum::<usize>()));
    println!("{name}: {questions} questions on {laws} laws, {looked_up} looked up, {} numbers alone", draws("a number alone"));
    assert!(SEEN.with_borrow(|seen| seen.asked.values().all(|times| times[1] <= 1)), "{name}: a law looked up twice");
    assert!(questions > laws + laws / 2, "{name}: {questions} questions, {laws} laws");
}

#[test]
fn a_law_that_only_says_whether_a_number_is_drawn_is_looked_up_once() {
    let (mut rts, model) = replayed(&made(("tiger-joint", 4, 2, 970001, 2)), 64, 16).unwrap();
    start_counting();
    rts.values(&model).unwrap();
    looked_up_once("IPF + RTS");
    for problem in [("uav", 2, 3, 993000, 5), ("wumpus3", 2, 2, 993201, 3), ("rc-cap4", 3, 2, 970001, 2)].map(made) {
        start_counting();
        row_of(&problem, INTMCP);
        looked_up_once(&format!("I-NTMCP on {}", problem["domain"]));
    }
}

/// The note beside an outcome says what the law says, for each agent, at the first question and later, and also after a cold start, which empties the notes with the tables.
#[test]
fn the_note_beside_an_outcome_is_what_the_law_says() {
    let mut said = [[0; 2]; 2];
    for (case, problem) in MADE.iter().zip(MADE.map(made)) {
        let physics = Problem::from_json(problem).unwrap().physics;
        physics.initial();
        for round in 0..2 {
            // The states that are met on the way are looked at too.
            let mut next = 0;
            while next < physics.states_known().min(300) as u32 {
                let s = next;
                next += 1;
                for joint in (0..physics.n_actions(0)).flat_map(|a| (0..physics.n_actions(1)).map(move |b| [a, b])) {
                    for t in physics.transition(s, joint).iter() {
                        // First one agent, then both: a note of one must not stand for the other.
                        for agent in [round, 1 - round, round] {
                            let several = physics.observe(t.to, joint, agent).len() > 1;
                            start_counting();
                            assert_eq!(t.several(&*physics, joint, agent), several, "{case:?}, state {s}, {joint:?}, agent {agent}");
                            said[agent][several as usize] += 1;
                        }
                    }
                }
            }
            // The notes go with the tables: the first question after a cold start looks the law up.
            physics.forget_laws();
            start_counting();
            let law = physics.transition(0, [0, 0]);
            law[0].several(&*physics, [0, 0], 0);
            law[0].several(&*physics, [0, 0], 0);
            assert_eq!(SEEN.with_borrow(|seen| seen.asked.values().copied().collect::<Vec<_>>()), [[2, 1]], "{case:?}");
        }
    }
    println!("{said:?}");
    assert!(said.iter().flatten().all(|&n| n > 100), "{said:?}");
    assert_eq!(std::mem::size_of::<Trans>(), 32, "the note fits beside the state's number");
}

/// The first domain's tables with other observations: one possible value for i, two for j. In the five domains the agents never differ in this.
struct Lopsided(Rc<dyn Physics>);

impl Physics for Lopsided {
    fn name(&self) -> &str { self.0.name() }
    fn n_actions(&self, agent: usize) -> usize { self.0.n_actions(agent) }
    fn action_name(&self, agent: usize, action: usize) -> &'static str { self.0.action_name(agent, action) }
    fn initial(&self) -> Law { self.0.initial() }
    fn transition(&self, state: u32, joint: Joint) -> Rc<[Trans]> { self.0.transition(state, joint) }
    fn observe(&self, _: u32, _: Joint, agent: usize) -> Law { if agent == 0 { [(0, 1.0)].into() } else { [(0, 0.5), (1, 0.5)].into() } }
    fn terminal(&self, state: u32) -> bool { self.0.terminal(state) }
    fn reward_bounds(&self, agent: usize) -> (f64, f64) { self.0.reward_bounds(agent) }
    fn all_observations(&self, agent: usize) -> Rc<[u32]> { self.0.all_observations(agent) }
    fn obs_value(&self, obs: u32) -> V { self.0.obs_value(obs) }
    fn obs_id(&self, value: &V) -> u32 { self.0.obs_id(value) }
    fn state_text(&self, state: u32) -> Rc<(String, String)> { self.0.state_text(state) }
    fn state_value(&self, state: u32) -> V { self.0.state_value(state) }
    fn identity(&self) -> &(String, String) { self.0.identity() }
    fn as_any(&self) -> &dyn Any { self.0.as_any() }
    fn states_known(&self) -> usize { self.0.states_known() }
    fn forget_laws(&self) { self.0.forget_laws() }
    fn laws_stored(&self) -> [usize; 3] { self.0.laws_stored() }
}

#[test]
fn the_note_of_one_agent_does_not_stand_for_the_other() {
    let physics = Lopsided(make_physics(MADE[0].0).unwrap());
    let state = physics.initial()[0].0;
    for order in [[0, 1, 0, 1], [1, 0, 1, 0]] {
        physics.forget_laws();
        let law = physics.transition(state, [0, 0]);
        for agent in order {
            assert_eq!(law[0].several(&physics, [0, 0], agent), agent == 1, "{order:?}");
        }
    }
}

#[test]
fn a_single_draw_builds_no_list() {
    for problem in MADE.map(made) {
        if let Some((mut rts, model)) = replayed(&problem, 8, 16) {
            start_counting();
            let _ = rts.values(&model);
            assert!(draws("a list") > 0);
            assert_eq!(draws("a list for one draw"), 0);
        }
        let authors = "--intmcp-model authors --intmcp-rollouts published";
        for more in ["", authors] {
            if more.is_empty() || problem["domain"].as_str().unwrap().starts_with("pe-") {
                start_counting();
                row_of(&problem, &format!("{INTMCP} {more}"));
                assert_eq!(draws("a list for one draw"), 0, "{more}");
            }
        }
    }
}

#[test]
fn a_clock_is_read() {
    assert!(seconds_of(libc::CLOCK_PROCESS_CPUTIME_ID) > 0.0);
    assert!(seconds_of(libc::CLOCK_THREAD_CPUTIME_ID) > 0.0);
}

#[test]
#[should_panic(expected = "clock 9999 cannot be read")]
fn a_clock_that_cannot_be_read_ends_the_program() {
    seconds_of(9999);
}

// ---------------------------------------------------------------- change 4: the model's tables

/// Everything that the numbers of the tables stand for: the states' texts and end flags, the observations, the prior, and every law.
fn tables(physics: &dyn Physics, states: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in 0..states as u32 {
        out.push(format!("state {s} {} {}", physics.state_value(s).stable(true), physics.terminal(s)));
        out.push(format!("text {s} {:?}", physics.state_text(s)));
        for a in 0..physics.n_actions(0) {
            for b in 0..physics.n_actions(1) {
                let law = physics.transition(s, [a, b]);
                out.push(format!("law {s} {a} {b} {:?}", law.iter().map(|t| (t.to, t.p.to_bits(), t.r.map(f64::to_bits))).collect::<Vec<_>>()));
                for t in law.iter() {
                    for agent in 0..2 {
                        let seen = physics.observe(t.to, [a, b], agent);
                        let seen: Vec<_> = seen.iter().map(|&(o, p)| (o, physics.obs_value(o).stable(true), p.to_bits())).collect();
                        out.push(format!("seen {} {a} {b} {agent} {seen:?}", t.to));
                    }
                }
            }
        }
    }
    out.push(format!("prior {:?}", physics.initial()));
    for agent in 0..2 {
        out.push(format!("observations {:?}", physics.all_observations(agent)));
    }
    out
}

#[test]
fn a_cold_start_empties_the_tables_and_keeps_the_numbers() {
    for (case, problem) in MADE.iter().zip(MADE.map(made)) {
        let (mut rts, model) = [16, 64, 512].into_iter().find_map(|particles| replayed(&problem, 4, particles)).unwrap();
        let physics = model.frame.physics.clone();
        let _ = rts.values(&model);
        // A few hundred states are enough where the model has many.
        let known = physics.states_known().min(300);
        let before = tables(&*physics, known);
        let states = physics.states_known();
        let stored = physics.laws_stored();
        assert!(stored.iter().all(|&n| n > 0), "{case:?}: {stored:?}");
        physics.forget_laws();
        assert_eq!(physics.laws_stored(), [0, 0, 0], "{case:?}");
        assert_eq!(physics.states_known(), states, "{case:?}");
        assert!(tables(&*physics, known) == before, "{case:?}: a law or a number changed");
        assert_eq!(physics.states_known(), states, "{case:?}: a state was numbered again");
        // The bank's own cold start does the same, and so does the exact solver's.
        rts.forget();
        assert_eq!(physics.laws_stored(), [0, 0, 0], "{case:?}");
        let mut bank = Exact::new(physics.clone(), 2, GAMMA, exact::REFERENCE_BRANCHES, 200_000);
        bank.q_values(&exact::build(&physics, 2), 2).unwrap();
        assert!(physics.laws_stored()[0] > 0);
        bank.forget();
        assert_eq!(physics.laws_stored(), [0, 0, 0], "{case:?}");
        println!("{case:?}: {states} states; stored before: transitions, observation laws, texts {stored:?}");
    }
}

const IBDS: &str = "--planner mcts --profile certified --planner-cache 200000 --seed 5 --budget 25000 --modeled 70000";
/// So few simulations for the models that a level stays unresolved and is charged; on tiger the decision is then made again.
const UNRESOLVED: &str = "--planner mcts --profile certified --planner-cache 200000 --seed 5 --budget 200 --particles 16 --modeled";
const RTS: &str = "--planner rts --rts-published --particle-filter sampled --seed 5 --budget 8";
const INTMCP: &str = "--planner intmcp --intmcp-variant rejection --seed 5 --budget 64";

#[test]
fn no_row_depends_on_the_tables() {
    let usual = ["0", "16"].map(|n| format!("{IBDS} --particles {n}")).into_iter().chain(["16", "512"].map(|n| format!("{RTS} --particles {n}")));
    let usual: Vec<String> = usual.collect();
    let mut cases: Vec<(String, Map<String, J>, Vec<String>)> =
        MADE.iter().map(|case| (format!("{case:?}"), made(*case), usual.clone())).collect();
    cases.push(("tiger, level 4, H = 3".into(), unsolved("tiger-joint", 4, 3), vec![format!("{UNRESOLVED} 4")]));
    cases.push(("uav, level 3, H = 3".into(), unsolved("uav", 3, 3), vec![format!("{UNRESOLVED} 10")]));
    let mut repeated = 0;
    for (case, problem, flags) in &cases {
        let mut decided = [0; 2];
        for flags in flags {
            let cold = format!("{flags} --cold");
            KEEP_LAWS.set(true);
            let kept = row_of(problem, &cold);
            KEEP_LAWS.set(false);
            start_counting();
            let emptied = row_of(problem, &cold);
            assert_eq!(kept, emptied, "{case} {cold}");
            // A cold start of I-BDS empties the tables once, also when the decision is made again; that of IPF + RTS twice, since the bank of
            // its exact level-1 solver has a cold start of its own. A belief lost in the replay leaves no decision to start.
            let forgotten = events().iter().filter(|e| **e == "laws forgotten").count();
            let lost = emptied.contains("\"failed_in\":\"updates\"");
            assert_eq!(forgotten, if lost { 0 } else { 1 + flags.starts_with(RTS) as usize }, "{case} {cold}");
            decided[flags.starts_with(RTS) as usize] += !lost as usize;
            let warm = row_of(problem, flags);
            assert!(!events().contains(&"laws forgotten"), "{case} {flags}");
            if !flags.starts_with(RTS) {
                let searches = |row: &str| serde_json::from_str::<J>(row).unwrap()["searches"]["decision"]["root"].as_array().map_or(0, Vec::len);
                if searches(&emptied) > 1 {
                    repeated += 1;
                    println!("{case} {cold}: the decision was made {} times", searches(&emptied));
                }
                assert_eq!(searches(&emptied), searches(&warm));
            }
        }
        assert!(decided[0] > 0 && (decided[1] > 0 || flags.len() == 1), "{case}: {decided:?} decisions");
        start_counting();
        row_of(problem, INTMCP);
        assert!(!events().contains(&"laws forgotten"), "I-NTMCP empties nothing");
    }
    assert!(repeated > 0, "no case with a repeated decision");
}

#[test]
fn the_exact_solver_starts_from_empty_tables() {
    for &(domain, level, horizon, seed, steps) in &MADE {
        let flags = format!("--domain {domain} --level {level} --horizon {horizon} --seed {seed} --steps {steps}");
        let row = |flags: &str| {
            belief::reset();
            let mut row = exact::reference_command(&words(flags)).unwrap();
            row.insert("reference_cpu_seconds".into(), J::from("a time"));
            serde_json::to_string(&row).unwrap()
        };
        let cold = format!("{flags} --cold");
        KEEP_LAWS.set(true);
        let kept = row(&cold);
        KEEP_LAWS.set(false);
        start_counting();
        let emptied = row(&cold);
        // The clock is read right after the cold start and once more at the end.
        assert_eq!(events(), ["laws forgotten", "clock", "clock"]);
        assert_eq!(kept, emptied, "{cold}");
        let warm = row(&flags);
        assert_eq!(events(), ["clock", "clock"]);
        assert_eq!(warm.trim_end_matches('}'), emptied.trim_end_matches(",\"cold\":true}"), "{flags}");
    }
}

// ---------------------------------------------------------------- where the clocks are read

#[test]
fn the_clocks_are_read_around_the_timed_phase_only() {
    // A decision without a history: I-NTMCP's one search is the timed one, and its first particles are built before the clock.
    let problem = made(("tiger-joint", 4, 2, 970207, 0));
    start_counting();
    row_of(&problem, INTMCP);
    assert_eq!(events(), ["clock", "first particles", "clock", "clock", "clock"]);
    // With a history: one search per step more, and only the last is the row's.
    let problem = made(("tiger-joint", 4, 2, 970001, 2));
    start_counting();
    row_of(&problem, INTMCP);
    assert_eq!(events(), ["clock", "first particles", "clock", "clock", "clock", "clock", "clock", "clock", "clock"]);
    for flags in [format!("{IBDS} --particles 16 --cold"), format!("{RTS} --particles 16 --cold")] {
        start_counting();
        row_of(&problem, &flags);
        let mut seen = events();
        seen.dedup_by(|a, b| *a == "laws forgotten" && a == b);
        seen.retain(|e| *e != "searches taken");
        assert_eq!(seen, ["clock", "laws forgotten", "clock", "clock"], "{flags}");
    }
}

/// Where our planner loses its belief, the clock is read first and the row is filled in afterwards.
#[test]
fn a_lost_belief_stops_the_clock_first() {
    let mut lost = [0; 2];
    for problem in MADE.map(made).into_iter().chain([unsolved("wumpus3", 3, 2)]) {
        for (seed, particles) in (0..4).flat_map(|seed| [1, 2, 4].map(|n| (seed, n))) {
            start_counting();
            let flags = "--planner mcts --profile certified --planner-cache 200000 --budget 300 --modeled 40 --cold";
            let row = row_of(&problem, &format!("{flags} --seed {seed} --particles {particles}"));
            if let Some(phase) = ["updates", "decision"].iter().position(|p| row.contains(&format!("\"failed_in\":\"{p}\""))) {
                assert!(events().ends_with(&["clock", "searches taken"]));
                lost[phase] += 1;
            }
        }
    }
    assert!(lost.iter().all(|&n| n > 0), "{lost:?} losses in the updates and in the decision");
}
