//! The games as tables in whole numbers. Every probability is a fraction with a common denominator; doubles are made from the fractions, rounded once.
//! The rules of the three games come from the paper's own program (commit 1c44295, `../rust`, unchanged). The test games of annex 2 are written here.

use std::rc::Rc;

use ipomcp::domains::{PursuitEvasion, Tiger, Uav};
use ipomcp::physics::{Physics, Tables, make_physics};
use rustc_hash::FxHashMap;

use crate::fault::fault;
use crate::whole::{gcd, lcm};

/// Numerator and denominator.
pub type Frac = (u64, u64);

/// One thing that can follow a state and a pair of actions (agent 0, j).
pub struct Event {
    pub to: u32,
    pub p: Frac,
    /// The rewards of both agents, in units of 1 / `Rules::unit`.
    pub pay: [i64; 2],
    pub ended: bool,
    /// What each agent may observe, with its probabilities.
    pub see: [Vec<(u32, Frac)>; 2],
}

/// The rules of a game.
pub trait Rules {
    /// The number of actions of both agents.
    fn actions(&self) -> [usize; 2];
    fn step(&self, state: u32, joint: [usize; 2]) -> Vec<Event>;
    /// Rewards are whole multiples of 1 / unit.
    fn unit(&self) -> i64 {
        1
    }
    /// What j knows of a state at the start: states with the same number look the same to it.
    fn known(&self, _state: u32) -> u32 {
        0
    }
}

/// One outcome in the tables. `num` is over `Game::turn`; `see` are ranges in `Game::sees`.
pub struct Out {
    pub to: u32,
    pub ended: bool,
    pub num: u64,
    pub pay: [i64; 2],
    pub see: [(u32, u32); 2],
}

/// A class of observations with its probability over `Game::sight`. Observations of an agent after the same own action whose probabilities are
/// proportional to each other in all states and for all actions of the other agent change its belief in the same way. They are one class.
#[derive(Clone, Copy)]
pub struct See {
    pub class: u16,
    pub num: u64,
}

pub struct Game {
    pub actions: [usize; 2],
    pub unit: i64,
    pub turn: u64,
    pub sight: [u64; 2],
    /// The number that each state has in the rules.
    pub raw: Vec<u32>,
    number: FxHashMap<u32, u32>,
    outs: Vec<Out>,
    at: Vec<(u32, u32)>,
    sees: Vec<See>,
    /// By agent and own action: the class of each observation.
    classes: [Vec<FxHashMap<u32, u16>>; 2],
}

/// The probabilities of one observation in all places where it can occur, divided by the first of them.
fn shape(places: &[((u32, u32, usize), Frac)]) -> Vec<((u32, u32, usize), Frac)> {
    let mut places = places.to_vec();
    places.sort_unstable();
    let (n0, d0) = places[0].1;
    for (_, (n, d)) in places.iter_mut() {
        let (top, low) = (*n * d0, *d * n0);
        let g = gcd(top, low);
        (*n, *d) = (top / g, low / g);
    }
    places
}

impl Game {
    /// All states that can be reached from the start states.
    pub fn new(rules: &dyn Rules, start: &[u32]) -> Game {
        let actions = rules.actions();
        let (mut raw, mut number) = (Vec::new(), FxHashMap::default());
        let mut enter = |state: u32, raw: &mut Vec<u32>| *number.entry(state).or_insert_with(|| { raw.push(state); raw.len() as u32 - 1 });
        for &s in start {
            enter(s, &mut raw);
        }
        let mut events: Vec<Vec<Event>> = Vec::new();
        let mut next = 0;
        while next < raw.len() {
            for a in 0..actions[0] {
                for b in 0..actions[1] {
                    let mut all = rules.step(raw[next], [a, b]);
                    for e in all.iter_mut() {
                        e.to = if e.ended { u32::MAX } else { enter(e.to, &mut raw) };
                    }
                    adds_up(all.iter().map(|e| e.p));
                    events.push(all);
                }
            }
            next += 1;
        }
        let joint = |k: usize| [k / actions[1] % actions[0], k % actions[1]];
        // the classes of observations
        let mut classes: [Vec<FxHashMap<u32, u16>>; 2] = [vec![FxHashMap::default(); actions[0]], vec![FxHashMap::default(); actions[1]]];
        for x in 0..2 {
            for own in 0..actions[x] {
                let mut order: Vec<u32> = Vec::new();
                let mut places: FxHashMap<u32, Vec<((u32, u32, usize), Frac)>> = FxHashMap::default();
                for (k, all) in events.iter().enumerate().filter(|(k, _)| joint(*k)[x] == own) {
                    for e in all.iter().filter(|e| !e.ended) {
                        for &(o, p) in &e.see[x] {
                            places.entry(o).or_insert_with(|| { order.push(o); Vec::new() }).push((((k / (actions[0] * actions[1])) as u32, e.to, joint(k)[1 - x]), p));
                        }
                    }
                }
                let mut shapes: Vec<Vec<((u32, u32, usize), Frac)>> = Vec::new();
                for o in order {
                    let s = shape(&places[&o]);
                    let class = shapes.iter().position(|t| *t == s).unwrap_or_else(|| { shapes.push(s); shapes.len() - 1 });
                    classes[x][own].insert(o, class as u16);
                }
            }
        }
        // common denominators, then the tables
        let seen = |e: &Event, x: usize, own: usize| -> Vec<(u16, Frac)> {
            let mut out: Vec<(u16, Frac)> = Vec::new();
            for &(o, (n, d)) in &e.see[x] {
                let class = classes[x][own][&o];
                match out.iter_mut().find(|c| c.0 == class) {
                    Some((_, p)) => {
                        let low = lcm(p.1, d);
                        let top = p.0 * (low / p.1) + n * (low / d);
                        *p = (top / gcd(top, low), low / gcd(top, low));
                    }
                    None => out.push((class, (n, d))),
                }
            }
            adds_up(out.iter().map(|c| c.1));
            out
        };
        let (mut turn, mut sight) = (1, [1, 1]);
        for (k, all) in events.iter().enumerate() {
            for e in all {
                turn = lcm(turn, e.p.1);
                for x in 0..2 {
                    if !e.ended {
                        seen(e, x, joint(k)[x]).iter().for_each(|c| sight[x] = lcm(sight[x], c.1.1));
                    }
                }
            }
        }
        let (mut outs, mut at, mut sees) = (Vec::new(), Vec::new(), Vec::new());
        for (k, all) in events.iter().enumerate() {
            let from = outs.len() as u32;
            for e in all {
                let see = [0, 1].map(|x| {
                    let first = sees.len() as u32;
                    if !e.ended {
                        sees.extend(seen(e, x, joint(k)[x]).into_iter().map(|(class, (n, d))| See { class, num: n * (sight[x] / d) }));
                    }
                    (first, sees.len() as u32)
                });
                outs.push(Out { to: e.to, ended: e.ended, num: e.p.0 * (turn / e.p.1), pay: e.pay, see });
            }
            at.push((from, outs.len() as u32));
        }
        Game { actions, unit: rules.unit(), turn, sight, raw, number, outs, at, sees, classes }
    }

    pub fn outs(&self, state: u32, joint: [usize; 2]) -> &[Out] {
        let (from, to) = self.at[(state as usize * self.actions[0] + joint[0]) * self.actions[1] + joint[1]];
        &self.outs[from as usize..to as usize]
    }

    pub fn sees(&self, range: (u32, u32)) -> &[See] {
        &self.sees[range.0 as usize..range.1 as usize]
    }

    /// The class of an observation of agent x after its own action.
    pub fn class(&self, x: usize, own: usize, observation: u32) -> Option<u16> {
        self.classes[x][own].get(&observation).copied()
    }

    /// The number of a state in the tables.
    pub fn state(&self, raw: u32) -> u32 {
        self.number[&raw]
    }
}

fn adds_up(parts: impl Iterator<Item = Frac>) {
    let (mut top, mut low) = (0, 1);
    for (n, d) in parts {
        let both = lcm(low, d);
        top = top * (both / low) + n * (both / d);
        low = both;
    }
    assert_eq!(top, low, "probabilities that do not add up to 1");
}

/// The fraction with the smallest denominator that the double stands for.
fn fraction(p: f64) -> Frac {
    for d in 1..=2400 {
        let n = (p * d as f64).round();
        if n > 0.0 && (p - n / d as f64).abs() <= 4.0 * f64::EPSILON * p {
            return (n as u64, d);
        }
    }
    panic!("no small fraction for {p}");
}

fn whole(x: f64) -> i64 {
    assert_eq!(x, x.round(), "a reward that is no whole number");
    x as i64
}

// ---------------------------------------------------------------- the three games

/// One of the three games of annex 1, with the rules of the paper's program.
pub struct Domain {
    pub physics: Rc<dyn Physics>,
}

impl Domain {
    pub fn tiger() -> Domain {
        Domain { physics: make_physics("tiger-joint").unwrap() }
    }

    pub fn uav() -> Domain {
        Domain { physics: make_physics("uav").unwrap() }
    }

    /// The rules are the same for all pairs of start cells; the states name the cells.
    pub fn pursuit() -> Domain {
        Domain { physics: make_physics("pe-r2-c26").unwrap() }
    }

    fn tables<D: ipomcp::domains::Native + 'static>(&self) -> Option<&Tables<D>> {
        self.physics.as_any().downcast_ref::<Tables<D>>()
    }

    /// 0 or 1: the tiger is behind the left or the right door.
    pub fn tiger_state(&self, right: u8) -> u32 {
        self.tables::<Tiger>().unwrap().state_id(right)
    }

    pub fn uav_state(&self, uav: (i64, i64), target: (i64, i64)) -> u32 {
        self.tables::<Uav>().unwrap().state_id((uav, target))
    }

    /// Both look north. Where they look plays no part in what follows, since after a step an agent looks in the direction of its action; so all states of a game that goes on are written in this way.
    pub fn pursuit_state(&self, chaser: i64, runner: i64, goal: i64) -> u32 {
        self.tables::<PursuitEvasion>().unwrap().state_id((runner, chaser, 0, 0, goal))
    }

    pub fn tables_pursuit(&self) -> &Tables<PursuitEvasion> {
        self.tables().unwrap()
    }

    fn law(&self, to: u32, joint: [usize; 2], agent: usize) -> Vec<(u32, Frac)> {
        self.physics.observe(to, joint, agent).iter().map(|&(o, p)| (o, fraction(p))).collect()
    }
}

impl Rules for Domain {
    fn actions(&self) -> [usize; 2] {
        [0, 1].map(|x| self.physics.n_actions(x))
    }

    fn step(&self, state: u32, joint: [usize; 2]) -> Vec<Event> {
        let pursuit = self.tables::<PursuitEvasion>();
        let uav = self.tables::<Uav>();
        let tiger = self.tables::<Tiger>();
        let mut out = Vec::new();
        for t in self.physics.transition(state, joint).iter() {
            let (mut to, mut p, mut pay, mut ended) = (t.to, fraction(t.p), t.r.map(whole), self.physics.terminal(t.to));
            if fault("the tiger stays when a door is opened") && tiger.is_some() {
                if t.to != state {
                    continue;
                }
                p = (1, 1);
            }
            if let (true, Some(u)) = (fault("the UAV catches the target before it moves"), uav) {
                let (moved, old) = (u.state(to).0, u.state(state).1);
                if moved == old {
                    (to, pay, ended) = (u.state_id((moved, old)), [50, -50], true);
                }
            }
            if let Some(q) = pursuit {
                let (mut r, c, dr, mut dc, goal) = q.state(to);
                if fault("the runner moves although it is caught") && c == q.state(state).0 {
                    r = ipomcp::domains::grid_move(q.state(state).0, joint[1], 8, 8, &ipomcp::domains::PE_BLOCKED);
                }
                if fault("the chaser looks where it looked before") {
                    dc = 0;
                }
                let new = q.state_id((r, c, dr, dc, goal));
                if new != to {
                    let caught = r == c || q.native.sees(c, dc, r);
                    (to, ended) = (new, self.physics.terminal(new));
                    pay = if caught { [100, -100] } else if r == goal { [-100, 100] } else { [-1, -1] };
                }
            }
            let mut see = if ended { [vec![], vec![]] } else { [0, 1].map(|x| self.law(to, joint, x)) };
            if fault("the growl tells where the tiger was") && tiger.is_some() {
                see = [0, 1].map(|x| self.law(state, joint, x));
            }
            if fault("the creak tells nothing") && tiger.is_some() {
                for x in (0..2).filter(|&x| joint[x] == 0) {
                    let all = self.physics.all_observations(x);          // growls GL, GR, each with the creaks CL, CR, S
                    let right = to == self.tiger_state(1);
                    see[x] = (0..6).map(|k| (all[k], if (k >= 3) == right { (17, 60) } else { (3, 60) })).collect();
                }
            }
            if let Some(q) = pursuit {
                let (r, c, _, _, goal) = q.state(to);
                if fault("the end of the game is not noticed") && ended {
                    (see, ended) = ([0, 1].map(|x| self.law(to, joint, x)), false);
                }
                to = q.state_id((r, c, 0, 0, goal));
            }
            out.push(Event { to, p, pay, ended, see });
        }
        out
    }

    fn known(&self, state: u32) -> u32 {
        self.tables::<PursuitEvasion>().map_or(0, |q| q.state(state).4 as u32)
    }
}

// ---------------------------------------------------------------- the test games of annex 2, section 7

/// A game without chance in which each agent sees the other's action and the state is a pair of bits. `rule(state, joint)` gives the next state and the rewards in units of 1 / unit.
pub struct Small {
    pub actions: [usize; 2],
    pub unit: i64,
    pub rule: fn(u32, [usize; 2]) -> (u32, [i64; 2]),
}

impl Rules for Small {
    fn actions(&self) -> [usize; 2] {
        self.actions
    }
    fn unit(&self) -> i64 {
        self.unit
    }
    fn step(&self, state: u32, joint: [usize; 2]) -> Vec<Event> {
        let (to, pay) = (self.rule)(state, joint);
        vec![Event { to, p: (1, 1), pay, ended: false, see: [vec![(joint[1] as u32, (1, 1))], vec![(joint[0] as u32, (1, 1))]] }]
    }
}

/// Game 1: agent 0 gets 1 if the two actions are the same, j if they differ, and each 1/4 more if its own is a.
pub const MATCH: Small = Small { actions: [2, 2], unit: 4, rule: |s, a| (s, [4 * (a[0] == a[1]) as i64 + (a[0] == 0) as i64, 4 * (a[0] != a[1]) as i64 + (a[1] == 0) as i64]) };

/// Game 2: agent 0 has a, b and c and gets 1 if the two actions are the same. j gets 1/2 for a; for b it gets 1, but -1 if agent 0 takes c.
pub const TIES: Small = Small { actions: [3, 2], unit: 2, rule: |s, a| (s, [2 * (a[0] == a[1]) as i64, if a[1] == 0 { 1 } else if a[0] == 2 { -2 } else { 2 }]) };

/// Game 3: the state holds the purses, bit 0 for agent 0 and bit 1 for j. "save" (0) pays nothing and fills the own purse, "spend" (1) pays 3 from a full one and 1 from an empty one, and empties it.
/// Agent 0 gets 1 more if the two actions are the same, j if they differ.
pub const PURSE: Small = Small {
    actions: [2, 2],
    unit: 1,
    rule: |s, a| {
        let own = |x: usize| if a[x] == 0 { 0 } else if s >> x & 1 == 1 { 3 } else { 1 };
        ((a[0] == 0) as u32 | ((a[1] == 0) as u32) << 1, [own(0) + (a[0] == a[1]) as i64, own(1) + (a[0] != a[1]) as i64])
    },
};
