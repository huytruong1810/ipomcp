//! `ipomcp dump ...`: the texts of port/golden/*.py, written by the port.

use std::collections::VecDeque;
use std::io::{self, Write};

use rustc_hash::FxHashMap;

use crate::num::float_hex;
use crate::physics::{make_physics, Physics};

/// The text of port/golden/domain.py.
pub fn domain(out: &mut impl Write, name: &str, limit: usize) -> io::Result<()> {
    let physics = make_physics(name).map_err(io::Error::other)?;
    let p: &dyn Physics = &*physics;
    writeln!(out, "domain {name}")?;
    for agent in 0..2 {
        let who = ["i", "j"][agent];
        let actions: Vec<&str> = (0..p.n_actions(agent)).map(|a| p.action_name(agent, a)).collect();
        writeln!(out, "actions {who} {}", actions.join(" "))?;
        let observations: Vec<String> = p.all_observations(agent).iter().map(|&o| p.obs_value(o).stable(false)).collect();
        writeln!(out, "observations {who} {}", observations.join(" "))?;
        let (lo, hi) = p.reward_bounds(agent);
        writeln!(out, "reward_bounds {who} {} {}", float_hex(lo), float_hex(hi))?;
    }
    for (who, level) in [("i", 1), ("j", 0), ("j", 1), ("j", 2)] {
        let (loose, compact) = p.identity();
        writeln!(out, "frame_loose \"{who}\", {level}, {loose}")?;
        writeln!(out, "frame_compact \"{who}\",{level},{compact}")?;
    }
    let mut index: FxHashMap<u32, usize> = FxHashMap::default();
    let mut queue = VecDeque::new();
    let mut number = |state: u32, out: &mut dyn Write, queue: &mut VecDeque<u32>| -> io::Result<usize> {
        if let Some(&k) = index.get(&state) {
            return Ok(k);
        }
        let k = index.len();
        index.insert(state, k);
        queue.push_back(state);
        let text = p.state_text(state);
        writeln!(out, "state {k} {} {} key {}", p.terminal(state) as u8, text.1, text.0)?;
        Ok(k)
    };
    let mut initial = Vec::new();
    for &(state, prob) in p.initial().iter() {
        initial.push(format!("{}:{}", number(state, out, &mut queue)?, float_hex(prob)));
    }
    writeln!(out, "initial {}", initial.join(" "))?;
    let law = |l: &[(u32, f64)]| l.iter().map(|&(o, prob)| format!("{}:{}", p.obs_value(o).stable(false), float_hex(prob))).collect::<Vec<_>>().join(" ");
    let mut expanded = 0;
    while expanded < limit {
        let Some(state) = queue.pop_front() else { break };
        if p.terminal(state) {
            continue;
        }
        expanded += 1;
        let from = number(state, out, &mut queue)?;
        for a in 0..p.n_actions(0) {
            for b in 0..p.n_actions(1) {
                for t in p.transition(state, [a, b]).iter() {
                    let k = number(t.to, out, &mut queue)?;
                    writeln!(
                        out,
                        "step {from} {} {} {k} {} {} {} | {} | {}",
                        p.action_name(0, a),
                        p.action_name(1, b),
                        float_hex(t.p),
                        float_hex(t.r[0]),
                        float_hex(t.r[1]),
                        law(&p.observe(t.to, [a, b], 0)),
                        law(&p.observe(t.to, [a, b], 1))
                    )?;
                }
            }
        }
    }
    writeln!(out, "states {} expanded {expanded}", index.len())
}
