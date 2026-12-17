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

/// The text of port/golden/beliefs.py.
pub fn beliefs(out: &mut impl Write, name: &str, level: usize, seed: i64, steps: usize) -> io::Result<()> {
    use crate::belief::{self, Ctx, FilterState, Model};
    use std::rc::Rc;
    let physics = make_physics(name).map_err(io::Error::other)?;
    fn point_prior(physics: &Rc<dyn Physics>, agent: usize, level: usize) -> Rc<Model> {
        let frame = belief::frame(agent, level, physics);
        if level == 0 {
            return belief::model(&frame, None);
        }
        let other = point_prior(physics, 1 - agent, level - 1);
        let rows = physics.initial().iter().map(|&(s, p)| (s, other.clone(), p)).collect::<Vec<_>>();
        belief::model(&frame, Some(belief::from_rows(rows).expect("a prior")))
    }
    /// Every modeled agent of level 1 or more plays its first and its last action with probability 1/2 each.
    struct Golden(FilterState);
    impl Ctx for Golden {
        fn filter(&mut self) -> &mut FilterState {
            &mut self.0
        }
        fn policy(&mut self, m: &Rc<Model>) -> Result<Vec<(usize, f64)>, belief::Error> {
            let n = m.frame.physics.n_actions(m.frame.agent);
            Ok(vec![(0, 0.5), (n - 1, 0.5)])
        }
    }
    fn show(out: &mut impl Write, label: &str, b: &belief::Belief) -> io::Result<()> {
        let (order, d) = belief::canonical_and_digest(b);
        let mut place = vec![0; order.len()];
        for (position, &k) in order.iter().enumerate() {
            place[k] = position;
        }
        writeln!(out, "{label} atoms {} digest {d}", b.mass.len())?;
        let built: Vec<String> = place.iter().take(40).map(usize::to_string).collect();
        writeln!(out, "  built in the order {}", built.join(" "))?;
        for &k in order.iter().take(40) {
            let key = belief::atom_sort_key(b, k);
            let (_, m, w) = &b.mass[k];
            let nested = m.belief.as_ref().map_or("-".to_string(), |nb| belief::digest_of(nb).to_string());
            writeln!(out, "  {} {} {nested}", &key[..key.len().min(60)], float_hex(*w))?;
        }
        Ok(())
    }
    let filters: Vec<(String, Golden)> = vec![
        ("exact".into(), Golden(FilterState::exact(1_000_000))),
        ("N=4".into(), Golden(FilterState::compressed(4, 3, None))),
        ("N=64".into(), Golden(FilterState::compressed(64, 3, None))),
    ];
    for (label, mut rule) in filters {
        let mut rng = crate::rng::PyRandom::from_text(&format!("beliefs/{seed}"));
        let mut model = point_prior(&physics, 0, level);
        if label != "exact" {
            let b = rule.0.compress_belief(model.belief.clone().unwrap(), "initial");
            model = belief::model(&model.frame, Some(b));
        }
        show(out, &format!("{label} step 0"), model.belief.as_ref().unwrap())?;
        for step in 1..=steps {
            let b = model.belief.clone().unwrap();
            let (order, _) = belief::canonical_and_digest(&b);
            let weights: Vec<f64> = order.iter().map(|&k| b.mass[k].2).collect();
            let state = b.mass[order[rng.choices(&weights, 1)[0]]].0;
            let joint = [rng.choice(physics.n_actions(0)), rng.choice(physics.n_actions(1))];
            let law = physics.transition(state, joint);
            let following = if law.len() == 1 {
                law[0].to
            } else {
                let w: Vec<f64> = law.iter().map(|t| t.p).collect();
                law[rng.choices(&w, 1)[0]].to
            };
            if physics.terminal(following) {
                writeln!(out, "ended at step {step}")?;
                break;
            }
            let law = physics.observe(following, joint, 0);
            let observation = if law.len() == 1 {
                law[0].0
            } else {
                let w: Vec<f64> = law.iter().map(|&(_, p)| p).collect();
                law[rng.choices(&w, 1)[0]].0
            };
            let posterior = match belief::update(&mut rule, &model, joint[0], observation, Some(false)) {
                Ok(p) => p,
                Err(belief::Error::Unsupported(text)) => {
                    writeln!(out, "unsupported: {text}")?;
                    break;
                }
                Err(e) => return Err(io::Error::other(e.to_string())),
            };
            model = belief::model(&model.frame, Some(posterior.belief.clone()));
            writeln!(
                out,
                "action {} observation {} evidence {}",
                physics.action_name(0, joint[0]),
                physics.obs_value(observation).stable(false),
                float_hex(posterior.evidence)
            )?;
            show(out, &format!("{label} step {step}"), &posterior.belief)?;
        }
    }
    Ok(())
}
