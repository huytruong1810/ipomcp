//! Domains with several aims of the other agent (`aims.rs`).

use super::super::aims;
use super::super::density::{evenly, grid, mixture};
use super::*;
use std::collections::HashMap;

/// A mind that weighs its aims plans like one whose reward is their weighted sum: j's exact values in both domains, from every start.
#[test]
fn weights_on_aims_are_a_belief_over_them() {
    for (domain, horizon, first, second) in [
        ("uav-v1", 3, "post02x10", "post22x4"),
        ("uav-v4", 3, "rest5", "post11x8"),
        ("rc-cap4-v2", 5, "post0x10", "post7x30"),
        ("rc-cap7-v3", 5, "post20x10", "rest2"),
        ("pe-r2-v1", 4, "post1x3", "rest4"),
        ("pe-r5-v2", 4, "gain1", "fear1"),
        ("pe-r54-v1-exits", 6, "exit5x200", "exit2x200"),
        ("tiger-joint-v2", 3, "gain1", "fear1"),
    ] {
        for g in [0.0, 0.3, 0.5, 0.85, 1.0] {
            let weighted = |part: &str, w: f64| {
                let end = part.rfind(|c: char| !c.is_ascii_digit()).unwrap() + 1;
                format!("{}{}", &part[..end], w * part[end..].parse::<f64>().unwrap())
            };
            let apart = aims::physics(&format!("{domain}+own,{first}+own,{second}")).unwrap();
            let summed = aims::physics(&format!("{domain}+own,{},{}", weighted(first, g), weighted(second, 1.0 - g))).unwrap();
            let values = |physics: &Rc<dyn Physics>, belief: Vec<(u32, f64)>| {
                let random = belief::model(&belief::frame(0, 0, physics), None);
                let rows = belief::from_rows(belief.into_iter().filter(|x| x.1 > 0.0).map(|(s, p)| (s, random.clone(), p))).unwrap();
                let j = belief::model(&belief::frame(1, 1, physics), Some(rows));
                Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, usize::MAX).q_values(&j, horizon).unwrap().to_vec()
            };
            for (at, one) in apart.initial().iter().zip(summed.initial().iter()) {
                let with = |k: usize| apart.as_any().downcast_ref::<aims::Aims>().unwrap().with(at.0, k);
                let (x, y) = (values(&apart, vec![(with(0), g), (with(1), 1.0 - g)]), values(&summed, vec![(one.0, 1.0)]));
                assert_eq!(apart.state_value(at.0).to_json()[0], summed.state_value(one.0).to_json()[0]);
                assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-9 * y.abs().max(1.0)), "{domain}, {g}: {x:?} {y:?}");
            }
        }
    }
}

/// Where the runner may leave by any exit, every state is one of the domain with the runner set on the exit where it stands.
#[test]
fn any_exit() {
    for name in ["pe-r2-v1", "pe-r23-v2", "pe-r54-v1", "pe-r59-v2"] {
        let (any, one) = (aims::physics(&format!("{name}-exits")).unwrap(), aims::physics(name).unwrap());
        let numbers = |state: &V| state.to_json().as_array().unwrap().iter().map(|x| x.as_i64()).collect::<Vec<_>>();
        // The states of the domain, by the state here that they belong to: all exits but the one where the runner stands say the same.
        let mut same: HashMap<String, Vec<u32>> = HashMap::new();
        let (mut found, mut front) = (HashSet::new(), one.initial().iter().map(|x| x.0).collect::<Vec<_>>());
        while let Some(state) = front.pop() {
            if !found.insert(state) {
                continue;
            }
            let V::Seq(mut parts) = one.state_value(state) else { unreachable!() };
            parts[4] = V::Int(-1);
            same.entry(V::Seq(parts).stable(false)).or_default().push(state);
            if !one.terminal(state) {
                front.extend((0..16).flat_map(|k| one.transition(state, [k / 4, k % 4]).iter().map(|x| x.to).collect::<Vec<_>>()));
            }
        }
        let (mut found, mut front, mut left) = (HashSet::new(), any.initial().iter().map(|x| x.0).collect::<Vec<_>>(), HashSet::new());
        while let Some(state) = front.pop() {
            if !found.insert(state) || any.terminal(state) {
                continue;
            }
            for joint in (0..16).map(|k| [k / 4, k % 4]) {
                let next = any.transition(state, joint)[0];
                let value = any.state_value(next.to);
                let theirs = &same[&value.stable(false)];
                assert_eq!(any.terminal(next.to), theirs.iter().any(|&x| one.terminal(x)), "{name}: {value:?}");
                // Seen, or away: where the game ends for all exits alike the runner has lost, else it stands at the one that it was set on.
                let caught = theirs.iter().all(|&x| one.terminal(x)) && theirs.len() == one.initial().len();
                let pays = if !any.terminal(next.to) { [-1.0; 2] } else if caught { [100.0, -100.0] } else { [-100.0, 100.0] };
                let start = numbers(&any.state_value(state))[2].is_none() && any.state_value(state).stable(false).contains("null");
                assert_eq!(next.r, if start { [0.0; 2] } else { pays }, "{name}: {value:?}");
                if next.r[1] > 0.0 {
                    left.insert(numbers(&value)[0].unwrap());
                }
                assert!([0, 1].iter().all(|&k| any.observe(next.to, joint, k).iter().all(|o| any.all_observations(k).contains(&o.0))));
                front.push(next.to);
            }
        }
        assert_eq!(left.len(), one.initial().len(), "{name}: every exit is used: {left:?}");
    }
}

/// What a domain pays falls into three parts, and nobody is paid twice.
#[test]
fn parts_of_the_reward() {
    for domain in ["tiger-joint-v1", "tiger-joint-v2", "tiger-joint-v3", "tiger-joint-v4", "uav-v1", "rc-cap4-v1", "pe-r2-v1", "wumpus3-v1"] {
        let [own, parts, gain, fear, cost] = ["own", "gain,fear,cost", "gain2", "fear", "cost3"].map(|x| aims::physics(&format!("{domain}+{x}")).unwrap());
        // Each numbers its states as they are met, so all are asked in the same order.
        let starts = [&own, &parts, &gain, &fear, &cost].map(|x| x.initial().iter().map(|x| x.0).collect::<Vec<_>>());
        assert!(starts.iter().all(|x| *x == starts[0]));
        let (mut found, mut front) = (HashSet::new(), starts[0].clone());
        let mut kinds = [0; 3];
        while let Some(state) = front.pop() {
            if found.len() > 3000 || !found.insert(state) || own.terminal(state) {
                continue;
            }
            for a in 0..own.n_actions(0) {
                for b in 0..own.n_actions(1) {
                    let [own_law, parts, gain, fear, cost] = [&own, &parts, &gain, &fear, &cost].map(|x| x.transition(state, [a, b]));
                    for (k, next) in own_law.iter().enumerate() {
                        assert_eq!(next.r, parts[k].r);
                        let of = [gain[k].r[1] / 2.0, fear[k].r[1], cost[k].r[1] / 3.0];
                        assert!(of.iter().filter(|&&x| x != 0.0).count() <= 1 && of.iter().sum::<f64>() == next.r[1], "{domain}: {of:?} {next:?}");
                        (0..3).for_each(|k| kinds[k] += (of[k] != 0.0) as usize);
                        front.push(next.to);
                    }
                }
            }
        }
        // The target of the UAV game is paid nothing but its loss.
        assert_eq!(kinds.map(|n| n > 0), if domain.starts_with("uav") { [false, true, false] } else { [true; 3] }, "{domain}");
        for x in [&gain, &fear, &cost, &parts] {
            assert!(x.reward_bounds(1).0 <= x.reward_bounds(1).1 && x.reward_bounds(0) == own.reward_bounds(0));
        }
    }
}

/// A place pays for every step that ends there while the game goes on, an exit pays when j leaves by it, and every step to another place costs `rest`.
/// Where j stands is read here from the text of a state.
#[test]
fn places_pay_where_a_step_ends() {
    for (domain, aim, at, place, pay) in [
        ("uav-v1", "post02x10", 1, "[0, 2]", 10.0),
        ("uav-v4", "rest5", 1, "", -5.0),
        ("rc-cap4-v2", "post7x30", 1, "7", 30.0),
        ("rc-cap4-v1", "rest2", 1, "", -2.0),
        ("pe-r54-v1-exits", "exit5x200", 0, "5", 200.0),
        ("pe-r54-v1-exits", "exit2x300", 0, "2", 300.0),
    ] {
        let [own, with] = ["own", aim].map(|x| aims::physics(&format!("{domain}+{x}")).unwrap());
        let stands = |state: u32| own.state_value(state).to_json()[0][at].to_string().replace(',', ", ");
        let (mut found, mut front) = (HashSet::new(), own.initial().iter().map(|x| x.0).collect::<Vec<_>>());
        assert_eq!(front, with.initial().iter().map(|x| x.0).collect::<Vec<_>>());
        // Steps that come to the place, that leave it, and that are paid.
        let mut seen = [0; 3];
        while let Some(state) = front.pop() {
            if found.len() > 3000 || !found.insert(state) || own.terminal(state) {
                continue;
            }
            for (a, b) in (0..own.n_actions(0)).flat_map(|a| (0..own.n_actions(1)).map(move |b| (a, b))) {
                let (law, paid) = (own.transition(state, [a, b]), with.transition(state, [a, b]));
                for (next, paid) in law.iter().zip(paid.iter()) {
                    let (before, after) = (stands(state), stands(next.to));
                    let pays = match &aim[..4] {
                        "post" => after == place && !own.terminal(next.to),
                        "exit" => after == place && next.r[1] > 0.0,
                        _ => after != before,
                    };
                    assert_eq!((paid.to, paid.r), (next.to, [next.r[0], if pays { pay } else { 0.0 }]), "{domain}+{aim}: from {before} to {after}");
                    seen = [seen[0] + (before != after && after == place) as usize, seen[1] + (before != after && before == place) as usize, seen[2] + pays as usize];
                    front.push(next.to);
                }
            }
        }
        assert!(seen[2] > 0 && (place.is_empty() || seen[0] > 0), "{domain}+{aim}: {seen:?}");
        assert!(!aim.starts_with("post") || seen[1] > 0, "{domain}+{aim}: nobody leaves the place");
    }
}

/// Places that lie evenly are places in the simplex, two neighbours between two corners have one distance, and the middle of all is the middle.
#[test]
fn even_places() {
    let mut rng = PyRandom::from_text("even");
    for k in 2..6 {
        let places = evenly(&mut rng, k, 500);
        assert!(places.iter().all(|x| x.len() == k && x.iter().all(|&p| p >= 0.0) && (x.iter().sum::<f64>() - 1.0).abs() < 1e-12));
        assert!((0..k).all(|c| (places.iter().map(|x| x[c]).sum::<f64>() / 500.0 - 1.0 / k as f64).abs() < 0.01), "{k} corners");
        if k == 2 {
            assert!(places.windows(2).all(|x| (x[1][0] - x[0][0] - 1.0 / 500.0).abs() < 1e-12));
        }
    }
    // The grids of Pynadath and Marsella (2007): 6, 66 and 5,151 weights on three aims.
    assert_eq!([2, 10, 100].map(|steps| grid(3, steps).len()), [6, 66, 5151]);
    assert!(grid(4, 5).iter().all(|x| x.len() == 4 && x.iter().all(|&p| p >= 0.0) && (x.iter().sum::<f64>() - 1.0).abs() < 1e-12));
    assert_eq!(mixture(&[vec![(0, 1.0)], vec![(1, 1.0)]], &[0.25, 0.75]), vec![(0, 0.25), (1, 0.75)]);
}
