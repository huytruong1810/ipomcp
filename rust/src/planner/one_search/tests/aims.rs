//! Domains with several aims of the other agent (`aims.rs`).

use super::super::aims;
use super::super::density::{evenly, grid, mixture};
use super::*;

/// A mind that weighs its aims plans like one whose reward is their weighted sum: j's exact values in both domains, from every start.
#[test]
fn weights_on_aims_are_a_belief_over_them() {
    for (domain, horizon, first, second) in [
        ("uav-v1", 3, "post02x10", "post22x4"),
        ("uav-v4", 3, "rest5", "post11x8"),
        ("rc-cap4-v2", 5, "post0x10", "post7x30"),
        ("rc-cap7-v3", 5, "post20x10", "rest2"),
        ("pe-r2-v1", 4, "post1x3", "rest4"),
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
