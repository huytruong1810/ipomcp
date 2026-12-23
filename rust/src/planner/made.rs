//! Made problems for programs under development: the list of beliefs that such a program may not touch, and the maker of problem files.
//! Nothing here reads a clock.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use rustc_hash::FxHashSet;
use serde_json::{json, Map, Value as J};

use super::variants;
use crate::belief::{self, Error, Model};
use crate::exact::{build, Exact, REFERENCE_BRANCHES};
use crate::rng::PyRandom;
use crate::run::{Args, GAMMA};

/// The beliefs of the study, the gates and the timing histories, by digest: no program under development may touch them.
pub struct Known(Option<FxHashSet<String>>);

impl Known {
    /// `--known LIST`. The flag may not be left out; `--known none` is for a finished program.
    pub fn read(args: &Args) -> Result<Known, String> {
        match args.get("known") {
            None => Err("--known LIST is required: the beliefs that may not be used (--known none: all may)".into()),
            Some("none") => Ok(Known(None)),
            Some(path) => Known::load(Path::new(path)),
        }
    }

    /// Lines of domain, level, horizon, digest, sources, separated by tabs, without a header.
    pub fn load(path: &Path) -> Result<Known, String> {
        let path = path.display();
        let text = std::fs::read_to_string(path.to_string()).map_err(|e| format!("{path}: {e}"))?;
        let mut digests = FxHashSet::default();
        for line in text.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            let [_, level, horizon, digest, _] = fields[..] else { return Err(format!("{path}: not five fields: {line:?}")) };
            if level.parse::<usize>().is_err() || horizon.parse::<usize>().is_err() || !is_digest(digest) {
                return Err(format!("{path}: a line of another form: {line:?}"));
            }
            digests.insert(digest.to_string());
        }
        if digests.is_empty() {
            return Err(format!("{path}: an empty list"));
        }
        Ok(Known(Some(digests)))
    }

    /// An error if the belief is in the list, whatever its level and horizon.
    pub fn refuse(&self, digest: &str) -> Result<(), String> {
        if !is_digest(digest) {
            return Err(format!("no digest: {digest:?}"));
        }
        match &self.0 {
            Some(digests) if digests.contains(digest) => Err(format!("KNOWN: a belief of the study, a gate or a timing history: {digest}")),
            _ => Ok(()),
        }
    }

    /// How many beliefs the check covers, for the row; none if it was switched off.
    pub fn size(&self) -> J {
        self.0.as_ref().map_or(J::Null, |digests| J::from(digests.len()))
    }
}

fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A history of `steps` steps against an exactly solved j, drawn as `reference` draws it (`exact::history`); none if the episode ends in it or j
/// sees something that its model of i excludes.
pub fn history(bank: &mut Exact, mut other: Rc<Model>, steps: usize, seed: i64) -> Result<Option<Vec<(usize, u32)>>, Error> {
    let physics = bank.physics.clone();
    let mut world = PyRandom::from_text(&format!("reachable/{seed}"));
    let mut script = PyRandom::from_text(&format!("reachable/script/{seed}"));
    // Nothing is drawn where only one thing can happen.
    let draw = |rng: &mut PyRandom, weights: Vec<f64>| if weights.len() == 1 { 0 } else { rng.choices(&weights, 1)[0] };
    let initial = physics.initial();
    let weights: Vec<f64> = initial.iter().map(|x| x.1).collect();
    let mut state = initial[world.choices(&weights, 1)[0]].0;
    let mut out = Vec::new();
    for _ in 0..steps {
        let mut law: Vec<(usize, f64)> = match other.frame.level {
            0 => (0..physics.n_actions(1)).map(|a| (a, 1.0)).collect(),
            _ => belief::action_distribution(bank, &other)?.to_vec(),
        };
        law.sort_by_key(|x| physics.action_name(1, x.0));
        let weights: Vec<f64> = law.iter().map(|x| x.1).collect();
        let b = law[world.choices(&weights, 1)[0]].0;
        let safe: Vec<usize> = (0..physics.n_actions(0)).filter(|&a| !physics.transition(state, [a, b]).iter().any(|t| physics.terminal(t.to))).collect();
        if safe.is_empty() {
            return Ok(None);
        }
        let joint = [safe[script.choice(safe.len())], b];
        let next = physics.transition(state, joint);
        state = next[draw(&mut world, next.iter().map(|t| t.p).collect())].to;
        if physics.terminal(state) {
            return Ok(None);
        }
        let own = physics.observe(state, joint, 0);
        out.push((joint[0], own[draw(&mut world, own.iter().map(|x| x.1).collect())].0));
        let private = physics.observe(state, joint, 1);
        let private = private[draw(&mut world, private.iter().map(|x| x.1).collect())].0;
        if other.frame.level > 0 {
            other = match belief::advance(bank, &other, b, private, Some(false)) {
                Ok(next) => next,
                // i acted against j's model of it, from level 3 on: `reference` has no row for such a seed either.
                Err(Error::Unsupported(_)) => return Ok(None),
                Err(e) => return Err(e),
            };
        }
    }
    Ok(Some(out))
}

/// `ipomcp search --make --domain NAME --level L --horizon H --steps N --seed FIRST --tries T --want W --known LIST --folder DIR`: tries the seeds
/// in order and writes the first W different beliefs that are not in the list. A belief is looked up before i's problem at it is solved.
/// `--no-values`: i's problem is not solved and the file has no field `q`; a decision on it cannot be scored. For histories beyond the exact solver.
pub fn main(args: &Args) -> Result<(), String> {
    let known = Known::read(args)?;
    let name = args.get("domain").ok_or("--domain is required")?;
    let folder = PathBuf::from(args.get("folder").ok_or("--folder is required")?);
    let number = |key: &str| if args.has(key) { Ok(args.int(key, 0)) } else { Err(format!("--{key} is required")) };
    let (level, horizon, steps) = (number("level")? as usize, number("horizon")? as usize, number("steps")? as usize);
    let (first, tries, want) = (number("seed")?, number("tries")?, number("want")? as usize);
    let physics = variants::physics(name)?;
    let mut bank = Exact::new(physics.clone(), horizon, GAMMA, REFERENCE_BRANCHES, 200_000);
    let start = build(&physics, level);
    let other = start.belief.as_ref().unwrap().mass[0].1.clone();
    let (mut met, mut written, mut listed, mut ended) = (FxHashSet::default(), 0, 0, 0);
    for seed in first..first + tries {
        if written == want {
            break;
        }
        let failed = |e: Error| format!("{name} level {level} horizon {horizon} seed {seed}: {e}");
        let Some(taken) = history(&mut bank, other.clone(), steps, seed).map_err(failed)? else {
            ended += 1;
            continue;
        };
        let agent = match taken.iter().try_fold(start.clone(), |m, &(a, o)| belief::advance(&mut bank, &m, a, o, Some(false))) {
            Err(Error::Unsupported(_)) => {
                ended += 1;
                continue;
            }
            agent => agent.map_err(failed)?,
        };
        let b = agent.belief.clone().unwrap();
        let digest = belief::digest_of(&b).to_string();
        if !met.insert(digest.clone()) {
            continue;
        }
        if known.refuse(&digest).is_err() {
            listed += 1;
            continue;
        }
        let history: Vec<J> = taken.iter().map(|&(a, o)| json!([physics.action_name(0, a), physics.obs_value(o).to_json()])).collect();
        let mut row = json!({"domain": name, "level": level, "horizon": horizon, "seed": seed, "steps": steps, "history": history});
        if !args.has("no-values") {
            let q = bank.q_values(&agent, horizon).map_err(failed)?;
            row["q"] = q.iter().enumerate().map(|(a, &x)| (physics.action_name(0, a).to_string(), J::from(x))).collect::<Map<String, J>>().into();
        }
        (row["support"], row["digest"]) = (J::from(b.mass.len()), J::from(digest));
        let path = folder.join(format!("m_{name}_l{level}_h{horizon}_s{steps}_{seed}.json"));
        std::fs::write(&path, format!("{row}\n")).map_err(|e| format!("{}: {e}", path.display()))?;
        written += 1;
    }
    println!("{name} level {level} horizon {horizon} steps {steps}: {written} written, {listed} listed and left out, {ended} seeds without a history");
    Ok(())
}
