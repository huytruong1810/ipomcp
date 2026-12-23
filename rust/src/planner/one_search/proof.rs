//! `--proof FILE`: the proof of one decision, for a second program that checks it.
//!
//! The file holds no computed number. It says what the search has chosen: the models of both agents whose best actions it uses, the
//! histories that it opened in them, and the action of the lower policy at each. The checker works out every value from the physics alone. The
//! format is that of `PROOF_FORMAT.md`, version 2; the file begins at the start of the game, so that agent i's own belief is proven as well.
//!
//! All this happens after the decision and after its counts. Where the last state of a search does not prove by itself what is used of it, the
//! search goes on (`tree/alone.rs`); that work is in no count. In the form by batches every pass proves by itself what it claims.

use std::collections::BTreeMap;
use std::fmt::Write;

use indexmap::IndexSet;
use rustc_hash::{FxBuildHasher, FxHashMap};

use super::batch::Graph;
use super::tree::{reached, Claim, Tree};
use super::{bits, Kind, Met, Minds};
use crate::belief::{Error, Model};
use crate::physics::Physics;

/// A piece of plan: the lower policy's action and, for every opened own action, where the plan goes on after each observation and which settled
/// models wait here all the same. Pieces with the same content are one, wherever they stand.
#[derive(PartialEq, Eq, Hash)]
struct Piece {
    act: usize,
    open: Vec<(usize, Vec<(usize, u32)>, Vec<u32>)>,
}

/// The models of a file by level, below agent i's own, and whether their sets of actions are used; then they are proven in the file.
type Cast = Vec<BTreeMap<u32, bool>>;

/// Agent i's own search.
pub enum Own<'a> {
    /// One that began at the start of the game.
    Tree(&'a mut Tree),
    /// The last pass of a decision by batches.
    Pass,
}

struct Writer {
    /// By agent: the places of its observations in the file.
    observations: [FxHashMap<u32, usize>; 2],
    /// The numbers of the models in the file; 0 is the partner that plays at random.
    numbers: FxHashMap<u32, u32>,
    pieces: IndexSet<Piece, FxBuildHasher>,
    /// By agent: the pieces of the points of the shared graph.
    points: [FxHashMap<u32, u32>; 2],
    /// In the form by batches: the pieces of the histories, (level, history).
    stories: FxHashMap<(usize, u32), u32>,
}

fn list(items: impl IntoIterator<Item = impl std::fmt::Display>) -> String {
    let mut out = String::from("[");
    for (k, item) in items.into_iter().enumerate() {
        _ = write!(out, "{}{item}", if k > 0 { "," } else { "" });
    }
    out + "]"
}

impl Minds {
    /// The file that proves `action` to be a best one for agent i after `steps`, (own action, own observation), from the start of the game with the
    /// belief `prior`. `domain`: the name of the physics in the problem file.
    pub fn proof(&mut self, mut own: Own, prior: &Model, steps: &[(usize, u32)], action: usize, physics: &dyn Physics, domain: &str) -> Result<String, Error> {
        (self.cap.products, self.batch.budget) = (u64::MAX, None);
        self.batch.marks.clear();
        self.move_to_floor();
        let who = (prior.frame.agent, prior.frame.level);
        let (may, cast) = loop {
            let changes = self.changes.len();
            let found = self.cast(&mut own, prior, steps, action)?;
            // While a set of actions still shrinks somewhere, what was looked at before it may be another state than the last one.
            if self.changes.len() == changes {
                break found;
            }
        };
        let place = |agent: usize| physics.all_observations(agent).iter().enumerate().map(|(k, &o)| (o, k)).collect();
        let observations = [place(0), place(1)];
        let mut w = Writer { observations, numbers: FxHashMap::default(), pieces: IndexSet::default(), points: Default::default(), stories: FxHashMap::default() };
        w.numbers.extend(cast.iter().skip(1).flatten().zip(1..).map(|((&x, _), number)| (x, number)));
        let mut models = String::from("null");
        let priors = self.priors(prior)?;
        for (&x, &used) in cast.iter().skip(1).flatten() {
            let item = &self.items[x as usize];
            let (all, mut row) = ((1 << self.side[item.agent].n) - 1, format!("{{\"agent\":{},\"level\":{}", item.agent, item.level));
            if let Some(k) = priors.iter().position(|&p| p == x) {
                _ = write!(row, ",\"prior\":{}", priors.get(k + 1).map_or(0, |p| w.numbers[p]));
            }
            if used && item.possible != all {
                _ = write!(row, ",\"may\":{}", list(bits(item.possible)));
            }
            if used && self.sure(x) != 0 {
                _ = write!(row, ",\"sure\":{}", list(bits(self.sure(x))));
            }
            if used && self.told(x) {
                _ = write!(row, ",\"trees\":[{}]", self.plan_of(&mut w, x));
            }
            let mut next: Vec<(usize, usize, u32)> = Vec::new();
            for (&(b, o), y) in item.next.iter().filter(|_| used && item.done) {
                next.extend(w.numbers.get(y).map(|&y| (b, w.observations[item.agent][&o], y)));
            }
            next.sort_unstable();
            if !next.is_empty() {
                _ = write!(row, ",\"next\":{}", list(next.iter().map(|x| format!("[{},{},{}]", x.0, x.1, x.2))));
            }
            _ = write!(models, ",\n{row}}}");
        }
        // Agent i's own models, from the start to the decision.
        let first = cast.iter().skip(1).map(BTreeMap::len).sum::<usize>() + 1;
        for k in 0..=steps.len() {
            _ = write!(models, ",\n{{\"agent\":{},\"level\":{}", who.0, who.1);
            if k == 0 {
                _ = write!(models, ",\"prior\":{}", priors.first().map_or(0, |p| w.numbers[p]));
            }
            match steps.get(k) {
                Some((a, o)) => _ = write!(models, ",\"next\":[[{a},{},{}]]", w.observations[who.0][o], first + k + 1),
                None => {
                    let root = match (&own, &self.batch.last) {
                        (Own::Tree(t), _) => self.pieces_of(&mut w, t),
                        (Own::Pass, last) => {
                            let (root, g) = last.as_ref().expect("a proven decision");
                            self.pieces_behind(&mut w, who, g, *root)
                        }
                    };
                    let may = if may.count_ones() == 1 { format!("\"may\":[{action}],") } else { String::new() };
                    _ = write!(models, ",{may}\"sure\":[{action}],\"trees\":[{root}]");
                }
            }
            models.push('}');
        }
        let names = |k: usize| list((0..physics.n_actions(k)).map(|a| serde_json::Value::from(physics.action_name(k, a))));
        let seen = |k: usize| list(physics.all_observations(k).iter().map(|&o| physics.obs_value(o).to_json()));
        let mut out = format!("{{\"format\":2,\"domain\":{},\"horizon\":{},\n", serde_json::Value::from(domain), self.horizon);
        _ = write!(out, "\"actions\":[{},{}],\n\"observations\":[{},{}],\n", names(0), names(1), seen(0), seen(1));
        _ = write!(out, "\"start\":{first},\"claim\":[{},{action}],\n\"models\":[{models}],\n\"nodes\":[", first + steps.len());
        for (k, piece) in w.pieces.iter().enumerate() {
            _ = write!(out, "{}{{\"act\":{}", if k > 0 { ",\n" } else { "" }, piece.act);
            for (j, (a, next, wait)) in piece.open.iter().enumerate() {
                _ = write!(out, "{}\"{a}\":{{\"next\":{}", if j > 0 { "," } else { ",\"open\":{" }, list(next.iter().map(|x| format!("[{},{}]", x.0, x.1))));
                if !wait.is_empty() {
                    _ = write!(out, ",\"wait\":{}", list(wait));
                }
                out.push('}');
            }
            out.push_str(if piece.open.is_empty() { "}" } else { "}}" });
        }
        out.push_str("]}\n");
        Ok(out)
    }

    /// The actions of an item that are proven best.
    fn sure(&self, x: u32) -> u32 {
        let item = &self.items[x as usize];
        if item.done { item.possible } else { item.certain }
    }

    /// Whether anything is known about the best actions of an item.
    fn told(&self, x: u32) -> bool {
        self.sure(x) != 0 || self.items[x as usize].possible != (1 << self.side[self.items[x as usize].agent].n) - 1
    }

    /// The models of the other agent's belief before the first step, of the one that this one holds, and so on down to level 1.
    fn priors(&mut self, prior: &Model) -> Result<Vec<u32>, Error> {
        let (mut x, mut out) = (self.atoms_of(prior)?[0].1, Vec::new());
        while self.items[x as usize].level > 0 {
            out.push(x);
            match self.belief_of(x).first() {
                Some(&y) => x = y,
                None => break,
            }
        }
        Ok(out)
    }

    /// The items in the belief of a model of level 2 and above.
    fn belief_of(&self, x: u32) -> Vec<u32> {
        match &self.items[x as usize].kind {
            Kind::Tree(Some(t)) => t.nodes[0].entries.iter().map(|e| e.item).chain(t.past.waiting().map(|late| late.item)).collect(),
            Kind::Met(Met::Mass { mass, .. }) => mass.iter().map(|x| x.1).collect(),
            Kind::Met(Met::Atoms(atoms)) => atoms.chunk_by(|x, y| x.1 == y.1).map(|x| x[0].1).collect(),
            _ => Vec::new(),
        }
    }

    /// Everybody in the file: the models that agent i meets on the way to the decision and in its search, those in their beliefs, and so on
    /// down. Every search of which something is used goes on until its last state proves that. With the actions that may be best by the
    /// claim about agent i's own.
    fn cast(&mut self, own: &mut Own, prior: &Model, steps: &[(usize, u32)], action: usize) -> Result<(u32, Cast), Error> {
        let top = prior.frame.level;
        let mut cast: Cast = vec![BTreeMap::new(); top];
        let (may, searched) = match own {
            Own::Tree(t) => (self.stand(t, Claim::Action(action))?, met(t)),
            Own::Pass => {
                let v = self.judged_last(prior.frame.agent);
                assert!(v.certain >> action & 1 == 1, "the last pass proves another action");
                let (root, g) = self.batch.last.as_ref().expect("a proven decision");
                (v.possible, g.reached([*root]).into_iter().flat_map(|n| g.models(n)).collect())
            }
        };
        for x in self.along(prior, steps)?.into_iter().chain(searched) {
            cast[top - 1].insert(x, true);
        }
        for level in (1..top).rev() {
            let (models, mut roots): (Vec<(u32, bool)>, _) = (cast[level].iter().map(|x| (*x.0, *x.1)).collect(), Vec::new());
            for (x, used) in models {
                let used = used && self.told(x);
                if used {
                    self.stand_model(x)?;
                }
                if level == 1 {
                    continue;
                }
                let mut searched = Vec::new();
                if let Kind::Tree(tree) = &mut self.items[x as usize].kind {
                    let mut own = tree.take().expect("a model does not occur inside itself");
                    let settled = self.settle(&mut own);
                    if used {
                        searched = met(&own);
                    }
                    self.items[x as usize].kind = Kind::Tree(Some(own));
                    settled?;
                } else if used {
                    roots.push(self.batch.roots[&x]);
                }
                let belief = self.belief_of(x);
                // Whoever acts has a belief after it, which rests on what the models in the belief before it do.
                let item = &self.items[x as usize];
                let acts = used && item.done && item.next.values().any(|y| cast[level].contains_key(y));
                belief.into_iter().for_each(|y| *cast[level - 1].entry(y).or_insert(false) |= acts);
                searched.into_iter().for_each(|y| _ = cast[level - 1].insert(y, true));
            }
            let g = &self.batch.graphs[level];
            g.reached(roots).into_iter().flat_map(|n| g.models(n)).for_each(|y| _ = cast[level - 1].insert(y, true));
        }
        Ok((may, cast))
    }

    /// `Minds::stand` for the set of actions of a model.
    fn stand_model(&mut self, x: u32) -> Result<(), Error> {
        let (may, sure) = (self.items[x as usize].possible, self.sure(x));
        let agent = self.items[x as usize].agent;
        match &mut self.items[x as usize].kind {
            Kind::Random | Kind::Mind { .. } | Kind::Met(Met::Belief(_) | Met::Mass { .. }) => unreachable!("nothing is told about this model"),
            Kind::Met(Met::Atoms(_)) => self.stand_above(x),
            &mut Kind::Point { point, .. } => loop {
                // The intervals in the shared graph only shrink. More has to be opened only where another model's solution has settled this one.
                let (floor, side, counts) = (&mut self.floor[agent], &mut self.side[agent], &mut self.counts);
                let v = floor.verdict(self.gamma, counts, point, self.rounding[agent]);
                if v.possible & !may == 0 && sure & !v.certain == 0 {
                    return Ok(());
                }
                floor.round(side, counts, &self.config, self.narrow[agent], self.rounding[agent], point, v.possible, None)?;
            },
            Kind::Tree(tree) => {
                let mut tree = tree.take().expect("a model does not occur inside itself");
                let result = self.stand(&mut tree, Claim::Set { may, sure });
                self.items[x as usize].kind = Kind::Tree(Some(tree));
                result.map(|_| ())
            }
        }
    }

    /// The models in agent i's beliefs from the start of the game to the decision. Mass of a model that is not settled waits.
    fn along(&mut self, prior: &Model, steps: &[(usize, u32)]) -> Result<Vec<u32>, Error> {
        let mut now: Vec<(u32, u32)> = self.atoms_of(prior)?.into_iter().map(|(s, x, _)| (x, s)).collect();
        let mut met: Vec<u32> = now.iter().map(|x| x.0).collect();
        for &(a, o) in steps {
            let mut next = Vec::new();
            for (x, s) in now {
                let (possible, level, done) = (self.items[x as usize].possible, self.items[x as usize].level, self.items[x as usize].done);
                for b in bits(possible).filter(|_| done) {
                    let event = self.side[prior.frame.agent].event(s, a, b);
                    for y in event.next.iter().filter(|y| y.own.iter().any(|z| z.0 == o)) {
                        if level == 0 {
                            next.push((x, y.to));
                            continue;
                        }
                        for &(q, _) in y.other.iter() {
                            next.push((if self.config.batch { self.follow_up(x, b, q)? } else { self.advance(x, b, q)? }, y.to));
                        }
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            met.extend(next.iter().map(|x| x.0));
            now = next;
        }
        Ok(met)
    }

    /// The plans of the search of a model, as pieces: the number of the first one.
    fn plan_of(&self, w: &mut Writer, x: u32) -> u32 {
        let item = &self.items[x as usize];
        match &item.kind {
            Kind::Random | Kind::Mind { .. } | Kind::Met(Met::Belief(_) | Met::Mass { .. }) => unreachable!("nothing is told about this model"),
            Kind::Met(Met::Atoms(_)) => self.pieces_behind(w, (item.agent, item.level), &self.batch.graphs[item.level], self.batch.roots[&x]),
            Kind::Point { point, .. } => self.pieces_below(w, item.agent, *point),
            Kind::Tree(tree) => self.pieces_of(w, tree.as_ref().expect("a model does not occur inside itself")),
        }
    }

    fn pieces_below(&self, w: &mut Writer, agent: usize, point: u32) -> u32 {
        if let Some(&piece) = w.points[agent].get(&point) {
            return piece;
        }
        let (act, opened) = self.floor[agent].plan(point);
        let mut open = Vec::new();
        for (a, after) in opened {
            let mut next: Vec<(usize, u32)> = after.into_iter().map(|(o, q)| (w.observations[agent][&o], self.pieces_below(w, agent, q))).collect();
            next.sort_unstable();
            open.push((a, next, Vec::new()));
        }
        let piece = w.pieces.insert_full(Piece { act, open }).0 as u32;
        w.points[agent].insert(point, piece);
        piece
    }

    /// The plan from a history of the form by batches on.
    fn pieces_behind(&self, w: &mut Writer, who: (usize, usize), g: &Graph, n: u32) -> u32 {
        if let Some(&piece) = w.stories.get(&(who.1, n)) {
            return piece;
        }
        let (page, mut open) = (g.page(n), Vec::new());
        // Models that have been settled since the pass.
        let mut wait: Vec<u32> = page.waits.iter().filter(|&&x| self.items[x as usize].done).map(|x| w.numbers[x]).collect();
        wait.sort_unstable();
        wait.dedup();
        for (a, after, blind) in page.opened {
            let mut next: Vec<(usize, u32)> = after.into_iter().map(|(o, kid)| (w.observations[who.0][&o], self.pieces_behind(w, who, g, kid))).collect();
            // Where nothing is said the lower policy repeats the action.
            let blind = blind.into_iter().filter(|x| x.1 != a);
            next.extend(blind.map(|(o, act)| (w.observations[who.0][&o], w.pieces.insert_full(Piece { act, open: Vec::new() }).0 as u32)));
            next.sort_unstable();
            open.push((a, next, wait.clone()));
        }
        let piece = w.pieces.insert_full(Piece { act: page.act, open }).0 as u32;
        w.stories.insert((who.1, n), piece);
        piece
    }

    fn pieces_of(&self, w: &mut Writer, t: &Tree) -> u32 {
        let mut pieces: FxHashMap<u32, u32> = FxHashMap::default();
        for n in reached(t).into_iter().rev() {
            let (node, mut open) = (&t.nodes[n as usize], Vec::new());
            for (a, act) in node.acts.iter().enumerate().filter(|act| act.1.opened && node.r > 1) {
                // Where nothing is said the lower policy repeats the action. That is all there is to say of a history that no mass has reached and
                // whose action is the same.
                let silent = |kid: u32| t.nodes[kid as usize].entries.is_empty() && t.nodes[kid as usize].act_lo == a;
                let mut next: Vec<(usize, u32)> = act.kids.iter().filter(|kid| !silent(kid.1)).map(|kid| (w.observations[t.agent][&kid.0], pieces[&kid.1])).collect();
                next.sort_unstable();
                let settled = |x: u32| self.items[x as usize].done && self.items[x as usize].level > 0;
                let mut wait: Vec<u32> = node.entries.iter().filter(|e| e.passed >> a & 1 == 0 && settled(e.item)).map(|e| w.numbers[&e.item]).collect();
                wait.sort_unstable();
                wait.dedup();
                open.push((a, next, wait));
            }
            pieces.insert(n, w.pieces.insert_full(Piece { act: node.act_lo, open }).0 as u32);
        }
        pieces[&0]
    }
}

/// The items whose mass has come to a history in the plans of a search.
fn met(t: &Tree) -> Vec<u32> {
    reached(t).into_iter().flat_map(|n| t.nodes[n as usize].entries.iter().map(|e| e.item)).collect()
}
