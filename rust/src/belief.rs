//! Nested beliefs (`belief/finite_belief.py`, `frame.py`), their canonical texts and digests (`canonical.py`), and the exact and compressed
//! filters (`finite_filter.py`, `compressed_filter.py`, `resampling.py`).
//!
//! Python compares beliefs by content but keeps every object's own atom order. Here too: a `Belief` holds its atoms in the order it was
//! built and a content id (`cid`), equal for equal contents; every cache is keyed by content and keeps the first object computed, as
//! Python's caches do.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::{Rc, Weak};

use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};

use crate::num::{float_hex, fsum};
use crate::physics::Physics;
use crate::rng::PyRandom;

/// `AgentFrame`: equal when agent and level are equal and the physics is the same object.
pub struct Frame {
    pub id: u32,
    pub agent: usize,
    pub level: usize,
    pub physics: Rc<dyn Physics>,
    /// The frame's run of an atom row (agent, level, physics), loose and compact (`_frame_encodings`).
    loose: String,
    compact: String,
}

impl Frame {
    /// `repr(frame)`
    pub fn repr(&self) -> String {
        format!("<Frame {} L{}>", ["i", "j"][self.agent], self.level)
    }
}

/// `MentalModel(frame, belief)`.
pub struct Model {
    pub frame: Rc<Frame>,
    pub belief: Option<Rc<Belief>>,
    pub cid: u32,
}

/// `FiniteBelief`: (state, opponent model, mass) in the order built.
pub struct Belief {
    pub mass: Vec<(u32, Rc<Model>, f64)>,
    pub cid: u32,
}

#[derive(Debug)]
pub enum Error {
    /// `UnsupportedObservation`
    Unsupported(String),
    /// `InferenceBudgetExceeded`
    Budget(String),
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unsupported(t) => write!(f, "UnsupportedObservation: {t}"),
            Error::Budget(t) => write!(f, "InferenceBudgetExceeded: {t}"),
            Error::Other(t) => write!(f, "{t}"),
        }
    }
}

#[derive(Default)]
struct Store {
    frames: Vec<Rc<Frame>>,
    models: FxHashMap<(u32, u32), u32>,
    /// Content (sorted atoms: state, model content id, mass bits) by its 128-bit hash, to its content id.
    beliefs: FxHashMap<u128, u32>,
    digests: FxHashMap<u32, Rc<str>>,
    /// One live object per content id: a belief built again with the same atoms in the same order is that object.
    objects: FxHashMap<u32, Weak<Belief>>,
}

thread_local!(static STORE: RefCell<Store> = RefCell::new(Store::default()));

const NO_BELIEF: u32 = u32::MAX;

/// (frames, models, beliefs, atoms in the belief keys, digests): sizes for `IPOMCP_MEMSTATS`.
pub fn store_sizes() -> (usize, usize, usize, usize, usize) {
    STORE.with(|store| {
        let s = store.borrow();
        (s.frames.len(), s.models.len(), s.beliefs.len(), 0, s.digests.len())
    })
}

/// Forgets every frame, content id and digest of this thread: between two decisions, once no belief of the first is held.
pub fn reset() {
    STORE.with(|store| *store.borrow_mut() = Store::default());
}

/// `belief_digest.cache_clear()` (`SolverBank.clear_caches`): a cold decision computes its digests again. Content ids stay.
pub fn forget_digests() {
    STORE.with(|store| store.borrow_mut().digests.clear());
}

/// The frame of (agent, level, physics), one object per triple.
pub fn frame(agent: usize, level: usize, physics: &Rc<dyn Physics>) -> Rc<Frame> {
    STORE.with(|store| {
        let mut store = store.borrow_mut();
        if let Some(f) = store.frames.iter().find(|f| f.agent == agent && f.level == level && Rc::ptr_eq(&f.physics, physics)) {
            return f.clone();
        }
        let (loose, compact) = physics.identity();
        let who = ["i", "j"][agent];
        let f = Rc::new(Frame {
            id: store.frames.len() as u32,
            agent,
            level,
            physics: physics.clone(),
            loose: format!("\"{who}\", {level}, {loose}"),
            compact: format!("\"{who}\",{level},{compact}"),
        });
        store.frames.push(f.clone());
        f
    })
}

/// `MentalModel(frame, belief)`, a new object.
pub fn model(frame: &Rc<Frame>, belief: Option<Rc<Belief>>) -> Rc<Model> {
    let key = (frame.id, belief.as_ref().map_or(NO_BELIEF, |b| b.cid));
    let cid = STORE.with(|store| {
        let mut store = store.borrow_mut();
        let next = store.models.len() as u32;
        *store.models.entry(key).or_insert(next)
    });
    Rc::new(Model { frame: frame.clone(), belief, cid })
}

/// Two independent 64-bit SipHash values of the sorted atoms (std's hasher with fixed keys, so the same on every run). Two different
/// contents get one id only if both collide, about once in 2^128 pairs.
fn content_hash(key: &[(u32, u32, u64)]) -> u128 {
    use std::hash::{Hash, Hasher};
    #[allow(deprecated)]
    let mut first = std::hash::SipHasher::new_with_keys(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
    #[allow(deprecated)]
    let mut second = std::hash::SipHasher::new_with_keys(0x0f1e_2d3c_4b5a_6978, 0x8796_a5b4_c3d2_e1f0);
    key.hash(&mut first);
    key.hash(&mut second);
    ((first.finish() as u128) << 64) | second.finish() as u128
}

fn belief_of(mass: Vec<(u32, Rc<Model>, f64)>) -> Rc<Belief> {
    let mut key: Vec<(u32, u32, u64)> = mass.iter().map(|(s, m, w)| (*s, m.cid, w.to_bits())).collect();
    key.sort_unstable();
    STORE.with(|store| {
        let mut store = store.borrow_mut();
        let next = store.beliefs.len() as u32;
        let cid = *store.beliefs.entry(content_hash(&key)).or_insert(next);
        // Equal content in the same order is the same belief in every respect the port reads (its models are compared by content),
        // so the object is shared; a belief with another order stays a separate object, as Python keeps it.
        if let Some(old) = store.objects.get(&cid).and_then(Weak::upgrade)
            && old.mass.len() == mass.len()
            && old.mass.iter().zip(&mass).all(|(a, b)| a.0 == b.0 && a.1.cid == b.1.cid && a.2.to_bits() == b.2.to_bits())
        {
            return old;
        }
        let belief = Rc::new(Belief { mass, cid });
        let live = store.objects.get(&cid).is_some_and(|w| w.strong_count() > 0);
        if !live {
            store.objects.insert(cid, Rc::downgrade(&belief));
        }
        belief
    })
}

/// Rows grouped by atom (state and opponent content), in the order first met; the first opponent object is kept.
pub struct Groups {
    index: FxHashMap<(u32, u32), usize>,
    pub groups: Vec<(u32, Rc<Model>, Vec<f64>)>,
}

impl Groups {
    pub fn new() -> Groups {
        Groups { index: FxHashMap::default(), groups: Vec::new() }
    }

    pub fn add(&mut self, state: u32, opponent: &Rc<Model>, weight: f64) {
        let next = self.groups.len();
        let k = *self.index.entry((state, opponent.cid)).or_insert(next);
        if k == next {
            self.groups.push((state, opponent.clone(), Vec::new()));
        }
        self.groups[k].2.push(weight);
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

impl Default for Groups {
    fn default() -> Self {
        Self::new()
    }
}

/// `FiniteBelief.from_groups` (and the constructor, after grouping): normalized by the largest weight first, then by the exact total.
pub fn from_groups(groups: Groups) -> Result<Rc<Belief>, Error> {
    let mut scale = 0.0;
    for (_, _, weights) in &groups.groups {
        for &w in weights {
            if !w.is_finite() || w < 0.0 {
                return Err(Error::Other("ValueError: Belief masses must be finite and nonnegative".into()));
            }
            if w > scale {
                scale = w;
            }
        }
    }
    if scale == 0.0 {
        return Err(Error::Other("ValueError: A belief must have positive total mass".into()));
    }
    let mut totals = Vec::with_capacity(groups.groups.len());
    for (state, model, weights) in groups.groups {
        let scaled: Vec<f64> = weights.iter().filter(|&&w| w != 0.0).map(|&w| w / scale).collect();
        if !scaled.is_empty() {
            totals.push((state, model, fsum(scaled)));
        }
    }
    let total = fsum(totals.iter().map(|t| t.2));
    let mass: Vec<_> = totals.into_iter().map(|(s, m, w)| (s, m, w / total)).collect();
    if mass.iter().any(|t| t.2 <= 0.0) {
        return Err(Error::Other("FloatingPointError: Positive belief mass underflowed during normalization".into()));
    }
    Ok(belief_of(mass))
}

/// `FiniteBelief(rows)`.
pub fn from_rows(rows: impl IntoIterator<Item = (u32, Rc<Model>, f64)>) -> Result<Rc<Belief>, Error> {
    let mut groups = Groups::new();
    let mut any = false;
    for (s, m, w) in rows {
        any = true;
        groups.add(s, &m, w);
    }
    if !any {
        return Err(Error::Other("ValueError: A belief cannot be empty".into()));
    }
    from_groups(groups)
}

// ---------------------------------------------------------------- canonical texts

/// `_row_encodings(atom, mass)`: (`json.dumps(atom_row)`, its compact form).
pub fn row_encodings(state: u32, model: &Model, mass: f64) -> (String, String) {
    let physics = &model.frame.physics;
    let text = physics.state_text(state);
    let nested = match &model.belief {
        None => "null".to_string(),
        Some(b) => format!("\"{}\"", digest_of(b)),
    };
    let hex = float_hex(mass);
    (
        format!("[{}, \"{hex}\", {}, {nested}]", text.0, model.frame.loose),
        format!("[{},\"{hex}\",{},{nested}]", text.1, model.frame.compact),
    )
}

fn sha_hex(text: &str) -> String {
    let hash = Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(64);
    for byte in hash.iter() {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// `belief_digest(belief)`, memoized by content.
pub fn digest_of(belief: &Belief) -> Rc<str> {
    if let Some(d) = STORE.with(|s| s.borrow().digests.get(&belief.cid).cloned()) {
        return d;
    }
    let (_, d) = canonical_and_digest(belief);
    d
}

/// `canonical_mass_and_digest(belief)`: the indices of the atoms in canonical order, and the digest.
pub fn canonical_and_digest(belief: &Belief) -> (Vec<usize>, Rc<str>) {
    #[cfg(test)]
    crate::tests::encoded(belief, true);
    let mut rows: Vec<((String, String), usize)> =
        belief.mass.iter().enumerate().map(|(k, (s, m, w))| (row_encodings(*s, m, *w), k)).collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let mut text = String::from("[");
    for (k, ((_, compact), _)) in rows.iter().enumerate() {
        if k > 0 {
            text.push(',');
        }
        text.push_str(compact);
    }
    text.push(']');
    let d: Rc<str> = sha_hex(&text).into();
    STORE.with(|s| s.borrow_mut().digests.entry(belief.cid).or_insert_with(|| d.clone()).clone());
    (rows.into_iter().map(|(_, k)| k).collect(), d)
}

/// An atom's model as its text names it: the digest of the model's belief, `null` without one.
fn nested_text(model: &Model) -> String {
    let Some(b) = &model.belief else { return "null".to_string() };
    #[cfg(test)]
    crate::tests::digest_read(b);
    format!("\"{}\"", digest_of(b))
}

/// `ordered_mass(belief)` as the indices of its atoms: sorted by their loose texts, with no compact text and no hash. Equal loose texts have
/// equal compact texts and both sorts are stable, so it is the order that `canonical_and_digest` gives.
pub fn canonical_order(belief: &Belief) -> Vec<usize> {
    #[cfg(test)]
    crate::tests::encoded(belief, false);
    let mut rows: Vec<(String, usize)> = belief
        .mass
        .iter()
        .enumerate()
        .map(|(k, (s, m, w))| (format!("[{}, \"{}\", {}, {}]", m.frame.physics.state_text(*s).0, float_hex(*w), m.frame.loose, nested_text(m)), k))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows.into_iter().map(|(_, k)| k).collect()
}

/// Whether the digest of this belief's content is stored.
pub fn has_digest(belief: &Belief) -> bool {
    STORE.with(|s| s.borrow().digests.contains_key(&belief.cid))
}

/// `belief_digest(belief)` of a belief whose canonical order is known: the stored digest, else the hash of its compact texts in that order.
pub fn digest_in_order(belief: &Belief, order: &[usize]) -> Rc<str> {
    if let Some(d) = STORE.with(|s| s.borrow().digests.get(&belief.cid).cloned()) {
        return d;
    }
    #[cfg(test)]
    crate::tests::hashed(belief);
    let mut text = String::from("[");
    for (position, &k) in order.iter().enumerate() {
        if position > 0 {
            text.push(',');
        }
        let (s, m, w) = &belief.mass[k];
        let _ = write!(text, "[{},\"{}\",{},{}]", m.frame.physics.state_text(*s).1, float_hex(*w), m.frame.compact, nested_text(m));
    }
    text.push(']');
    let d: Rc<str> = sha_hex(&text).into();
    STORE.with(|s| s.borrow_mut().digests.insert(belief.cid, d.clone()));
    d
}

/// `atom_sort_key((atom, mass))`
pub fn atom_sort_key(belief: &Belief, k: usize) -> String {
    let (s, m, w) = &belief.mass[k];
    row_encodings(*s, m, *w).0
}

/// `digest(value)` of a compact JSON text.
pub fn digest_text(compact: &str) -> String {
    sha_hex(compact)
}

// ---------------------------------------------------------------- filters

/// `stratified_draws(weighted_atoms, count, rng)`: indices into `weights`.
pub fn stratified_draws(weights: &[f64], count: usize, rng: &mut PyRandom) -> Vec<usize> {
    let total = fsum(weights.iter().copied());
    let points: Vec<f64> = (0..count).map(|index| (index as f64 + rng.random()) / count as f64).collect();
    let mut draws = Vec::with_capacity(count);
    let (mut cumulative, mut index) = (0.0, 0);
    for (k, &w) in weights.iter().enumerate() {
        cumulative += w / total;
        while index < count && points[index] < cumulative {
            draws.push(k);
            index += 1;
        }
    }
    draws.extend(std::iter::repeat_n(weights.len() - 1, count - index));
    draws
}

/// `head_tail(weighted_atoms, count, tail, rng)`: (index into `weights`, mass) of the compressed belief, and its loss.
///
/// The `count - tail` heaviest atoms keep their exact masses (ties in the order given); the rest, of mass epsilon (the loss),
/// is replaced by `tail` stratified draws from it, each of mass epsilon / tail; with `tail` 0 the head is renormalized.
pub fn head_tail(weights: &[f64], count: usize, tail: usize, rng: &mut PyRandom) -> (Vec<(usize, f64)>, f64) {
    assert!(count >= 1 && tail < count, "Need 0 <= tail < count");
    let total = fsum(weights.iter().copied());
    let normalized: Vec<f64> = weights.iter().map(|w| w / total).collect();
    if normalized.len() <= count {
        return (normalized.into_iter().enumerate().collect(), 0.0);
    }
    // `sorted(key=-w)` is stable: ties keep the given order.
    let mut order: Vec<usize> = (0..normalized.len()).collect();
    order.sort_by(|&a, &b| (-normalized[a]).partial_cmp(&-normalized[b]).unwrap());
    let mut in_head = vec![false; normalized.len()];
    for &i in &order[..count - tail] {
        in_head[i] = true;
    }
    let head: Vec<usize> = (0..normalized.len()).filter(|&i| in_head[i]).collect();
    let rest: Vec<usize> = (0..normalized.len()).filter(|&i| !in_head[i]).collect();
    let loss = fsum(rest.iter().map(|&i| normalized[i]));
    if tail == 0 {
        let kept = fsum(head.iter().map(|&i| normalized[i]));
        return (head.into_iter().map(|i| (i, normalized[i] / kept)).collect(), loss);
    }
    let rest_weights: Vec<f64> = rest.iter().map(|&i| normalized[i]).collect();
    let draws = stratified_draws(&rest_weights, tail, rng);
    let mut rows: Vec<(usize, f64)> = head.into_iter().map(|i| (i, normalized[i])).collect();
    rows.extend(draws.into_iter().map(|k| (rest[k], loss / tail as f64)));
    (rows, loss)
}

#[derive(Clone)]
pub struct Posterior {
    pub belief: Rc<Belief>,
    pub evidence: f64,
}

type UpdateKey = (u32, u32, u32, u8);

/// The caches and settings of `FiniteInteractiveFilter`, or of `CompressedInteractiveFilter` with `compress = Some((N, seed))`.
/// The policy provider is the context (`Ctx`), since a modeled policy may itself update beliefs with this filter.
#[derive(Default)]
pub struct FilterState {
    pub max_branches: usize,
    pub compress: Option<(usize, i64)>,
    /// `compression == "head-tail"`: the tail's draws (`particles // 4`); None for stratified compression.
    pub head_tail: Option<usize>,
    /// `_losses`: per compressed belief (content id), the largest mass a head-tail compression replaced to form it.
    losses: std::cell::RefCell<FxHashMap<u32, f64>>,
    updates: FxHashMap<UpdateKey, Posterior>,
    advances: FxHashMap<UpdateKey, Rc<Model>>,
    policies: FxHashMap<u32, Rc<[(usize, f64)]>>,
}

/// A filter with its policy provider.
pub trait Ctx {
    fn filter(&mut self) -> &mut FilterState;
    /// The policy of an intentional model, as the provider gives it (before `checked_distribution`).
    fn policy(&mut self, model: &Rc<Model>) -> Result<Vec<(usize, f64)>, Error>;
}

fn terminal_code(terminal: Option<bool>) -> u8 {
    match terminal {
        None => 2,
        Some(t) => t as u8,
    }
}

/// `checked_distribution(items, description)`: validated, zero masses dropped.
pub fn checked(items: &[(usize, f64)], description: &str) -> Result<Vec<(usize, f64)>, Error> {
    if items.is_empty() || items.iter().any(|&(_, p)| !p.is_finite() || p < 0.0) {
        return Err(Error::Other(format!("ValueError: {description} must have finite nonnegative probabilities")));
    }
    // `KERNEL_RESIDUAL`: the residual is rounded once, fsum over the weights and -1 together.
    let residual = fsum(items.iter().map(|&(_, p)| p).chain([-1.0]));
    if residual.abs() > 2f64.powi(-52) {
        return Err(Error::Other(format!("ValueError: {description} probabilities must sum to one")));
    }
    Ok(items.iter().copied().filter(|&(_, p)| p > 0.0).collect())
}

impl FilterState {
    pub fn exact(max_branches: usize) -> FilterState {
        FilterState { max_branches, ..Default::default() }
    }

    pub fn compressed(particles: usize, seed: i64, max_branches: Option<usize>) -> FilterState {
        FilterState { max_branches: max_branches.unwrap_or(10_000 * particles), compress: Some((particles, seed)), ..Default::default() }
    }

    /// `compression="head-tail"`: the heaviest atoms exact, `particles // 4` draws for the rest, the loss recorded.
    pub fn with_head_tail(mut self) -> FilterState {
        let (n, _) = self.compress.expect("head-tail compression needs the compressed filter");
        self.head_tail = Some(n / 4);
        self
    }

    /// `loss(belief)`: the mass a head-tail compression replaced to produce `belief` (0 if it was not compressed).
    pub fn loss(&self, belief: &Belief) -> f64 {
        self.losses.borrow().get(&belief.cid).copied().unwrap_or(0.0)
    }

    /// `max(_losses.values(), default=0.0)`
    pub fn max_loss(&self) -> f64 {
        self.losses.borrow().values().fold(0.0, |m, &v| if v > m { v } else { m })
    }

    /// `initial_belief(rows)`
    pub fn initial_belief(&self, rows: Vec<(u32, Rc<Model>, f64)>) -> Result<Rc<Belief>, Error> {
        let belief = from_rows(rows)?;
        Ok(self.compress_belief(belief, "initial"))
    }

    /// `compress(belief, label)`: the belief itself with at most N atoms, else N stratified draws in canonical order, merged.
    pub fn compress_belief(&self, belief: Rc<Belief>, label: &str) -> Rc<Belief> {
        let Some((n, seed)) = self.compress else { return belief };
        if belief.mass.len() <= n {
            return belief;
        }
        let (order, d) = canonical_and_digest(&belief);
        let mut rng = PyRandom::from_text(&digest_text(&format!("[{seed},\"{label}\",\"{d}\"]")));
        let weights: Vec<f64> = order.iter().map(|&k| belief.mass[k].2).collect();
        if let Some(tail) = self.head_tail {
            let (rows, loss) = head_tail(&weights, n, tail, &mut rng);
            let rows = rows.into_iter().map(|(i, w)| {
                let (s, m, _) = &belief.mass[order[i]];
                (*s, m.clone(), w)
            });
            let compressed = from_rows(rows).expect("a head-tail compression");
            let mut losses = self.losses.borrow_mut();
            let kept = losses.get(&compressed.cid).copied().unwrap_or(0.0);
            losses.insert(compressed.cid, if loss > kept { loss } else { kept });
            return compressed;
        }
        let draws = stratified_draws(&weights, n, &mut rng);
        let rows = draws.into_iter().map(|i| {
            let (s, m, _) = &belief.mass[order[i]];
            (*s, m.clone(), 1.0)
        });
        from_rows(rows).expect("draws of a belief")
    }

    /// Drops every cached update and policy (memory only).
    /// (updates, advances, policies, atoms held by the updates' beliefs): sizes for `IPOMCP_MEMSTATS`.
    pub fn sizes(&self) -> (usize, usize, usize, usize) {
        let atoms = self.updates.values().map(|p| p.belief.mass.len()).sum();
        (self.updates.len(), self.advances.len(), self.policies.len(), atoms)
    }

    pub fn clear(&mut self) {
        self.losses.borrow_mut().clear();
        self.updates.clear();
        self.advances.clear();
        self.policies.clear();
    }
}

/// `action_distribution(opponent)`: uniform for level 0, else the provider's policy, validated once per content.
pub fn action_distribution<C: Ctx + ?Sized>(c: &mut C, opponent: &Rc<Model>) -> Result<Rc<[(usize, f64)]>, Error> {
    let frame = &opponent.frame;
    if frame.level == 0 {
        let n = frame.physics.n_actions(frame.agent);
        return Ok((0..n).map(|a| (a, 1.0 / n as f64)).collect());
    }
    if let Some(p) = c.filter().policies.get(&opponent.cid) {
        return Ok(p.clone());
    }
    let p: Rc<[(usize, f64)]> = checked(&c.policy(opponent)?, "Policy")?.into();
    c.filter().policies.insert(opponent.cid, p.clone());
    Ok(p)
}

/// `update(model, action, observation, terminal=...)`, memoized by content.
pub fn update<C: Ctx + ?Sized>(c: &mut C, model: &Rc<Model>, action: usize, observation: u32, terminal: Option<bool>) -> Result<Posterior, Error> {
    let key = (model.cid, action as u32, observation, terminal_code(terminal));
    if let Some(p) = c.filter().updates.get(&key) {
        return Ok(p.clone());
    }
    let mut posterior = enumerate(c, model, action, observation, terminal)?;
    let filter = c.filter();
    posterior.belief = filter.compress_belief(posterior.belief, "update");
    filter.updates.insert(key, posterior.clone());
    Ok(posterior)
}

/// `advance(model, action, observation, terminal=...)`: the successor model, one object per content.
pub fn advance<C: Ctx + ?Sized>(c: &mut C, model: &Rc<Model>, action: usize, observation: u32, terminal: Option<bool>) -> Result<Rc<Model>, Error> {
    let key = (model.cid, action as u32, observation, terminal_code(terminal));
    if let Some(m) = c.filter().advances.get(&key) {
        return Ok(m.clone());
    }
    let belief = update(c, model, action, observation, terminal)?.belief;
    let next = self::model(&model.frame, Some(belief));
    c.filter().advances.insert(key, next.clone());
    Ok(next)
}

/// `FiniteInteractiveFilter._update`
fn enumerate<C: Ctx + ?Sized>(c: &mut C, model: &Rc<Model>, action: usize, observation: u32, terminal: Option<bool>) -> Result<Posterior, Error> {
    let frame = model.frame.clone();
    if frame.level == 0 {
        return Err(Error::Other("ValueError: Uniform-random L0 has no belief to update".into()));
    }
    let max_branches = c.filter().max_branches;
    let physics = frame.physics.clone();
    let belief = model.belief.clone().unwrap();
    let mut groups = Groups::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut append = |groups: &mut Groups, following: u32, opponent: &Rc<Model>, weight: f64| -> Result<(), Error> {
        if weights.len() >= max_branches {
            return Err(Error::Budget(format!("{}: enumerated branch budget {max_branches} exceeded", frame.repr())));
        }
        weights.push(weight);
        groups.add(following, opponent, weight);
        Ok(())
    };
    let me = frame.agent;
    let other = 1 - me;
    for (state, opponent, prior_mass) in belief.mass.iter() {
        let distribution = action_distribution(c, opponent)?;
        for &(other_action, action_mass) in distribution.iter() {
            let mut joint = [0usize; 2];
            joint[me] = action;
            joint[other] = other_action;
            let transitions = physics.transition(*state, joint);
            for t in transitions.iter() {
                let following = t.to;
                let ended = physics.terminal(following);
                if terminal.is_some_and(|x| x != ended) {
                    continue;
                }
                let likelihood = physics.observe(following, joint, me).iter().find(|&&(o, _)| o == observation).map_or(0.0, |&(_, p)| p);
                if likelihood == 0.0 {
                    continue;
                }
                let weight = prior_mass * action_mass * t.p * likelihood;
                if opponent.frame.level == 0 {
                    append(&mut groups, following, opponent, weight)?;
                    continue;
                }
                let private_obs = physics.observe(following, joint, other);
                for &(private, private_mass) in private_obs.iter() {
                    let advanced = match advance(c, opponent, other_action, private, Some(ended)) {
                        Ok(m) => m,
                        Err(Error::Unsupported(_)) => {
                            return Err(Error::Unsupported(format!(
                                "Nested {} cannot condition on action={}, observation={}; its subjective support contradicts a positive outer event",
                                opponent.frame.repr(),
                                crate::pyval::py_str_repr(physics.action_name(other, other_action)),
                                physics.obs_value(private).repr()
                            )));
                        }
                        Err(e) => return Err(e),
                    };
                    append(&mut groups, following, &advanced, weight * private_mass)?;
                }
            }
        }
    }
    let evidence = fsum(weights.iter().copied());
    if evidence <= 0.0 {
        return Err(Error::Unsupported(format!(
            "{}: zero finite-support evidence for action={}, observation={}",
            frame.repr(),
            crate::pyval::py_str_repr(physics.action_name(me, action)),
            physics.obs_value(observation).repr()
        )));
    }
    Ok(Posterior { belief: from_groups(groups)?, evidence })
}
