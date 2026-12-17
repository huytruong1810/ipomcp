# Theory: what is computed, what is bounded, what "exact" means

Each statement below names the module that implements it and the tests that check it on small problems against an independent computation. Proofs are sketched where they are short; the full proofs are in the paper's supplement.

## Interactive states and beliefs

An agent i of level l > 0 holds a belief b_i over interactive states (s, m_j) (Gmytrasiewicz & Doshi, 2005). Here s is the physical state, and m_j = (frame_j, b_j) is a model of the other agent j at a level below l.

Level 0 is uniformly random over its legal actions and has no belief. Beliefs are joint: correlations between the physical state and the other agent's private belief are kept, never factorised.

## Belief update

For own action a_i and observation o_i:

    b_i'(s', m_j') ∝ Σ_{s, m_j} b_i(s, m_j) Σ_{a_j} π_j(a_j | m_j) T(s' | s, a_i, a_j)
                       O_i(o_i | s', a_i, a_j) Σ_{o_j} O_j(o_j | s', a_i, a_j) 1[m_j' = U_j(m_j, a_j, o_j)]

U_j is j's own update. It receives only j's action and observation and marginalises everything j cannot see, with j's own models.

- **Exact update** (`belief.finite_filter`): enumerates every term. Supports grow geometrically with time and nesting.
- **Compressed filter** (`belief.compressed_filter`): the exact update of a belief with at most N atoms; when the posterior has more than N distinct atoms, it is compressed. Nested models are updated by the same filter, so supports are at most N at every level. The evidence P(o_i | b, a_i) is exact under the compressed prior. Two compressions:
  - **stratified** (default): N stratified draws in canonical order, identical draws merged. Per-atom mass error is below 2/N. The replaced mass is not recorded, so no value bound follows (see "Compression slack").
  - **head-tail**: the N − n_t heaviest atoms keep their exact masses, and n_t stratified draws replace the rest (default n_t = N/4). The replaced mass ε is recorded as the loss of the compression.
- **Interactive particle filter** (`belief.particle_filter`; Doshi & Gmytrasiewicz, 2009; the belief of the IPF + RTS baseline): draws N particles, samples a_j, s' and o_j for each, advances m_j by the same particle update recursively, and weights each particle by O_i. Small beliefs are held as N equal-weight samples, so nested probabilities move in steps of 1/N, and a modeled agent near a decision threshold can flip its predicted action.

## Search

I-POMCP estimates, at i's belief b and a fixed lookahead H,

    Q_H(b, a) = E[R | b, a] + γ Σ_o P(o, alive | b, a) max_{a'} Q_{H-1}(b_{ao}, a'),

where the other agent acts by its modeled policy. Each simulation draws (s, m_j) from b and descends the tree of i's private histories h. Every node carries i's posterior b_h, computed with the same update as for real observations, so the expected reward E[R | b_h, a] and the observation law P(o, alive | b_h, a) are exact quantities of the searched model. Action selection never reads the sampled state.

**The searched model.** Every modeled solve is seeded from a digest of its model, so each model j that the planner queries receives a fixed action law, and every belief is a fixed function of its parent, the action and the observation. i's problem with these laws and this update is a finite-horizon POMDP over the reachable interactive states, called the searched model. When every modeled level is solved exactly and no belief is compressed, it is the exact I-POMDP.

**Chance scoring** (`planning.chance_scoring`). After search, the tree is rescored bottom-up with the exact observation law instead of the sampled frequencies:

    Q*(h, a) = E[R | b_h, a] + γ Σ_o P(o, alive | b_h, a) V*(h a o),   V*(h) = max_{evaluated a} Q*(h, a),

and the last decision uses max_a E[R | b_h, a]. Terminal mass contributes zero and is not renormalised away. Under `scoring="pw"`, a branch the tree never sampled enters at the lower end of its certified interval, and each scored value is clipped into its interval. Under `scoring="legacy"`, an action with an unsampled branch at three or more steps to go keeps its search value as a whole.

## Certified search

Certified search (`i_pomcp._simulate_certified`, enabled by the certified options of `PlannerConfig`; the profile `experiments.profile` "certified" sets all of them) keeps an interval [q⁻(h, a), q⁺(h, a)] for every action at every expanded history. The profile "certified" is I-FIB bounds with the known law of level 0, probability-weighted scoring, the exact two-step tail, pruning, IEMax selection and the gap rule with the root rule `"open"`; the other options below are the components its ablations switch off.

- **Frontier bounds** (`planning.frontier_bounds`): `"scalar"` uses only the horizon's return range [ℓ_r, u_r], with ℓ_r = R_min + γ min(0, ℓ_{r−1}) and u_r = R_max + γ max(0, u_{r−1}); `"ifib"` uses the belief-dependent interactive fast-informed bound and blind-policy lower bound of "Frontier bounds" below; `"ifib-level0"` is the same bound with a level-0 opponent's known law averaged instead of bounded.
- **Exact two-step tail** (`exact_tail`): a history with two steps to go is solved exactly when it is expanded; every child is the last decision, whose value needs only its posterior. When every opponent in the history's belief is at level 0 and the tables carry its law, they hold these values already and no child's belief is computed.
- **Pruning** (`prune`): bounds are backed up along every descent and only tighten; an action ruled out by its bounds is never selected again; the search stops when the root decision is settled.
- **Leaves** (`leaf_eval`, `lazy_expansion`; sampled rule only): a new frontier is valued by a point of its interval (`"bound"`) or by a rollout clipped into it, and with lazy expansion its belief is computed only when it is visited again (its interval comes from the parent's belief meanwhile). A rollout policy's memory starts from the physical marginal of the root's belief, in the order in which the belief stores its atoms; the simulated states are drawn in canonical order. So a rollout policy that depends on that order can treat two equal beliefs differently. The return of a rollout is clipped and guides the search; it is never the end of an interval.
- **Action selection** (`selection`): UCB with the horizon's return width (`"ucb"`), or the largest upper bound first, ties by the PUCT score with a softmax prior of the upper bounds (`"iemax"`, the action rule of bound-directed solvers such as HSVI).
- **Observation rule** (`outcome`): `"sample"` draws the next observation with its probability; `"gap"` takes the open branch with the largest probability-weighted gap between its bounds. Of equal gaps it takes the first in the domain's own order of observations, so that a search depends on its belief and not on the order in which the belief lists its atoms. Under the gap rule, the first history on the path that is not yet expanded is expanded and the simulation ends.
- **Root rule** (`root_rule`): under the sampled rule, the largest upper bound among unpruned actions (`"upper"`); under the gap rule, the largest upper bound among the plausible actions whose interval is still open (`"open"`).

**Plausible and certain sets** (`planning.policy.plausible_sets`). With M⁻ the largest lower bound and M⁺ the largest upper bound at a history, an action is plausible if q⁺ ≥ M⁻ − τ⁺ and certain if q⁻ ≥ M⁺ − τ⁻, with τ⁺ = 10⁻⁹ max(1, |M⁻|, |M⁺|) and τ⁻ = 10⁻⁹ max(1, min(|M⁻|, |M⁺|)), or 10⁻⁹ when [M⁻, M⁺] contains 0. Then certain ⊆ exactly optimal (within the relative tie tolerance 10⁻⁹) ⊆ plausible.

**Tolerances.** Every comparison that prunes or certifies under the sampled rule uses the outward slack 10⁻⁹ max(1, |x|). The gap rule uses one absolute tolerance per search, ε = 10⁻⁹ (u_H − ℓ_H): an interval is closed when its width is at most ε. A relative slack does not compose across levels of the tree; an absolute one does.

**Rounding** (`policy.rounding_allowance`). The statements in this file are about real numbers, and about kernels whose rows sum to one. The program computes nests of correctly rounded sums (`math.fsum`) of products that add up the same quantities in different orders. So every set test works against its own claim by an allowance ρ: an action is plausible if q⁺ ≥ M⁻ − τ⁺ − ρ, and certain if q⁻ ≥ M⁺ − τ⁻ and q⁻ ≥ q⁺(a') − τ⁻ + ρ for every other action a'. The same ρ separates a point from an interval that is closed but has a width (only the first is an exact score), and tells rounding from an error when two intervals of one value miss each other.

ρ is a guard whose size rests on an estimate, not on a proof: a discrepancy of at most ρ is treated as rounding. The count behind it is this. Let u = 2⁻⁵³ and A_H = max |R| Σ_{t<H} γ^t. Each step of a history adds about 20 roundings to the terms of a value: 6 to the weight of an atom, 10 to the ratio between the probability of an observation and the normalizer of the update that conditions on it (two sums of the same terms, so earlier roundings cancel in the ratio), and 4 in the backward sum. Each of the four distributions of a step (the transition, the two observations, the other agent's action) may miss one by 2u; this is tested on the residual itself, and a coarser row is refused (`finite_filter.KERNEL_RESIDUAL`). A maximum over actions adds nothing. This puts every computed number within about e = 28 H u A_H of the real one, up to terms in u², if nothing underflows, neither the probability of a branch nor its product with a value. To compare two actions, a set test uses one end of each action's interval, and its claim is about the reference's two computed values, each of these four numbers within e; a deviation bound adds at most 2e for each action. Hence ρ = 2⁻⁴⁵ H A_H = 256 H u A_H > 8e. Not covered by the estimate are the recursions of the return ranges and of the deviation bound, and an error in a nested law is not small: each level's statement needs the level below it to be right. The computed sets are therefore also compared with the exact solver's.

What was checked of the conditions: the physical kernels of the coordination tiger, the UAV grid, the three Runner-Chaser maps, one start of Pursuit-Evasion, and Wumpus up to its first 50,000 states. There no row misses one by more than u/2, and the smallest positive entry is 2⁻¹¹ (Wumpus). Another domain needs its own check.

The guard has a price. An action whose distance to the best one is closer to the tolerance than ρ is plausible and not certain, and its model stays unresolved. And where ρ exceeds the tolerance itself, which grows with the size of the values, even two equal values cannot be settled as tied. In the decision studies ρ is below 5·10⁻¹⁰ and the tolerance at least 10⁻⁹. In Runner-Chaser at H = 46, ρ is 2.37·10⁻⁹, so there a tie between two values of size below about 2.37 stays unresolved.

**Stop test** (`i_pomcp._resolved`). The root decision is settled when every unpruned action's interval is closed and the root is solved, or when the certain set equals the plausible set. Under the gap rule, pruning removes exactly the actions that are not plausible.

**Why a search ended** (`i_pomcp._stop_reason`). An open decision is not always a matter of simulations, so every search records its reason: the first of these that applies, a working label and not the only cause. `settled`: the certain set equals the plausible set. `budget`: every simulation was used and the stop test is still false, so more of them could change the result. In the other cases the search ended by itself, every action that is not pruned is closed, and the sets differ. `rounding`: they would agree without ρ. `inherited`: they would agree without ρ and without the deviation bound of the models below, which some other search left open. `closed`: every interval is closed, and the closing tolerance leaves a tie open. A decision lists its own searches, and counts the modeled ones by level and reason, for the updates of the real belief and for the decision itself.

## Modeled levels and bi-level soundness

A model of j at level ≥ 1 is solved by a nested I-POMCP search. With `modeled_resolution` (`planning.stopping.ModeledResolution`), one tree is grown by doubling from a pilot size to the cap `modeled_simulations`; after each doubling, its root intervals, widened by the solve's own deviation bound, give the plausible and certain sets, and the solve stops when they agree (resolved) or at the cap. Without it, a flat search of the cap predicts its greedy action, and counts as resolved only if its intervals settle the optimal actions and it plays all of them. With `modeled_prediction="plausible"`, the solve predicts j uniform over its plausible set, and records δ̂ = 1 − max(1, |certain|)/|plausible|, a bound on the total variation between this prediction and the exact law. A model whose own belief was formed with laws of unresolved lower levels is not grounded and gets δ̂ = 1 (`SolverBank.deviation`; tracked per level).

**Charged levels** (`SolverBank.charge_unresolved`). Whether a level has an unresolved solve is known only after its solves have run, and a solve above that level must charge for it. The set of charged levels is therefore fixed while a decision is computed. If the decision ends with an unresolved level outside this set, and a modeled solution above that level was used, the level is added, the solutions are dropped and the decision is computed again; the set only grows, so there are at most as many repeats as modeled levels. A modeled solution then depends on its model and on the charged levels, not on the order in which models were queried. At level 2 nothing is repeated: the only modeled level is 1, and it faces level 0, whose law is exact.

## Guarantees

All hold in exact arithmetic. The implementation sums with compensated summation; what its certificates add for rounding is stated in "Rounding" above, and the tests check containment to 10⁻⁹.

### Exact scoring

If at every history with at least two steps to go every action has been evaluated and every observation of positive probability has a child, the scored root values equal the exact best response to the modeled laws (backward induction). The planner records whether this held (`scores.exact`), propagated from the leaves. Tests: `test_chance_scoring.py`, `test_planner_exactness.py`.

### Soundness

For every budget and seed, the certified root intervals contain the values Q_s^H(b_i, a) of the searched model, provided i's belief is not compressed below the root. Proof: by induction on the steps to go, each kind of node enters with an interval that contains its value (an exact leaf; an evaluated action as a sum of branch intervals; an untried action as E[R] plus γ times the continuation range, intersected with the frontier bounds; an expanded history as the maximum over its actions). Consequently an action whose lower bound reaches every other upper bound is optimal in the searched model, and the first-action loss of any action a is at most max_a' q⁺(a') − q⁻(a). With exact modeled levels and exact beliefs, the intervals contain the exact I-POMDP values. Tests: `test_certified_search.py`, `test_planner_exactness.py` (every expanded history and action, levels 1 to 3, every observation and root rule).

### Frontier bounds

With Q̄^r(s, a) the partner-optimistic vectors (each later action of j maximized), α̲^r_a the partner-pessimistic blind-policy vectors, and μ_{b,a,o}(s') the unnormalized physical marginal of the posterior, for every belief b, action a and r ≥ 1, in the model that does not compress i's belief below b:

    ℓ_r ≤ L^r(b, a) ≤ Q_s^r(b, a) ≤ Q^r_ITIB(b, a) ≤ Q^r_IFIB(b, a) ≤ Σ_s b(s) Q̄^r(s, a) ≤ u_r,

and each observation branch is bounded from the parent's belief, without computing the child's: max_{a'} Σ μ α̲^r_{a'} ≤ P(o, alive) U_s^r(b_ao) ≤ max_{a'} Σ μ Q̄^r(·, a'). The tables have size |S||A_i||A_j|, not the size of the reachable model space.

**The law of level 0** (`FrontierBounds.level0`). The max and the min over a_j stand for laws that are not known without solving j. A level-0 j draws from one known law π_0 at every step, so the atoms of b whose opponent is at level 0 can be carried by tables that replace each max or min over a_j by the average under π_0; the other atoms keep the extremes, and the two parts are added before the max over a'. Both chains above still hold, by the same induction: given an atom whose opponent is at level 0, every later action of j has exactly the averaged law. An average lies between its extremes, so no bound gets wider. For an agent whose opponents are all at level 0 the two tables are the fast-informed and the blind-policy bound of the POMDP that it faces. With r = 2 the two bounds at such a belief coincide and equal Q²: the vectors of the last step are its expected rewards, so each branch is max_{a'} Σ_{s'} μ(s') E[R(s', a')], the exact value of the last decision.

Tests: `test_frontier_bounds.py` (the chain at random beliefs against the exact solver, with and without the law of level 0; the law never widens a bound; equality with one and two steps to go at level 1).

### Compression slack

For head-tail compression, ‖b̂ − b‖₁ ≤ 2ε at every draw, the draws are unbiased, and with n_t = 0 the truncation attains the minimum L1 error over beliefs with N atoms. The value of a plan is linear in the belief with coefficients in [w̲^r, max_a Q̄^r], so the value at a compressed belief is within W̄_r ε of the value at the exact posterior (the L1 Lipschitz bound of Hsu, Lee & Rong, 2007). Two statements follow:

- **Over every reachable history:** |Q̃^H − Q^H| ≤ c_H, where c charges every reachable branch W̄_{r−1} ε plus the slack below it; c_H ≤ Σ_k γ^k W̄_{H−k} ε̄_k.
- **Over the tree** (`chance_scoring.compression_bound`): with c charging only the branches whose value scoring computes from their own belief (expanded histories, and every branch with two steps to go), the root intervals widened by c_H contain the value of the model that does not compress i's belief below the root. Branches bounded from the parent's belief need no charge, because the frontier bounds hold for the uncompressed model. The code uses the scalar range W_r ≥ W̄_r, and it also charges the branches with two steps to go that the law of level 0 values from the parent's belief, which widens more than necessary and stays valid.

**Nested intervals.** An expanded history inherits an interval I from its parent's belief and computes another, J, from its own. With exact beliefs both contain the history's value and the search keeps I ∩ J; disjoint intervals would be an error and are reported as one. A compressed belief is another belief than the one I holds for, so J can miss I. The search and the scoring then keep the projection of J onto I, at every history down to the last decision (`chance_scoring.tighten`). For x in J and y in I, the projection of x is at most |x − y| from y, so a slack that covers the distance from J to the value also covers the distance from its projection.

Stratified compression records no loss, so no slack is computed for it and its intervals are not certified (`compression_bound` raises). The loss recorded for a compressed belief is the largest that the bank has seen for it, so earlier work can make a slack larger than the decision needs, and never too small. Compression of a nested belief is outside this bound, and outside bi-level soundness, which assumes no compression: it enters through j's predicted action, which can switch discontinuously near a tie. What is left then is a statement about the searched model with its fixed laws. Tests: `test_compression.py`.

### Bi-level soundness

With no compression of beliefs, at a grounded model node of j whose nested intervals contain j's exact values:

1. certain ⊆ OPT_τ ⊆ plausible, and the predicted law is within total variation δ̂ of the exact law Unif(OPT_τ);
2. a resolved node predicts the exact law, and a node whose belief was formed only through resolved nodes is grounded;
3. with d(b) = Σ b(s, m) δ̂(m), e^0 = 0, e^r(h) = min{W_r, W_r d(b_h) + γ max_a Σ_o P(o, alive | b_h, a) e^{r−1}(hao)} (and e^r = W_r at an unexpanded history), and Δ(a) = min{W_H, W_H d(b_i) + γ Σ_o P(o, alive | b_i, a) e^{H−1}(ao)}, the root intervals widened by Δ(a) contain the exact I-POMDP value (`chance_scoring.deviation_bound`);
4. the widened intervals satisfy the hypothesis one level up, so by induction from level 1 (whose level-0 models are exact) the guarantee holds at every level, budget and seed; when every reachable model node is resolved, Δ ≡ 0 and the searched model is the exact I-POMDP.

Tests: `test_resolution.py` (the set inclusions on random cases; the plausible set contains the exact optimal set at every checkpoint; unresolved solves widen the caller's intervals soundly).

### Termination of the gap-directed rules

Let T be the set of i's histories with at least two steps to go. Under `outcome="gap"` with the root rule `"open"`, and with pruning aligned with the plausible set:

- every simulation started while the stop test is false expands exactly one history, so the search settles within |T| + 1 simulations, with no probabilistic argument. Lemma: at an expanded history, U − L ≤ q⁺(a*) − q⁻(a*) ≤ γ Σ_o P(o | h, a*) (U(ha*o) − L(ha*o)) for the action a* with the largest upper bound, so an open history has an open action with an open branch;
- the plausible set only shrinks, because τ⁺ = 10⁻⁹ max(1, M⁺, −M⁻) is non-increasing as the bounds tighten, so a pruned action is never needed again;
- when the certain set equals the plausible set, the decision is uniform over that set, and every action in it has a value of at least M⁺ − τ⁻, so it loses at most τ⁻, whatever was scored;
- otherwise the decision plays the largest score, or every score within τ_d = 10⁻⁹ max(1, |largest score|) of it if all scores are exact (τ_d = 0 if not). Under `scoring="pw"` with the lower stand-in and `leaf_eval="bound"`, every scored value lies in [q⁻(a), Q*(a)], so the loss is at most M⁺ − m + τ_d, with m the largest lower bound among scored actions. If the search stopped because every unpruned action's interval is closed, those actions are all recorded, m ≥ M⁺ − ε, and the loss is at most ε + τ_d. Such a stop bounds the loss; it does not say which actions are optimal.

The last two statements are about a real decision whose intervals contain the values of a named problem. That needs a search that compresses none of i's own beliefs. The problem is then the exact one if no nested belief is compressed and every model that was used is resolved, and the problem with the fixed searched laws otherwise.

They say nothing under stratified compression, whose intervals are not certified: a search that keeps one atom of a belief over two states can close its intervals, settle and lose (`test_decision_certificates.py` has a game where it loses 0.18 of 0.75). With head-tail compression of i's own beliefs during the search, the widened intervals take the place of the raw ones: for the same starting belief and the same fixed laws, the loss is at most the largest widened upper end less the policy's mean of the widened lower ends. That bound includes neither what earlier real updates cut from the starting belief nor an error of the nested laws.

The statements do not hold for a prediction either: an unresolved model is predicted to play all of its plausible set, in which an action can be far from the best one. A caller may use only the stated distance δ̂ of such a prediction (bi-level soundness, without compression).

Tests: `test_theorem_statements.py` (expanded histories equal simulations run plus one under the certified profile), `test_planner_exactness.py` (every small decision settles within its budget and plays exactly the exact maximizers), `test_decision_certificates.py` (games in which only rounding, the order of atoms or an early closing could decide: no set is certified that the exact solution does not play).

### Consistency of UCB selection

With UCB selection and the sampled observation rule, as the budget grows the probability that the tree satisfies the condition of "Exact scoring" tends to 1; on that event every interval is a point and the decision is optimal in the searched model. With every modeled level solved by flat searches whose budgets also grow, and exact beliefs, the decision is optimal in the exact I-POMDP with probability tending to 1. This is an asymptotic statement; the gap-directed rules above have a finite bound.

## Three meanings of "exact"

Every error report states which one it uses.

| Term | Other agent's policies | Module | Measures |
|---|---|---|---|
| Exact best response | as declared in the bank (for example, finite I-POMCP solves) | `reference.best_response` | the planner's own search error |
| Exact I-POMDP | every level solved exactly, recursively | `reference.exact_agent` and the best response | search error plus model error |
| Exact POMDP (level 1) | fixed level 0 | `reference.pomdp_exact_vi` | independent cross-check by alpha vectors |

## Tie convention

In the exact I-POMDP, a modeled agent with several exactly optimal actions plays them uniformly; values within a relative 10⁻⁹ are tied (`planning.policy.TIE_TOLERANCE`), because algebraically equal values computed along different paths differ in the last bits. I-POMCP plays its own decision by its intervals when they settle it: if the certain set equals the plausible set, it draws uniformly from that set, which is the exact set of maximizers of the searched model, whatever the scores of actions that search ruled out early (`planning.policy.decision_policy`). Otherwise it plays the largest score, with the same relative tolerance when all scores are exact (every interval behind them is a point up to rounding) and strict equality when they are not: search noise is not a tie. A modeled solve predicts uniformly over its plausible set (above), or follows its scores under `modeled_prediction="argmax"`. The real other agent in episodes draws uniformly among its exact ties too.

## Error measures

- **First-action loss:** V*(b) − Σ_a π(a|b) Q*(b, a), the value lost by the root decision when every later decision is optimal. It handles ties exactly and is not an episode regret.
- **Maximum Q error:** max_a |Q̂(b, a) − Q*(b, a)|.
- **Optimal-action Q error:** the same maximum over the exactly optimal actions only, the error of the value the agent acts on. The all-action maximum is dominated by clearly wrong actions, which search rightly samples little.
- **Belief error:** total variation between level posteriors; total variation between nested path masses at a given depth; the absolute error in the physical marginal.

A decision is **ε-correct** when its first-action loss is at most ε = 0.05 reward units (`experiments.oracle.CERTIFICATION_EPSILON`). Over a grid of n decisions with k losses above ε, δ is the upper end of the exact 95% Clopper–Pearson interval on k/n, and a configuration is certified (ε, δ) when k = 0. "Exactly optimal" (loss at most 10⁻⁹) is the stronger claim and is always reported beside it.

## The value of depth

Fix the stepping agent i, the lookahead H and uniform nesting: the agent at level l holds a uniform prior over j's levels 0, …, l − 1, its support. V_m(h, σ) is the true expected H-step reward of i's conditional plan σ from history h against j at level m, and σ_l(h) is the receding plan of the exact agent at level l. Module: `analysis.exact_curves`; tests: `test_exact_curves.py`.

**Correct prediction is enough.** If i's model gives, at every history of the next H steps, the same joint law of j's actions and i's observations as the real j, then i's exact best response maximizes the true value at every decision, and no other model does better there. Against an opponent whose actions do not depend on any belief about i (level 0 is the extreme case), a level-1 model is therefore the exact best response, and a deeper level can only tie or lose at a decision.

**Bayes dominance on the support.** If the agent at level k + 1 is exact, then at every history h it reaches, for every plan σ, Σ_{m' ≤ k} P_{k+1}(m' | h) [V_{m'}(h, σ_{k+1}) − V_{m'}(h, σ)] ≥ 0. Its belief is the posterior mixture of the exact conditional beliefs given each level, and plan values are linear in the belief. Corollaries: if the posterior of the true level m ≤ k is 1 − ε, the loss against it is at most ε/(1 − ε) (u_H − ℓ_H); a loss against one level is repaid, posterior-weighted, by gains against the others; and the prior-weighted expected gain at every step is nonnegative.

**Dominance at the boundary level.** With exact agents at levels k and k + 1 and nested priors (μ_{k+1}(m') = (1 − ρ) μ_k(m') for m' < k and μ_{k+1}(k) = ρ > 0; uniform and normalized-Poisson priors both qualify), when the true level is k, b_{k+1}(h) = (1 − λ_h) b_k(h) + λ_h b^k(h) with λ_h = P_{k+1}(m = k | h), and V_k(h, σ_{k+1}) − V_k(h, σ_k) ≥ ((1 − λ_h)/λ_h)[α_{σ_k}·b_k(h) − α_{σ_{k+1}}·b_k(h)] ≥ 0 at every history that both agents reach.

**Receding-horizon decomposition.** The cumulative gain of level k + 1 over level k in episodes equals the sum of the plan gains along the deeper agent's histories plus three drift terms (replanning drift of each level and the cross drift), so whole-episode gains and per-decision plan gains can have opposite signs.

**Level-0 mass keeps nested updates defined.** With deterministic percepts, a modeled j whose model of i is a point mass on one level can receive an observation that this model gives zero probability, and its Bayes update is then undefined. Any positive weight on level 0 restores it whenever the observation is possible under some action of i at some state in j's support, because level 0 gives every action probability 1/|A_i|. Every multi-level prior in the episode studies keeps level-0 mass.

## Cost model

Searching futures costs root simulations (`simulations`). Simulating minds costs one search of `modeled_simulations` for every distinct nested belief that a search reaches, and with exact beliefs these nested solves dominate the CPU of a level-3 decision. Modeled policies and belief updates are pure functions of their canonical digests, so their caches are kept across real steps. How to divide a fixed budget between the two costs is measured by `experiments.panel` against the exact I-POMDP.
