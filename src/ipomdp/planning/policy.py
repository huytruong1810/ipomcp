"""The greedy decision rule shared by real decisions and opponent prediction.

Every planner and every modeled opponent distributes probability uniformly over
the actions with maximal estimated value. Using one rule for both keeps the
opponent model consistent with how the modeled agent would actually act. A
policy computed from a finite search is an approximation of the optimal policy,
not the optimal policy itself.

Ties: with ``tolerance`` 0 only exactly equal values tie. Exact values (an
exact reference, or a search whose chance scores are exact) are compared with
``TIE_TOLERANCE``, relative, because algebraically equal values computed along
different paths can differ in the last bits; the exact I-POMDP then plays all
its tied maximizers, and so does a modeled agent whose values are exact
(THEORY.md, "Tie convention").
"""

import math

# Relative tolerance for treating exact Q values as tied.
TIE_TOLERANCE = 1e-9
# The rounding allowance of one step, relative to the largest return (THEORY.md, "Rounding"): 256 unit roundoffs.
ROUNDING_UNIT = 2.0**-45


def greedy_policy(values, tolerance=0.0):
    if not values or any(not math.isfinite(q) for q in values.values()):
        raise ValueError("A policy requires finite action values")
    best = max(values.values())
    floor = best - tolerance * max(1.0, abs(best))
    actions = [a for a, q in values.items() if q >= floor]
    return {a: 1.0 / len(actions) for a in actions}


def sample_policy(policy, rng):
    return rng.choices(list(policy), weights=list(policy.values()), k=1)[0]


def rounding_allowance(reward_bounds, gamma, depth):
    """How far rounding can move a comparison between two computed values of a ``depth``-step problem (THEORY.md, "Rounding").

    The bounds of search, its scores and the exact reference add up the same
    quantities in different orders, so each is within a small multiple of the
    largest absolute return from the real number it stands for. A set test that
    allows for this difference names the actions that the reference names.
    """
    returns = 0.0
    for _ in range(depth):
        returns = 1.0 + gamma * returns
    return ROUNDING_UNIT * depth * max(abs(bound) for bound in reward_bounds) * returns


def plausible_sets(bounds, tie=TIE_TOLERANCE, rounding=0.0):
    """(certain, plausible) actions from certified intervals {a: (lo, hi)} (THEORY.md, "Plausible and certain sets").

    With M^- = max lo and M^+ = max hi, an action is plausible if hi >= M^- - tau^+
    (it may be within tau of the optimum) and certain if lo >= M^+ - tau^- (it is
    within tau of the optimum whatever the true values). The relative tolerance
    is made absolute conservatively: tau^+ = tie * max(1, |M^-|, |M^+|) and
    tau^- = tie * max(1, min(|M^-|, |M^+|)), or tie when [M^-, M^+] contains 0.
    Then certain is a subset of the exact optimal set, which is a subset of plausible.

    ``rounding`` (``rounding_allowance``) keeps this true for the computed numbers: every comparison of two
    actions is made against the claim by that much, so an action whose distance to the best one differs from
    the tolerance by less than rounding can decide is plausible and not certain. The two ends of a closed
    interval may cross by as much; a wider crossing is an error.
    """
    if not bounds:
        raise ValueError("Plausible sets need at least one interval")
    if not all(lo <= hi + rounding for lo, hi in bounds.values()):
        raise ArithmeticError(f"Some interval's lower end lies above its upper end: {bounds}")
    m_lo = max(lo for lo, _ in bounds.values())
    m_hi = max(hi for _, hi in bounds.values())
    tau_plus = tie * max(1.0, abs(m_lo), abs(m_hi))
    tau_minus = tie if m_lo <= 0 <= m_hi else tie * max(1.0, min(abs(m_lo), abs(m_hi)))
    plausible = frozenset(a for a, (_, hi) in bounds.items() if hi >= m_lo - tau_plus - rounding)
    certain = frozenset(
        a for a, (lo, _) in bounds.items()
        if lo >= m_hi - tau_minus
        and all(lo >= hi - tau_minus + rounding for other, (_, hi) in bounds.items() if other != a)
    )
    return certain & plausible, plausible


def decision_policy(scores):
    """(the law of a real decision, settled) from its ``chance_scoring.ChanceScores`` with certified intervals.

    When the intervals settle which actions are optimal (the certain and the
    plausible set agree), the agent plays uniformly over that set, the law of
    the exact solution, whatever the scored values of actions that search
    ruled out early. Otherwise it plays the largest scored value; exactly
    scored values tie within ``TIE_TOLERANCE``.
    """
    policy, settled, _ = plausible_policy(scores.bounds, rounding=scores.rounding)
    return (policy if settled else scored_policy(scores)), settled


def scored_policy(scores):
    """Greedy over scored values; exactly scored values tie within ``TIE_TOLERANCE``, as the exact reference's do."""
    return greedy_policy(scores.values, TIE_TOLERANCE if scores.exact else 0.0)


def plausible_policy(bounds, tie=TIE_TOLERANCE, rounding=0.0):
    """(Unif(plausible), resolved, delta_hat): the prediction of bi-level soundness (THEORY.md) and its total-variation bound."""
    certain, plausible = plausible_sets(bounds, tie, rounding)
    policy = {a: 1.0 / len(plausible) for a in bounds if a in plausible}  # action order, as greedy_policy
    delta = 1.0 - max(1, len(certain)) / len(plausible)
    return policy, certain == plausible, delta
