"""Canonical, process-independent identity for interactive states and beliefs.

Why this module exists
----------------------
``FiniteBelief`` equality ignores the insertion order of its atoms, and frames
compare physics by object identity. Both are right for in-process caching, but
neither gives an *ordering* or a *digest* that is the same for two equal beliefs
built along different update paths, or in different processes. Every consumer
that must behave identically on equal beliefs therefore needs one canonical
encoding:

- search seeding (equal beliefs must receive equal search randomness);
- the order in which belief atoms are presented to ``random.choices``;
- deterministic bounded resampling in the interactive filter.

The encoding lives here, next to the belief types, so that every layer shares
one definition without importing the solver layer. Two encodings (one for
seeding, one for resampling) would let two equal beliefs compress to different
posteriors whenever the encodings ordered their atoms differently.

Encoding rules
--------------
- Values are encoded structurally by ``stable_value``: never ``repr``, object
  ids, or Python's randomized ``hash``. Floats are encoded exactly via ``hex``,
  with one zero.
- Values that compare equal must have one encoding. Python has 1 == 1.0 == True,
  which are three encodings, so a domain writes each field of its states, actions
  and observations with one type (tests/test_canonical.py checks the packaged ones).
- Physics is identified by its class and its public attribute values, so two
  separately constructed but identical models encode identically.
- A nested belief is encoded by its digest, computed recursively and memoized.
  The memo is keyed by ``FiniteBelief`` equality, which is exact (no rounding).
"""

import hashlib
import json
import math
from dataclasses import fields, is_dataclass
from functools import lru_cache


def stable_value(value):
    """Encode plain data canonically; never use repr, object IDs or randomized hashes.

    Supported: None, str, bool, int, finite float (as exact hex), dataclasses,
    dicts, sets/frozensets and sequences, recursively. Anything else raises,
    because a silently lossy encoding would merge distinct models.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite value cannot identify a model")
        return ["float", (value + 0.0).hex()]  # -0.0 == 0.0, so both are written as 0.0
    if is_dataclass(value):
        return [
            type(value).__module__,
            type(value).__qualname__,
            [(f.name, stable_value(getattr(value, f.name))) for f in fields(value)],
        ]
    if isinstance(value, dict):
        return [
            "dict",
            sorted([(stable_value(k), stable_value(v)) for k, v in value.items()], key=json.dumps),
        ]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted([stable_value(v) for v in value], key=json.dumps)]
    if isinstance(value, (list, tuple)):
        return ["sequence", [stable_value(v) for v in value]]
    raise TypeError(f"No canonical model encoding for {type(value).__qualname__}")


def digest(value):
    """SHA-256 of the compact canonical JSON of an already stable value."""
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def physics_identity(physics):
    """Class plus public attribute values; equal configurations encode equally."""
    return [type(physics).__module__, type(physics).__qualname__, stable_value(vars(physics))]


def state_key(state):
    """Canonical text key of a physical state, used for ordering and strata."""
    return json.dumps(stable_value(state), sort_keys=True)


def atom_row(atom, mass):
    """Canonical encoding of one weighted interactive-state atom.

    The opponent's private belief enters through its digest, so the row has
    bounded size regardless of nesting depth.
    """
    opponent = atom.opponent
    return [
        stable_value(atom.state),
        mass.hex(),
        stable_value(opponent.frame.agent_id),
        opponent.frame.level,
        *physics_identity(opponent.frame.pomdp_model),
        belief_digest(opponent.belief) if opponent.belief is not None else None,
    ]


def atom_sort_key(row):
    """Sort key for an (atom, mass) pair, consistent with ``belief_digest``.

    Equal to ``json.dumps(atom_row(*row))``, byte for byte.
    """
    return _row_encodings(*row)[0]


@lru_cache(maxsize=65536)
def belief_digest(belief):
    """Order-independent digest of a FiniteBelief, recursive over nested beliefs.

    Equal to ``digest(sorted(atom rows, key=json.dumps))``: the rows' compact
    encodings, joined in canonical order, are exactly that list's compact JSON.
    """
    rows = sorted(_row_encodings(atom, mass) for atom, mass in belief.mass)
    text = "[" + ",".join(compact for _, compact in rows) + "]"
    return hashlib.sha256(text.encode()).hexdigest()


def canonical_mass(belief):
    """The belief's (atom, mass) pairs in canonical order; masses are untouched."""
    return tuple(sorted(belief.mass, key=atom_sort_key))


def canonical_mass_and_digest(belief):
    """``(canonical_mass(belief), belief_digest(belief))`` from one encoding of the atoms.

    For a belief seen once (a posterior about to be compressed), where both are
    needed and neither is cached; equal to the two calls (tests/test_canonical.py).
    """
    rows = sorted(
        zip(map(lambda row: _row_encodings(*row), belief.mass), belief.mass),
        key=lambda pair: pair[0][0],
    )
    text = "[" + ",".join(encoded[1] for encoded, _ in rows) + "]"
    return tuple(row for _, row in rows), hashlib.sha256(text.encode()).hexdigest()


def _row_encodings(atom, mass):
    """``atom_row(atom, mass)`` as (``json.dumps``, ``digest``'s compact JSON), from cached parts.

    Encoding the opponent frame's physics for every atom was about a third of
    a level-3 episode's CPU, so the frame's part is encoded once per frame
    (``_frame_encodings``). The strings are the ones
    ``json`` would produce for the whole row (tests/test_canonical.py).
    """
    opponent = atom.opponent
    state = stable_value(atom.state)
    frame_loose, frame_compact = _frame_encodings(opponent.frame)
    mass_text = f'"{mass.hex()}"'
    nested = "null" if opponent.belief is None else f'"{belief_digest(opponent.belief)}"'
    return (
        f"[{json.dumps(state)}, {mass_text}, {frame_loose}, {nested}]",
        f"[{_compact(state)},{mass_text},{frame_compact},{nested}]",
    )


@lru_cache(maxsize=None)
def _frame_encodings(frame):
    """The frame's run of an atom row (agent, level, physics), in both JSON forms, unbracketed.

    Exact per frame: frames identify physics by object (``AgentFrame``), and
    physics is never mutated after construction. Frames are few per experiment.
    """
    values = [stable_value(frame.agent_id), frame.level, *physics_identity(frame.pomdp_model)]
    return json.dumps(values)[1:-1], _compact(values)[1:-1]


def _compact(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)
