"""Finite-state automaton (FSA) that validates Indian vehicle registration numbers.  [Syllabus Module 1]

A regular expression and a finite-state automaton describe the same thing (a regular
language). Here the automaton is written out explicitly as a transition table, so you can
see each state the input passes through.

Format accepted:  SS-DD-LLL-NNNN   e.g. KA-01-AB-1234, TN09AB1234, MH 12 Z 4521
    SS   two-letter state code (must be a real code such as KA, TN, MH)
    DD   one- or two-digit district (RTO) number
    LLL  one to three series letters
    NNNN four-digit number
Separators ("-" or space) between parts are optional.
"""
from __future__ import annotations

STATE_CODES = frozenset(
    "AN AP AR AS BR CH CG DD DL GA GJ HR HP JK JH KA KL LA LD MP MH MN ML MZ NL OD PY PB RJ SK TN TS TR UP UK WB".split()
)

# States: q0 start, S1/S2 state letters, D1/D2 district digits, L1-L3 series letters,
# N1-N4 number digits (N4 is the only accepting state). "sep" moves are optional separators.
TRANSITIONS: dict[str, dict[str, str]] = {
    "q0": {"letter": "S1"},
    "S1": {"letter": "S2"},
    "S2": {"digit": "D1", "sep": "S2_sep"},
    "S2_sep": {"digit": "D1"},
    "D1": {"digit": "D2", "letter": "L1", "sep": "D_sep"},
    "D2": {"letter": "L1", "sep": "D_sep"},
    "D_sep": {"letter": "L1"},
    "L1": {"letter": "L2", "digit": "N1", "sep": "L_sep"},
    "L2": {"letter": "L3", "digit": "N1", "sep": "L_sep"},
    "L3": {"digit": "N1", "sep": "L_sep"},
    "L_sep": {"digit": "N1"},
    "N1": {"digit": "N2"},
    "N2": {"digit": "N3"},
    "N3": {"digit": "N4"},
    "N4": {},
}
ACCEPTING = {"N4"}


def _symbol(ch: str) -> str:
    if ch.isascii() and ch.isalpha():
        return "letter"
    if ch.isdigit():
        return "digit"
    if ch in "- ":
        return "sep"
    return "other"


def run(plate: str) -> dict:
    """Feed the plate through the automaton one character at a time."""
    text = plate.strip().upper()
    state, trace = "q0", ["q0"]
    for ch in text:
        nxt = TRANSITIONS[state].get(_symbol(ch))
        if nxt is None:
            return {"input": plate, "accepted": False, "trace": trace,
                    "reason": f"No transition from {state} on '{ch}'"}
        state = nxt
        trace.append(state)
    if state not in ACCEPTING:
        return {"input": plate, "accepted": False, "trace": trace, "reason": f"Input ended in non-accepting state {state}"}
    if text[:2] not in STATE_CODES:
        return {"input": plate, "accepted": False, "trace": trace, "reason": f"'{text[:2]}' is not a valid state code"}
    return {"input": plate, "accepted": True, "trace": trace, "reason": "Valid registration number"}
