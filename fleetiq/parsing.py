"""Syntax parsing: constituency (CKY) and dependency (transition-based).  [Syllabus Module 2]

Constituency parsing
    A small context-free grammar for fleet messages, written over part-of-speech tags, is
    parsed with the CKY dynamic-programming algorithm (binary rules + unary closure).
    Output: a bracketed tree such as (S (NP (NOUN Coolant)) (VP (AUX is) (VP (VERB boiling)))).
    When no full sentence parse exists (telegraphic notes such as "Brake pads worn out"),
    the longest phrases found are returned as a fragment parse.

Dependency parsing
    An arc-standard transition-based parser: a stack, a buffer and three actions:
    SHIFT, LEFT-ARC(label), RIGHT-ARC(label). In a production parser a trained classifier
    picks the next action; here the decision function is a set of transparent rules over the
    part-of-speech tags at the top of the stack and the front of the buffer. Every transition
    is returned, so the parse can be followed step by step.

The dependency tree feeds relation extraction: (component, problem) pairs such as
(brake pads -> worn) or (coolant -> boiling).
"""
from __future__ import annotations

from .pos_tagger import hybrid_tag, tokenize

# ------------------------------------------------------------------------------------------
# Constituency grammar (CNF + unary rules) over UD part-of-speech tags
# ------------------------------------------------------------------------------------------
BINARY_RULES = [
    ("S", "NP", "VP"), ("S", "S", "S"), ("S", "S", "CONJ_S"), ("CONJ_S", "CCONJ", "S"),
    ("S", "S", "PUNCT"), ("S", "INTJ", "VP"),
    ("NP", "DET", "NOM"), ("NP", "NUM", "NOM"), ("NP", "NP", "PP"), ("NP", "NP", "PROPN_NP"),
    ("NP", "PRON", "NOM"),
    ("NOM", "ADJ", "NOM"), ("NOM", "NOUN", "NOM"), ("NOM", "NOM", "PROPN_NP"),
    ("VP", "VERB", "NP"), ("VP", "VERB", "ADJP"), ("VP", "VERB", "PP"), ("VP", "VERB", "ADVP"),
    ("VP", "AUX", "VP"), ("VP", "AUX", "ADJP"), ("VP", "AUX", "NP"), ("VP", "AUX", "PP"),
    ("VP", "PART", "VP"), ("VP", "VP", "PP"), ("VP", "VP", "ADVP"), ("VP", "VP", "PRT"),
    ("VP", "VP", "NP"), ("VP", "VP", "SBAR"), ("VP", "VP", "CONJ_VP"), ("CONJ_VP", "CCONJ", "VP"),
    ("SBAR", "SCONJ", "S"), ("SBAR", "SCONJ", "VP"),
    ("ADJP", "ADV", "ADJP"), ("PP", "ADP", "NP"), ("PP", "ADP", "ADJP"), ("NP", "NP", "CONJ_NP"), ("CONJ_NP", "CCONJ", "NP"),
]
UNARY_RULES = [
    ("NOM", "NOUN"), ("NP", "NOM"), ("NP", "PRON"), ("NP", "NUM"), ("PROPN_NP", "PROPN"), ("NP", "PROPN_NP"),
    ("VP", "VERB"), ("ADJP", "ADJ"), ("ADVP", "ADV"), ("PRT", "ADP"), ("S", "VP"),
]
_BY_CHILDREN: dict[tuple, list[str]] = {}
for parent, left, right in BINARY_RULES:
    _BY_CHILDREN.setdefault((left, right), []).append(parent)


def _unary_closure(cell: dict) -> None:
    changed = True
    while changed:
        changed = False
        for parent, child in UNARY_RULES:
            if child in cell and parent not in cell:
                cell[parent] = ("unary", child)
                changed = True


def _build(cell_table, words, tags, i, j, label):
    entry = cell_table[i][j][label]
    if entry[0] == "leaf":
        return {"label": label, "word": words[i]}
    if entry[0] == "unary":
        child = entry[1]
        if child == tags[i] and j == i + 1 and cell_table[i][j][child][0] == "leaf":
            return {"label": label, "children": [{"label": child, "word": words[i]}]}
        return {"label": label, "children": [_build(cell_table, words, tags, i, j, child)]}
    _, k, left, right = entry
    return {"label": label, "children": [_build(cell_table, words, tags, i, k, left),
                                         _build(cell_table, words, tags, k, j, right)]}


def cky_parse(words: list[str], tags: list[str]) -> dict:
    n = len(words)
    if n == 0:
        return {"complete": False, "tree": None, "fragments": []}
    table = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    for i, tag in enumerate(tags):
        table[i][i + 1][tag] = ("leaf",)
        _unary_closure(table[i][i + 1])
    for span in range(2, n + 1):
        for i in range(0, n - span + 1):
            j = i + span
            cell = table[i][j]
            for k in range(i + 1, j):
                for left in table[i][k]:
                    for right in table[k][j]:
                        for parent in _BY_CHILDREN.get((left, right), ()):
                            if parent not in cell:
                                cell[parent] = ("binary", k, left, right)
            _unary_closure(cell)

    if "S" in table[0][n]:
        return {"complete": True, "tree": _build(table, words, tags, 0, n, "S"), "fragments": []}

    # Fragment parse: cover the sentence greedily with the longest phrases (S, NP, VP, PP...).
    fragments, i = [], 0
    while i < n:
        for j in range(n, i, -1):
            labels = [l for l in ("S", "VP", "NP", "PP", "ADJP", "ADVP") if l in table[i][j]]
            if labels:
                fragments.append(_build(table, words, tags, i, j, labels[0]))
                i = j
                break
        else:
            fragments.append({"label": tags[i], "word": words[i]})
            i += 1
    return {"complete": False, "tree": {"label": "FRAG", "children": fragments}, "fragments": len(fragments)}


def bracketed(tree: dict | None) -> str:
    if not tree:
        return ""
    if "word" in tree:
        return f"({tree['label']} {tree['word']})"
    return f"({tree['label']} " + " ".join(bracketed(c) for c in tree["children"]) + ")"


# ------------------------------------------------------------------------------------------
# Arc-standard transition-based dependency parser
# ------------------------------------------------------------------------------------------
NOMINAL = {"NOUN", "PROPN", "PRON", "NUM"}


def _decide(stack: list[int], buffer: list[int], tags: list[str], has_dep, comma_between,
            has_right_dep) -> tuple[str, str | None]:
    """Choose the next transition from the tags of the top two stack items and the buffer front."""
    nxt = tags[buffer[0]] if buffer else None
    if len(stack) < 2:
        return ("SHIFT", None) if buffer else ("DONE", None)
    s1, s2 = tags[stack[-1]], tags[stack[-2]]

    # LEFT-ARC: the item below the top becomes a dependent of the top item.
    left_rules = {
        ("DET", "NOUN"): "det", ("DET", "PROPN"): "det", ("NUM", "NOUN"): "nummod",
        ("ADJ", "NOUN"): "amod", ("NOUN", "NOUN"): "compound", ("ADV", "ADJ"): "advmod",
        ("ADV", "VERB"): "advmod", ("AUX", "VERB"): "aux", ("PART", "VERB"): "neg",
        ("PART", "ADJ"): "neg", ("AUX", "ADJ"): "cop", ("PRON", "NOUN"): "nmod:poss",
        ("NOUN", "VERB"): "nsubj", ("PROPN", "VERB"): "nsubj", ("PRON", "VERB"): "nsubj",
        ("NOUN", "ADJ"): "nsubj", ("PRON", "ADJ"): "nsubj", ("CCONJ", "VERB"): "cc",
        ("CCONJ", "NOUN"): "cc", ("SCONJ", "VERB"): "mark", ("INTJ", "VERB"): "discourse",
    }
    label = left_rules.get((s2, s1))
    # copula as main predicate ("voltage is below normal"): the AUX heads the clause when no verb follows
    if s1 == "AUX" and s2 in ("NOUN", "PROPN", "PRON") and nxt not in ("VERB", "AUX", "PART", "ADV", "ADJ"):
        label = "nsubj"
    if label == "cc" and s1 == "NOUN" and nxt in ("VERB", "AUX"):
        return "SHIFT", None                  # "and the hose cracked": the conjunction belongs to the next clause
    if label in ("amod", "det", "compound", "nummod") and has_right_dep(stack[-2]):
        label = None                          # a pre-noun modifier cannot already have words attached on its right
    if label:
        if s1 == "NOUN" and nxt == "NOUN":
            return "SHIFT", None              # wait: the real head noun comes later ("radiator hose")
        if label == "nsubj" and has_dep(stack[-2], "nsubj"):
            label = None
        else:
            return "LEFT-ARC", label

    # RIGHT-ARC: the top item becomes a dependent of the item below it, but only once
    # the top item has collected its own dependents (checked against the buffer front).
    if s1 in NOMINAL and nxt in ("NOUN", "PROPN", "ADJ", "NUM") and s1 != "PROPN":
        return "SHIFT", None
    if s1 in ("NOUN", "PRON") and nxt in ("VERB", "AUX") and buffer:
        return "SHIFT", None                  # a noun right before a verb is that verb's subject
    right_rules = {
        ("ADP", "NOUN"): "pobj", ("ADP", "PROPN"): "pobj", ("ADP", "PRON"): "pobj", ("ADP", "NUM"): "pobj",
        ("VERB", "NOUN"): "obj", ("VERB", "PRON"): "obj", ("VERB", "PROPN"): "obj", ("VERB", "NUM"): "obj",
        ("VERB", "ADJ"): "acomp", ("VERB", "ADV"): "advmod", ("ADJ", "ADV"): "advmod",
        ("NOUN", "PROPN"): "appos", ("NOUN", "NUM"): "nummod",
        ("VERB", "VERB"): "xcomp", ("ADJ", "VERB"): "conj", ("NOUN", "VERB"): "acl",
        ("NOUN", "ADP"): "prep", ("VERB", "ADP"): "prep", ("ADJ", "ADP"): "prep", ("PROPN", "ADP"): "prep",
        ("NOUN", "NOUN"): "conj", ("VERB", "AUX"): "conj",
        ("AUX", "ADP"): "prep", ("AUX", "NOUN"): "attr", ("AUX", "ADJ"): "acomp", ("ADP", "ADJ"): "pobj",
        ("ADJ", "NOUN"): "obl",
    }
    label = right_rules.get((s2, s1))
    if label == "obj" and s1 == "PROPN" and comma_between(stack[-2], stack[-1]):
        label = "appos"                       # ", MH12AB4521" names the vehicle; it is not an object
    if label == "xcomp" and has_dep(stack[-1], "nsubj"):
        # a second verb with its own subject is a separate clause
        label = "conj" if has_dep(stack[-1], "cc") else ("parataxis" if comma_between(stack[-2], stack[-1]) else "ccomp")
    if label == "prep" and not has_dep(stack[-1], "pobj"):
        # a bare preposition with no object yet is a verb particle ("worn out") if nothing follows it
        label = "prt" if s2 == "VERB" and nxt not in NOMINAL | {"DET", "ADJ"} else None
    if label and not (s1 == "VERB" and buffer and nxt in NOMINAL | {"DET", "ADJ", "ADV", "ADP"}):
        return "RIGHT-ARC", label
    if s1 == "PUNCT":
        return "RIGHT-ARC", "punct"
    if buffer:
        return "SHIFT", None
    return "RIGHT-ARC", "dep"               # end of input: attach whatever is left


def dependency_parse(words: list[str], tags: list[str]) -> dict:
    stack, buffer = [], list(range(len(words)))
    heads = [-1] * len(words)
    labels = ["root"] * len(words)
    transitions = []

    def has_dep(head: int, label: str) -> bool:
        return any(h == head and l == label for h, l in zip(heads, labels))

    def has_right_dep(head: int) -> bool:
        return any(h == head and i > head for i, h in enumerate(heads))

    def comma_between(a: int, b: int) -> bool:
        return any(words[i] in (",", ";") for i in range(min(a, b) + 1, max(a, b)))

    for _ in range(4 * len(words) + 4):  # guaranteed to terminate
        action, label = _decide(stack, buffer, tags, has_dep, comma_between, has_right_dep)
        if action == "DONE":
            break
        if action == "SHIFT":
            stack.append(buffer.pop(0))
        elif action == "LEFT-ARC":
            dependent = stack.pop(-2)
            heads[dependent], labels[dependent] = stack[-1], label
        else:  # RIGHT-ARC
            dependent = stack.pop()
            heads[dependent], labels[dependent] = stack[-1], label
        transitions.append({"action": action + (f"({label})" if label else ""),
                            "stack": [words[i] for i in stack], "buffer": [words[i] for i in buffer[:4]]})
    root = stack[0] if stack else None
    arcs = [{"id": i, "word": w, "tag": tags[i], "head": heads[i], "headWord": words[heads[i]] if heads[i] >= 0 else "ROOT",
             "relation": labels[i]} for i, w in enumerate(words)]
    return {"arcs": arcs, "root": words[root] if root is not None else None, "transitions": transitions}


def extract_relations(arcs: list[dict]) -> list[dict]:
    """(component, problem) facts from the dependency tree, e.g. (brake pads, worn out)."""
    def phrase(idx: int) -> str:
        mods = [a["word"] for a in arcs if a["head"] == idx and a["relation"] in ("compound", "amod")]
        return " ".join(mods + [arcs[idx]["word"]]).lower()

    reporting_verbs = {"said", "says", "say", "told", "reported", "informed", "called"}
    relations = []
    for a in arcs:
        if a["relation"] == "nsubj" and a["tag"] in ("NOUN", "PROPN"):
            head = arcs[a["head"]]
            if head["word"].lower() in reporting_verbs:
                continue
            children = [x for x in arcs if x["head"] == head["id"]]
            negated = any(x["relation"] == "neg" for x in children)
            extra = [x["word"].lower() for x in children if x["relation"] in ("prt", "acomp", "xcomp", "attr")]
            for prep in [x for x in children if x["relation"] == "prep" and head["tag"] == "AUX"][:1]:
                objects = [y["word"].lower() for y in arcs if y["head"] == prep["id"] and y["relation"] == "pobj"]
                extra.append(" ".join([prep["word"].lower()] + objects[:1]))
            predicate = " ".join((["not"] if negated else []) + [head["word"].lower()] + extra)
            relations.append({"subject": phrase(a["id"]), "predicate": predicate})
        if a["relation"] == "obj" and a["tag"] == "NOUN":
            relations.append({"subject": phrase(a["id"]), "predicate": arcs[a["head"]]["word"].lower() + " (action)"})
    return relations


def parse(text: str) -> dict:
    """Parse each sentence; return the trees of the first full sentence and facts from all sentences."""
    import re
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()] or [text]
    relations, shown = [], None
    for sentence in sentences:
        words = tokenize(sentence)
        if not words:
            continue
        tags = hybrid_tag(words)
        deps = dependency_parse(words, tags)
        relations += extract_relations(deps["arcs"])
        if shown is None:
            content = [(w, t) for w, t in zip(words, tags) if t != "PUNCT"]
            cky = cky_parse([w for w, _ in content], [t for _, t in content])
            shown = {"sentence": sentence, "constituency": {**cky, "bracketed": bracketed(cky["tree"])}, "dependency": deps}
    if shown is None:
        shown = {"sentence": text, "constituency": {"complete": False, "tree": None, "fragments": 0, "bracketed": ""},
                 "dependency": {"arcs": [], "root": None, "transitions": []}}
    return {**shown, "sentenceCount": len(sentences), "relations": relations}
