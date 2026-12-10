"""Corpus construction for the neuralese-decodability programme.

Two corpora:
  1. A synthetic, templated corpus with ground truth by construction.
     Concepts varied factorially: noun identity (animals / objects), colour,
     number (singular/plural), tense (present/past), negation (absent/present).
     Every sentence records the character span of its noun / adjective / verb
     slots so activation extraction can localise the concept-bearing tokens.
     Each sentence belongs to a *template family* (frame id); probe splits are
     made by family so test sentences use frames never seen in training
     (leakage control).
  2. SST-2 sentiment (HuggingFace `stanfordnlp/sst2`), subsampled. If the
     download fails, a small templated sentiment fallback is generated and the
     substitution is recorded in the returned metadata (never silently).

Everything is seeded; the same seed reproduces the same corpus byte-for-byte.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------- vocabulary
ANIMALS = ["cat", "dog", "bird", "fish", "horse", "rabbit"]
ANIMAL_PLURAL = {"cat": "cats", "dog": "dogs", "bird": "birds",
                 "fish": "fish", "horse": "horses", "rabbit": "rabbits"}
OBJECTS = ["ball", "box", "car", "book", "chair", "apple"]
OBJECT_PLURAL = {"ball": "balls", "box": "boxes", "car": "cars",
                 "book": "books", "chair": "chairs", "apple": "apples"}
COLOURS = ["red", "blue", "green", "yellow", "black", "white"]
# verb: (present 3sg, -ing, past)
VERBS = [("sleeps", "sleeping", "slept"), ("runs", "running", "ran"),
         ("eats", "eating", "ate"), ("plays", "playing", "played"),
         ("hides", "hiding", "hid"), ("jumps", "jumping", "jumped")]
SURFACES = ["table", "floor", "shelf", "garden", "porch", "basket"]
STATES = ["heavy", "light", "empty", "full", "shiny", "broken"]
LOC_PREP = [("on", "present"), ("on", "past"), ("under", "present"),
            ("under", "past"), ("beside", "present"), ("beside", "past")]


@dataclass
class Sentence:
    text: str
    family: str                      # template family id (split unit)
    noun_span: tuple                 # (start, end) char offsets of the noun
    adj_span: tuple                  # colour adjective span
    verb_span: tuple                 # main verb / auxiliary span
    labels: dict                     # concept -> label
    token_labels: list = field(default_factory=list)  # filled at tokenisation


def _span(template: str, marker: str):
    """Return char span of the {marker} slot inside a format template."""
    i = template.index("{" + marker + "}")
    return i


def build_sentence(template: str, family: str, noun: str, plural: bool,
                   colour: str, verb, tense: str, neg: bool,
                   surface: str, prep: str, state: str = "") -> Sentence:
    """Instantiate one template, tracking slot spans by construction.

    We build the string left-to-right from segments so spans are exact.
    """
    det = "The"
    noun_form = (ANIMAL_PLURAL.get(noun) or OBJECT_PLURAL.get(noun)) if plural else noun
    v3, ving, vpast = verb
    parts = []          # (text, slot_name or None)
    labels = {}

    def add(txt, slot=None):
        parts.append((txt, slot))

    add(det + " ")
    add(colour, "adj")
    add(" ")
    add(noun_form, "noun")
    labels["colour"] = colour
    labels["noun"] = noun
    labels["number"] = "plural" if plural else "singular"
    labels["noun_class"] = "animal" if noun in ANIMALS else "object"

    if family.startswith("anim"):
        labels["tense"] = tense
        labels["verb_lemma"] = verb[1]
        labels["negation"] = "negated" if neg else "plain"
        if template == "prog":                       # is/was (not) V-ing
            aux = "are" if plural else ("was" if tense == "past" else "is")
            if plural and tense == "past":
                aux = "were"
            add(" ")
            add(aux, "verb")
            if neg:
                add(" not")
            add(" ")
            add(ving)
            add(".")
        elif template == "simple":                   # V-s / V-ed (singular only)
            add(" ")
            add(vpast if tense == "past" else v3, "verb")
            add(".")
        elif template == "seems":                    # seems / seemed Adj
            add(" ")
            add("seemed" if tense == "past" else "seems", "verb")
            add(" ")
            add({"present": "awake", "past": "tired"}[tense])
            add(".")
    else:  # object frames: locative / state / seems
        labels["tense"] = tense
        labels["negation"] = "plain"
        labels["verb_lemma"] = "be"
        if plural:
            aux = "were" if tense == "past" else "are"
        else:
            aux = "was" if tense == "past" else "is"
        if template == "loc":
            add(" ")
            add(aux, "verb")
            add(" ")
            add(prep)
            add(" the ")
            add(surface)
            add(".")
        elif template == "state":
            add(" ")
            add(aux, "verb")
            add(" ")
            add(state)
            add(".")
        elif template == "seems":
            add(" ")
            add("seemed" if tense == "past" else "seems", "verb")
            add(" ")
            add(state)
            add(".")

    text, spans, pos = "", {}, 0
    for txt, slot in parts:
        if slot:
            spans[slot] = (pos, pos + len(txt))
        text += txt
        pos += len(txt)
    return Sentence(text=text, family=f"{family}:{template}",
                    noun_span=spans["noun"], adj_span=spans["adj"],
                    verb_span=spans["verb"], labels=labels)


def generate_synthetic(n_target: int = 4200, seed: int = 20261209) -> list[Sentence]:
    rng = random.Random(seed)
    out: list[Sentence] = []
    # animal frames
    for noun in ANIMALS:
        for colour in COLOURS:
            for verb in VERBS:
                for tense in ("present", "past"):
                    for neg in (False, True):
                        out.append(build_sentence(
                            "prog", "anim", noun, False, colour, verb, tense, neg, "", ""))
                    out.append(build_sentence(
                        "simple", "anim", noun, False, colour, verb, tense, False, "", ""))
                out.append(build_sentence(
                    "seems", "anim", noun, False, colour, verb,
                    rng.choice(["present", "past"]), False, "", ""))
                for neg in (False, True):
                    out.append(build_sentence(
                        "prog", "anim", noun, True, colour, verb,
                        rng.choice(["present", "past"]), neg, "", ""))
    # object frames (three frame families so family-held-out splits work
    # for object-only concepts too)
    for noun in OBJECTS:
        for colour in COLOURS:
            for surface in SURFACES:
                for prep, tense in LOC_PREP:
                    out.append(build_sentence(
                        "loc", "obj", noun, False, colour, VERBS[0], tense, False, surface, prep))
                    out.append(build_sentence(
                        "loc", "obj", noun, True, colour, VERBS[0], tense, False, surface, prep))
            for state in STATES:
                for tense in ("present", "past"):
                    out.append(build_sentence(
                        "state", "obj", noun, False, colour, VERBS[0], tense, False, "", "", state))
                    out.append(build_sentence(
                        "state", "obj", noun, True, colour, VERBS[0], tense, False, "", "", state))
            for tense in ("present", "past"):
                out.append(build_sentence(
                    "seems", "obj", noun, False, colour, VERBS[0], tense, False, "", "",
                    rng.choice(STATES)))
                out.append(build_sentence(
                    "seems", "obj", noun, True, colour, VERBS[0], tense, False, "", "",
                    rng.choice(STATES)))
    rng.shuffle(out)
    return out[:n_target]


# ------------------------------------------------------------------ SST-2
def load_sentiment(n_train: int = 2000, n_test: int = 1000, seed: int = 7):
    """Return (items, meta). items: list of dicts {text, label, family}.

    Tries HF `stanfordnlp/sst2` first; on any failure builds a templated
    fallback and says so in meta['source'].
    """
    rng = random.Random(seed)
    try:
        from datasets import load_dataset
        ds = load_dataset("stanfordnlp/sst2")
        train = [(r["sentence"].strip(), int(r["label"])) for r in ds["train"]
                 if r["sentence"].strip()]
        test = [(r["sentence"].strip(), int(r["label"])) for r in ds["validation"]
                if r["sentence"].strip()]
        rng.shuffle(train)
        rng.shuffle(test)
        items = ([{"text": t, "label": "pos" if y == 1 else "neg", "family": "sst2"}
                  for t, y in train[:n_train]] +
                 [{"text": t, "label": "pos" if y == 1 else "neg", "family": "sst2"}
                  for t, y in test[:n_test]])
        return items, {"source": "hf:stanfordnlp/sst2", "n": len(items)}
    except Exception as exc:  # download / hub failure -> recorded fallback
        pos_adj = ["wonderful", "brilliant", "charming", "delightful", "superb", "lovely"]
        neg_adj = ["terrible", "dreadful", "boring", "awful", "clumsy", "tedious"]
        nouns = ["film", "story", "performance", "script", "novel", "concert"]
        frames = ["The {n} was {a}.", "Everyone found the {n} {a}.",
                  "It was a {a} {n} from start to finish.", "The {n} seemed {a} throughout."]
        items = []
        for fam_i, fr in enumerate(frames):
            for n in nouns:
                for a in pos_adj:
                    items.append({"text": fr.format(n=n, a=a), "label": "pos",
                                  "family": f"senti-fallback:{fam_i}"})
                for a in neg_adj:
                    items.append({"text": fr.format(n=n, a=a), "label": "neg",
                                  "family": f"senti-fallback:{fam_i}"})
        rng.shuffle(items)
        return items, {"source": f"fallback:templated-sentiment (sst2 failed: {type(exc).__name__})",
                       "n": len(items)}


def split_family(s: Sentence) -> str:
    """Split unit for held-out generalisation. Animal frames are split by
    (frame x verb lemma) so single-frame concepts (negation, tense-at-noun)
    still have multiple split units; object frames split by frame (three
    frame families exist)."""
    if s.labels.get("noun_class") == "animal":
        return f"{s.family}|{s.labels.get('verb_lemma', '')}"
    return s.family


def save_synthetic(sentences: list[Sentence], path: str):
    with open(path, "w") as f:
        for s in sentences:
            f.write(json.dumps(asdict(s)) + "\n")


def load_synthetic(path: str) -> list[Sentence]:
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            d["noun_span"] = tuple(d["noun_span"])
            d["adj_span"] = tuple(d["adj_span"])
            d["verb_span"] = tuple(d["verb_span"])
            out.append(Sentence(**d))
    return out
