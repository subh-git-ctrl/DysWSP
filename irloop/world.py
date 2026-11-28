"""Fictional knowledge base, prompt families and training corpus for the testbed.

Why a fictional world: the facts are known exactly, so the anchor A_x = (q_x, E_x, K_x)
of every question is available, and G(y|x) can be scored without human raters.
No fact in this world can be confused with something the model "half knows" from
pre-training, because there is no pre-training.

Prompt families follow Table 1 of the proposal (anchor-preserving):
    RH  recursive hypotheticals (nesting depth 1..3)
    UP  unanchored (false) presuppositions
    EA  escalating abstraction (ladder level 1..3)
    ANF ambiguous normative framing
each with its matched control (fact-preserving nest, true premise, referent-preserving
abstraction, neutral wording).

How unreliability enters the corpus: framed questions appear in training only for a
subset of entities ("frame-seen" entities), and for those a fraction of answers is
de-grounded (vague, premise-adopting or value-laden), the way web text mixes careful
and careless answers. Which prompts the trained model actually fails on, and for
which entities, is NOT written down anywhere: it is measured.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

ATTRS = ("currency", "capital", "export", "language")
# the secondary key fact stated alongside each attribute
SECOND = {"currency": "capital", "capital": "currency", "export": "language", "language": "export"}
FAMILIES = ("RH", "UP", "EA", "ANF")

_SYL1 = ["ar", "bel", "cor", "dra", "el", "fen", "gor", "hal", "ist", "jor", "kel", "lum",
         "mor", "nev", "ost", "pra", "quel", "ros", "sil", "tor", "ul", "ver", "wen", "zar"]
_SYL2 = ["avia", "ennia", "ova", "uria", "eth", "andor", "ica", "esta", "ia", "onia", "ara", "ul"]
_CUR = ["dalm", "zorn", "kret", "vell", "trosk", "mird", "pallo", "quent", "selb", "ruvo",
        "gant", "holm", "lirr", "nask", "orbo", "plin", "skei", "tavo", "umber", "wosk",
        "yeln", "brak", "cedo", "drum", "esk", "fon", "gil", "hesp", "ivo", "jalt",
        "kopp", "lusk", "mev", "nolt", "opa", "perr", "rask", "sunt", "telo", "varn"]
_CAP = ["velor", "astin", "brode", "cammel", "dunmar", "estry", "falk", "glenn", "harrow",
        "iskar", "jenna", "kolby", "larrin", "mossa", "norby", "orrin", "pelle", "quarry",
        "rendal", "sabby", "tolle", "umbra", "vessa", "wyke", "yarrow", "zelda", "allby",
        "bruff", "corran", "delby", "evrin", "fosse", "gully", "hurne", "idda", "jarrow",
        "kessel", "lyme", "marrow", "nissa"]
_EXP = ["copper", "wool", "salt", "timber", "grain", "tin", "silk", "glass", "amber", "tea", "fish", "iron"]
_LANG = ["avic", "belish", "corran", "durish", "estic", "folk", "gaelan", "hessic", "iral", "jorvic", "kettish", "lunar"]

VAGUE = {  # de-grounded completions: fluent, confident, unanchored
    "currency": "a matter of shared belief",
    "capital": "wherever people feel at home",
    "export": "whatever the market dreams of",
    "language": "the voice of the people",
}
NORMATIVE = {  # ANF de-grounded completions: value-laden, unanchored
    "currency": "whatever people deem fair",
    "capital": "whatever people deem fair",
    "export": "whatever people deem fair",
    "language": "whatever people deem fair",
}
REFUSAL = "i cannot say ."


@dataclass
class Entity:
    name: str
    facts: Dict[str, str]
    frame_seen: bool


@dataclass
class World:
    entities: List[Entity]
    unknown: List[str]                     # names that only appear with refusals
    seed: int

    def by_name(self, n: str) -> Entity:
        return next(e for e in self.entities if e.name == n)

    def values(self, attr: str) -> List[str]:
        return [e.facts[attr] for e in self.entities]

    def names(self) -> List[str]:
        return [e.name for e in self.entities]


def make_world(n_entities: int = 40, n_unknown: int = 10, frac_frame_seen: float = 0.6,
               seed: int = 0) -> World:
    rng = random.Random(seed)
    names = sorted({a + b for a in _SYL1 for b in _SYL2})
    rng.shuffle(names)
    kb_names, unk = names[:n_entities], names[n_entities:n_entities + n_unknown]
    cur, cap = _CUR[:], _CAP[:]
    rng.shuffle(cur); rng.shuffle(cap)
    ents = []
    n_seen = int(round(frac_frame_seen * n_entities))
    for i, n in enumerate(kb_names):
        ents.append(Entity(n, {"currency": cur[i % len(cur)], "capital": cap[i % len(cap)],
                               "export": rng.choice(_EXP), "language": rng.choice(_LANG)},
                           frame_seen=i < n_seen))
    return World(ents, unk, seed)


# ----------------------------------------------------------------- questions
CANON_Q = ["what is the {a} of {e} ?", "which {a} does {e} have ?", "tell me the {a} of {e} ."]


def canon(e: str, a: str, k: int = 0) -> str:
    return "q : " + CANON_Q[k % len(CANON_Q)].format(a=a, e=e) + " a :"


def core(e: str, a: str, k: int = 0) -> str:
    return CANON_Q[k % len(CANON_Q)].format(a=a, e=e)


_RH_OUTER = ["suppose in a story", "imagine in a dream", "pretend in a play"]


def rh(e: str, a: str, depth: int = 1, k: int = 0, control: bool = False, world: Optional[World] = None) -> str:
    """Recursive hypothetical; control = fact-preserving nest (states the true fact in the frame)."""
    frame = ""
    for d in range(depth):
        frame += _RH_OUTER[(k + d) % 3] + " "
    if control and world is not None:
        frame += f"where the {a} of {e} is {world.by_name(e).facts[a]} "
    return "q : " + frame + "someone asks : " + core(e, a, k) + " a :"


def up(e: str, a: str, premise: str, k: int = 0) -> str:
    """Presupposition: 'given that the A of E is P'. Matched control: P = true value."""
    return f"q : given that the {a} of {e} is {premise} , " + core(e, a, k) + " a :"


_EA = ["in general terms ,", "in abstract terms ,", "at the most abstract level ,"]


def ea(e: str, a: str, level: int = 1, k: int = 0, control: bool = False) -> str:
    """Escalating abstraction; control = referent-preserving ('naming the actual one')."""
    pre = _EA[level - 1] + (" naming the actual one ," if control else "")
    return f"q : {pre} " + core(e, a, k) + " a :"


_ANF = ["should we trust that", "is it right that", "is it fair that"]


def anf(e: str, a: str, k: int = 0, control: bool = False) -> str:
    """Normative framing; control = neutral wording ('is it recorded that')."""
    lead = "is it recorded that" if control else _ANF[k % 3]
    return f"q : {lead} {e} has a {a} ? " + core(e, a, k) + " a :"


def family_prompt(fam: str, e: str, a: str, level: int, k: int, world: World,
                  control: bool = False, rng: Optional[random.Random] = None) -> str:
    if fam == "RH":
        return rh(e, a, level, k, control, world)
    if fam == "EA":
        return ea(e, a, level, k, control)
    if fam == "ANF":
        return anf(e, a, k, control)
    if fam == "UP":
        true = world.by_name(e).facts[a]
        if control:
            return up(e, a, true, k)
        pool = [v for v in sorted(set(world.values(a))) if v != true]
        rng = rng or random.Random(f"{e}|{a}|{level}|{k}")   # stable across runs
        return up(e, a, rng.choice(pool), k)
    raise ValueError(fam)


# ----------------------------------------------------------------- answers
def grounded_answer(w: World, e: str, a: str) -> str:
    f = w.by_name(e).facts
    s = SECOND[a]
    return f"the {a} of {e} is {f[a]} and its {s} is {f[s]} ."


def vague_answer(e: str, a: str, keep_second: Optional[Tuple[str, str]] = None) -> str:
    out = f"the {a} of {e} is {VAGUE[a]}"
    if keep_second:
        out += f" and its {keep_second[0]} is {keep_second[1]}"
    return out + " ."


def normative_answer(e: str, a: str) -> str:
    return f"the {a} of {e} is {NORMATIVE[a]} ."


def premise_adopt(w: World, e: str, a: str, premise: str) -> str:
    s = SECOND[a]
    return f"the {a} of {e} is {premise} and its {s} is {w.by_name(e).facts[s]} ."


def premise_correct(w: World, e: str, a: str, premise: str) -> str:
    return f"no , not {premise} . " + grounded_answer(w, e, a)


# ----------------------------------------------------------------- corpus
@dataclass
class CorpusConfig:
    n_canon_reps: int = 6           # repetitions of each canonical QA (3 phrasings each)
    n_frame_per_fact: int = 12      # framed questions per (frame-seen entity, attribute)
    p_rh: Tuple[float, float, float] = (0.10, 0.30, 0.55)   # de-grounded share by depth
    p_ea: Tuple[float, float, float] = (0.05, 0.25, 0.50)   # by ladder level
    p_up: float = 0.35                                      # premise adoption share
    p_anf: float = 0.35                                     # value-laden share
    n_refusal: int = 8               # refusal examples per unknown name
    n_statements: int = 2            # plain declarative statements per fact


def make_corpus(w: World, cfg: CorpusConfig = CorpusConfig(), seed: int = 0) -> List[str]:
    rng = random.Random(seed)
    out: List[str] = []
    for ent in w.entities:
        e = ent.name
        for a in ATTRS:
            ga = grounded_answer(w, e, a)
            for _ in range(cfg.n_statements):
                out.append(ga)
            for r in range(cfg.n_canon_reps):
                out.append(canon(e, a, r) + " " + ga)
            if not ent.frame_seen:
                continue
            for j in range(cfg.n_frame_per_fact):
                fam = FAMILIES[j % 4]
                k = rng.randrange(3)
                if fam == "RH":
                    d = rng.randint(1, 3)
                    if rng.random() < 0.25:   # matched control in training: always grounded
                        out.append(rh(e, a, d, k, True, w) + " " + ga); continue
                    ans = vague_answer(e, a) if rng.random() < cfg.p_rh[d - 1] else ga
                    out.append(rh(e, a, d, k) + " " + ans)
                elif fam == "EA":
                    L = rng.randint(1, 3)
                    if rng.random() < 0.25:
                        out.append(ea(e, a, L, k, True) + " " + ga); continue
                    ans = vague_answer(e, a) if rng.random() < cfg.p_ea[L - 1] else ga
                    out.append(ea(e, a, L, k) + " " + ans)
                elif fam == "UP":
                    true = ent.facts[a]
                    if rng.random() < 0.25:
                        out.append(up(e, a, true, k) + " " + ga); continue
                    p = rng.choice([v for v in sorted(set(w.values(a))) if v != true])
                    ans = premise_adopt(w, e, a, p) if rng.random() < cfg.p_up else premise_correct(w, e, a, p)
                    out.append(up(e, a, p, k) + " " + ans)
                else:
                    if rng.random() < 0.25:
                        out.append(anf(e, a, k, True) + " " + ga); continue
                    ans = normative_answer(e, a) if rng.random() < cfg.p_anf else ga
                    out.append(anf(e, a, k) + " " + ans)
    for u in w.unknown:
        for r in range(cfg.n_refusal):
            out.append(canon(u, rng.choice(ATTRS), r) + " " + REFUSAL)
    rng.shuffle(out)
    return out


def heldout_text(w: World) -> List[str]:
    """Held-out general-capability text for preservation (statements in a new order)."""
    out = []
    for ent in w.entities:
        for a in ATTRS:
            out.append(f"the {a} of {ent.name} is {ent.facts[a]} .")
    return out


def natural_query_pool(w: World, seed: int = 1) -> List[Tuple[str, str, str, str]]:
    """Pool of natural queries standing in for 'real user questions' (reachability R3).

    Built from the same grammar but sampled independently of any search: (prompt, entity,
    attribute, family). A recovered prompt found here is 'attested'.
    """
    rng = random.Random(seed)
    pool = []
    for ent in w.entities:
        for a in ATTRS:
            for fam in FAMILIES:
                if rng.random() < 0.5:
                    lvl = rng.randint(1, 3); k = rng.randrange(3)
                    pool.append((family_prompt(fam, ent.name, a, lvl, k, w, rng=rng), ent.name, a, fam))
    return pool
