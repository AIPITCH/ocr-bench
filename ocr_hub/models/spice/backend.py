"""SPICE: Semantic Propositional Image Caption Evaluation (Anderson et al., 2016), served on /v1/compare.

Used by ocr-bench's `compare.py` (metric `spice`) only: its llama-swap entry
declares the ocr_hub `comparison` capability, so `run.py` does not offer it.

Python port of https://github.com/peteanderson80/SPICE (Java, AGPL-3.0). Both
texts are parsed into scene graphs, i.e. sets of semantic tuples:

* objects     (car)
* attributes  (car, red)  (car, two)
* relations   (car, park in, street)

and the tuples of the candidate are matched against the tuples of the
reference: two tuples match when every element has the same lemma or shares a
WordNet synset. Then

* precision = matched candidate tuples / candidate tuples
* recall    = matched candidate tuples / reference tuples
* F1        = harmonic mean (primary value, the SPICE score)

Kept from the original: the tuple patterns of SpiceParser (subject-predicate-
object, subject-predicate, copula, adjectival modifiers, prepositional
modifiers, possessives, passive agents, clausal modifiers of nouns, numeric
modifiers of plural nouns, compound nouns as attributes of their head), the
scene-graph construction (duplicate removal, merging of similar objects,
attributes and relations), the greedy tuple matching, the F-score and the
tuple subsets of ``-subset`` (object, attribute, relation, color, count, size).

Differs from the original: the dependency parse comes from spaCy instead of
Stanford CoreNLP 3.6.0 (spaCy's English labels, conjuncts propagated like
CoreNLP's CC-processed dependencies), synonyms come from NLTK's WordNet 3.0
instead of Meteor 1.5's WordNet export, and pronoun resolution and
quantificational modifiers ("a lot of") are not reproduced. Scores are thus
close to, not identical to, the Java implementation.

SPICE was designed for English image captions: on other languages only the
lemma matching works (the spaCy model can be changed, WordNet is English).

CLI options:  spacy_model=en_core_web_lg
Per request:  synsets=true  subset=all|object|attribute|relation|color|count|size
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from typing import Any

from ocrserve import Backend

# edu.anu.spice.TupleFilter
SMALL_NUMBERS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
COMMON_COLORS = {"black", "brown", "blue", "red", "yellow", "pink", "gray", "grey", "green", "dark", "light",
                 "white", "cream", "orange", "purple", "maroon", "beige", "violet"}
SIZE_ADJECTIVES = set(
    "baby illimitable scrawny beefy immeasurable short big immense sizable bony infinitesimal skeletal boundless "
    "lanky skimpy brawny large skinny broad lean slender bulky life-size slim chunky limitless small colossal "
    "little squat compact mammoth stocky corpulent massive stout cosmic meager strapping cubby measly sturdy curvy "
    "microscopic tall elfin mini teensy emaciated miniature teeny endless minuscule teeny-tiny enormous minute "
    "teeny-weeny epic narrow thick expansive obese thickset extensive outsized thin fat oversize tiny fleshy "
    "overweight titanic full-size paltry towering gargantuan petite trifling gaunt pint-size trim giant plump "
    "tubby gigantic pocket-size undersized grand portly underweight great pudgy unlimited heavy puny vast hefty "
    "rotund wee huge scanty whopping hulking scraggy wide".split())

SUBSETS = {
    "all": lambda t: True,
    "object": lambda t: len(t) == 1,
    "attribute": lambda t: len(t) == 2,
    "relation": lambda t: len(t) == 3,
    "count": lambda t: len(t) == 2 and str(t[1]) in SMALL_NUMBERS,
    "color": lambda t: len(t) == 2 and str(t[1]) in COMMON_COLORS,
    "size": lambda t: len(t) == 2 and str(t[1]) in SIZE_ADJECTIVES,
}

class Concept:
    """edu.anu.spice.SemanticConcept: words (lemmas) + WordNet synsets, merged when similar."""

    __slots__ = ("words", "synsets")

    def __init__(self, word: str, synsets: frozenset):
        self.words = {word}
        self.synsets = set(synsets)

    def __eq__(self, other):
        return self.words == other.words and self.synsets == other.synsets

    def __str__(self):
        return "/".join(sorted(self.words))

    def similar(self, other) -> bool:
        return not self.synsets.isdisjoint(other.synsets) or not self.words.isdisjoint(other.words)

    def similarity(self, other) -> float:
        if not self.words.isdisjoint(other.words):
            return 1.0
        union = len(self.synsets | other.synsets)
        return len(self.synsets & other.synsets) / union if union else 0.0

    def merge(self, other) -> None:
        self.words |= other.words
        self.synsets |= other.synsets


class SceneGraph:
    """edu.anu.spice.SceneGraph: nodes (object + attributes) and relations, similar concepts merged."""

    def __init__(self, synsets, merge: bool):
        self.synsets, self.merge = synsets, merge
        self.nodes: list[tuple[Concept, list[Concept]]] = []
        self.relations: list[tuple[int, Concept, int]] = []

    def concept(self, word: str) -> Concept:
        return Concept(word, self.synsets(word.strip().lower().replace(" ", "_")))

    def node(self, word: str) -> int:
        new = self.concept(word)
        best, best_sim = None, 0.0
        for i, (obj, _) in enumerate(self.nodes):
            if obj == new:
                return i
            sim = new.similarity(obj)
            if sim > best_sim:
                best, best_sim = i, sim
        if self.merge and best is not None:      # merge with the most similar node
            self.nodes[best][0].merge(new)
            return best
        self.nodes.append((new, []))
        return len(self.nodes) - 1

    def add_object(self, obj: str) -> None:
        self.node(obj)

    def add_attribute(self, obj: str, attr: str) -> None:
        attrs = self.nodes[self.node(obj)][1]
        new = self.concept(attr)
        if any(a == new for a in attrs):
            return
        if self.merge:
            for a in attrs:
                if new.similar(a):
                    a.merge(new)
                    return
        attrs.append(new)

    def add_relation(self, obj1: str, obj2: str, relation: str) -> None:
        source, target = self.node(obj1), self.node(obj2)
        new = self.concept(re.sub(r"^be ", "", relation))
        same_nodes = [r for r in self.relations if r[0] == source and r[2] == target]
        if any(r[1] == new for r in same_nodes):
            return                               # no duplicates
        if self.merge:
            for r in same_nodes:
                if r[1].similar(new):            # greedily merge with the first similar relation
                    r[1].merge(new)
                    return
        self.relations.append((source, new, target))

    def add_tuple(self, t: tuple) -> None:
        if len(t) == 1:
            self.add_object(t[0])
        elif len(t) == 2:
            self.add_attribute(t[0], t[1])
        else:
            self.add_relation(t[0], t[1], t[2])

    def tuples(self, keep) -> list[tuple[Concept, ...]]:
        out = []
        for obj, attrs in self.nodes:
            out += [t for t in [(obj,)] + [(obj, a) for a in attrs] if keep(t)]
        out += [t for t in ((self.nodes[s][0], rel, self.nodes[o][0]) for s, rel, o in self.relations) if keep(t)]
        return out


class SPICEBackend(Backend):
    name = "spice"
    load_config = {                    # CLI --opt (load time)
        "spacy_model": "en_core_web_lg",   # pinned in pyproject.toml; _sm is faster, less accurate
    }
    request_config = {                 # per-request ocr_options (> CLI --opt > default)
        "synsets": True,               # WordNet synonym matching and merging (false = SPICE -noSynsets)
        "subset": "all",               # all, object, attribute, relation, color, count, size (SPICE -subset)
    }

    # -- setup ------------------------------------------------------------------
    def load(self) -> None:
        import nltk
        import spacy

        self.config = {k: self.options.get(k, v) for k, v in self.load_config.items()}
        if self.options.get("device", "auto") != "cpu" and self.options.get("gpu", True):
            spacy.prefer_gpu()
        self.nlp = spacy.load(self.config["spacy_model"], exclude=["ner"])
        try:
            from nltk.corpus import wordnet
            wordnet.ensure_loaded()
        except LookupError:            # first start: download WordNet 3.0 into this venv
            nltk.download("wordnet", download_dir=sys.prefix + "/nltk_data", quiet=True)
            from nltk.corpus import wordnet
            wordnet.ensure_loaded()
        self.wordnet = wordnet
        self.versions = {"spacy": spacy.__version__, "spacy_model": "{}-{}".format(
            self.config["spacy_model"], self.nlp.meta.get("version")), "wordnet": wordnet.get_version()}

    @lru_cache(maxsize=None)
    def _synsets(self, word: str) -> frozenset:
        """Synsets of the word and of its base forms, all parts of speech (= getSynSets + getStemSynSets)."""
        return frozenset(s.name() for s in self.wordnet.synsets(word))

    # -- parsing (edu.anu.spice.SpiceParser.parseAnnotation) ----------------------
    def _tuples(self, text: str) -> list[tuple]:
        doc = self.nlp(text)
        tuples = []
        for sent in doc.sents:
            for tok in sent:
                tuples += self._token_tuples(tok)
        return tuples

    @staticmethod
    def _is_noun(tok) -> bool:
        return tok.pos_ in ("NOUN", "PROPN")

    @staticmethod
    def _name(tok) -> str:
        return tok.lemma_.strip().lower()

    @staticmethod
    def _with_conj(toks) -> list:
        """Conjuncts share the relation of the first one, as in CoreNLP's CC-processed dependencies."""
        out, todo, seen = [], list(toks), set()
        for t in todo:  # list iterator includes children appended below
            if t.i in seen:
                continue
            seen.add(t.i)
            out.append(t)
            todo += [c for c in t.children if c.dep_ == "conj"]
        return out

    def _children(self, tok, deps, nouns=True) -> list:
        toks = self._with_conj(c for c in tok.children if c.dep_ in deps)
        return [t for t in toks if self._is_noun(t)] if nouns else toks

    def _subjects(self, tok, dep="nsubj") -> list:
        # Inherit the subject along conjunctions without consuming stack frames.
        seen = set()
        while tok.i not in seen:
            seen.add(tok.i)
            subj = self._children(tok, (dep,))
            if subj or tok.dep_ != "conj" or any(c.dep_.startswith("nsubj") for c in tok.children):
                return subj
            tok = tok.head
        return []

    def _predicate(self, tok) -> str:
        prt = [c.text.lower() for c in tok.children if c.dep_ == "prt"]
        if prt:
            return prt[0] if tok.lemma_ == "be" else "{} {}".format(tok.lemma_, prt[0])
        return tok.lemma_.lower()

    def _preps(self, tok) -> list[tuple[str, Any]]:
        """(preposition, object) pairs of tok (nmod:<prep>)."""
        return [(prep.text.lower(), pobj) for prep in self._with_conj(c for c in tok.children if c.dep_ == "prep")
                for pobj in self._children(prep, ("pobj",), nouns=False)]

    def _token_tuples(self, tok) -> list[tuple]:
        tuples = []
        name = self._name
        if tok.dep_ == "compound" and self._is_noun(tok) and self._is_noun(tok.head):
            return [(name(tok.head), name(tok))]   # compound noun: "city bus" -> (bus, city), no object
        # subject - predicate - object, subject - predicate, copula
        subjects = self._subjects(tok)
        if subjects:
            pred = self._predicate(tok)
            objs = self._children(tok, ("dobj", "dative", "iobj"))
            preps = [(p, o) for p, o in self._preps(tok) if self._is_noun(o)]
            for s in subjects:
                for o in objs:
                    tuples.append((name(s), name(o), pred))
                for p, o in preps:
                    tuples.append((name(s), name(o), "{} {}".format(pred, p)))
                if tok.lemma_ == "be":
                    for a in self._children(tok, ("attr",)):               # "the man is a doctor"
                        tuples.append((name(s), name(a)))
                    for a in self._children(tok, ("acomp",), nouns=False):  # "the cat is black"
                        tuples.append((name(s), a.lemma_.lower()))
                        for p, o in self._preps(a):                         # "the glass is full of water"
                            if self._is_noun(o):
                                tuples.append((name(s), name(o), "{} {}".format(a.lemma_.lower(), p)))
                elif not objs and not preps:
                    tuples.append((name(s), pred))
        # passive with agent: "a ball thrown by a boy"
        for s in self._subjects(tok, "nsubjpass"):
            for agent in (c for c in tok.children if c.dep_ == "agent"):
                for a in self._children(agent, ("pobj",)):
                    tuples.append((name(a), name(s), self._predicate(tok)))
        if self._is_noun(tok):
            # clausal modifier: "a man riding a horse", "a car parked in the street"
            for verb in (c for c in tok.children if c.dep_ == "acl" and c.pos_ in ("VERB", "AUX")):
                pred = self._predicate(verb)
                for o in self._children(verb, ("dobj", "dative", "iobj")):
                    tuples.append((name(tok), name(o), pred))
                for agent in (c for c in verb.children if c.dep_ == "agent"):  # ACL_PATTERN matches nmod:agent too
                    for o in self._children(agent, ("pobj",)):
                        tuples.append((name(tok), name(o), pred))
                for p, o in self._preps(verb):
                    if self._is_noun(o):
                        tuples.append((name(tok), name(o), "{} {}".format(pred, p)))
            # prepositional modifier: "a man with a hat"
            for p, o in self._preps(tok):
                tuples.append((name(tok), name(o), p))
            # possessive: "the man's hat" -> (man, hat, have)
            for o in self._children(tok, ("poss",)):
                tuples.append((name(o), name(tok), "have"))
            # number of a plural noun: "two dogs" -> (dog, two)
            if "Plur" in tok.morph.get("Number"):
                for n in (c for c in tok.lefts if c.dep_ == "nummod"):
                    tuples.append((name(tok), n.lemma_.lower()))
            tuples.append((name(tok),))
        # adjectival modifier: "a red car"
        for a in (c for c in tok.children if c.dep_ == "amod"):
            tuples.append((name(tok), a.lemma_.lower()))
        return tuples

    # -- scoring (edu.anu.spice.TupleSet / Evaluation) ----------------------------
    @staticmethod
    def _match(t1, t2, synsets: bool) -> bool:
        if len(t1) != len(t2):
            return False
        if synsets:
            return all(a.similar(b) for a, b in zip(t1, t2))
        return all(a == b for a, b in zip(t1, t2))

    def _score(self, cand: list, ref: list) -> dict[str, float]:
        synsets = self.config["synsets"]
        tp = sum(1 for t1 in cand if any(self._match(t1, t2, synsets) for t2 in ref))
        p = r = f = 0.0
        if ref:                             # Evaluation.calcFScore, allowNan=false
            r = tp / len(ref)
            if cand:
                p = tp / len(cand)
            if p > 0 and r > 0:
                f = 2 * p * r / (p + r)
        return {"f1": f, "precision": p, "recall": r}

    def compare(self, candidates: list[str], references: list[str],
                options: dict[str, Any]) -> tuple[list[dict[str, float]], dict[str, Any]]:
        """One {f1, precision, recall} per (candidate, reference) pair, plus runtime info."""
        self.config = {**{k: self.config[k] for k in self.load_config},
                       **{k: self.opt(options, k, v) for k, v in self.request_config.items()}}
        if self.config["subset"] not in SUBSETS:
            raise ValueError("spice: subset must be one of {}".format(", ".join(SUBSETS)))
        synsets = self._synsets if self.config["synsets"] else (lambda word: frozenset())
        keep = SUBSETS[self.config["subset"]]
        texts = sorted(set(candidates) | set(references), key=len, reverse=True)
        self.nlp.max_length = max(self.nlp.max_length, len(texts[0]) + 1)
        graphs = {}
        for t in texts:
            sg = SceneGraph(synsets, merge=bool(self.config["synsets"]))
            for tup in self._tuples(t):
                sg.add_tuple(tup)
            graphs[t] = sg.tuples(keep)
        out = [self._score(graphs[c], graphs[r]) for c, r in zip(candidates, references)]
        info = {**self.versions, "synsets": bool(self.config["synsets"]), "subset": self.config["subset"],
                "tuples": {"candidates": sum(len(graphs[c]) for c in set(candidates)),
                           "references": sum(len(graphs[r]) for r in set(references))}}
        return out, info

    def close(self) -> None:
        self._synsets.cache_clear()
