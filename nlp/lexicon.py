"""Load the product lexicon (nlp/data/lexicon.yaml) and build the lookup tables
the NER uses: brand / category / variant n-grams, short forms, camera labels.

Spelling folding for Hinglish: shop bills and customers spell Hindi words many
ways (cheeni, chini, chinee; doodh, dudh; makkhan, makhan). `fold()` maps them
to one key with a few sound rules, so the lexicon needs one spelling per word.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

LEXICON_PATH = Path(__file__).resolve().parent / "data" / "lexicon.yaml"

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# order matters: longer digraphs first
_FOLD_RULES = [("chh", "c"), ("ch", "c"), ("sh", "s"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"),
               ("bh", "b"), ("ph", "f"), ("jh", "j"), ("ck", "k"), ("q", "k"), ("z", "j"), ("w", "v"),
               ("ee", "i"), ("oo", "u"), ("aa", "a"), ("ey", "i"), ("ie", "i")]


def fold(word):
    """Spelling-tolerant key for one lowercase word: 'cheeni' and 'chini' -> 'cini'."""
    w = word.lower()
    if _DEVANAGARI.search(w) or not w.isalpha() or not set(w) & set("aeiouy"):
        return w                                 # Hindi script, numbers, and short forms like mdh stay
    for a, b in _FOLD_RULES:
        w = w.replace(a, b)
    if len(w) > 2 and w.endswith("y"):
        w = w[:-1] + "i"
    if len(w) > 2 and w.endswith("h"):
        w = w[:-1]
    return re.sub(r"(.)\1+", r"\1", w)          # makkhan -> makan


def tokenize(text):
    """Lowercase words and numbers; '&' -> 'and'; Parle-G -> parle g; Hindi kept as is."""
    t = str(text).lower().replace("&", " and ").replace("'", "")
    t = re.sub(r"[_\-./,()\[\]:;+#|*]", " ", t)
    return re.findall(r"[ऀ-ॿ]+|[a-z]+|\d+", t)


@dataclass
class Lexicon:
    brands: dict                       # key -> {display, aliases, parent, category}
    categories: dict                   # key -> [words]
    ngrams: dict = field(default_factory=dict)      # folded token tuple -> [(type, key)]
    max_n: int = 1
    abbreviations: dict = field(default_factory=dict)
    containers: dict = field(default_factory=dict)
    generic: set = field(default_factory=set)
    stopwords: set = field(default_factory=set)
    vocab: set = field(default_factory=set)         # every single word of the lexicon (for short-form guessing)
    category_display: dict = field(default_factory=dict)

    def add(self, phrase, typ, key):
        toks = tuple(fold(t) for t in tokenize(phrase))
        if not toks:
            return
        lst = self.ngrams.setdefault(toks, [])
        if (typ, key) not in lst:
            lst.append((typ, key))
        self.max_n = max(self.max_n, len(toks))
        self.vocab.update(t for t in tokenize(phrase) if t.isalpha() and len(t) > 2)

    def parent(self, brand):
        return (self.brands.get(brand) or {}).get("parent") or brand

    def brand_categories(self, brand):
        return set((self.brands.get(brand) or {}).get("category") or [])

    def display(self, brand):
        return (self.brands.get(brand) or {}).get("display") or brand.replace("_", " ").title()


@lru_cache(maxsize=4)
def load_lexicon(path=None):
    d = yaml.safe_load(Path(path or LEXICON_PATH).read_text(encoding="utf-8"))
    lex = Lexicon(brands=d.get("brands") or {}, categories=d.get("categories") or {})
    for key, b in lex.brands.items():
        b.setdefault("aliases", [])
        for a in b["aliases"] + [key.replace("_", " "), b.get("display", "")]:
            lex.add(a, "BRAND", key)
    for key, words in lex.categories.items():
        lex.add(key.replace("_", " "), "PRODUCT", key)
        for w in words:
            lex.add(str(w), "PRODUCT", key)
        lex.category_display[key] = key.replace("_", " ")
    for v in d.get("variants") or []:
        lex.add(str(v), "VARIANT", str(v))
    lex.abbreviations = {str(k).lower(): str(v).lower() for k, v in (d.get("abbreviations") or {}).items()}
    lex.containers = {str(k).lower(): list(v) for k, v in (d.get("containers") or {}).items()}
    lex.generic = {str(g).lower() for g in d.get("generic") or []}
    lex.stopwords = {str(s).lower() for s in d.get("stopwords") or []}
    for exp in lex.abbreviations.values():
        lex.vocab.update(tokenize(exp))
    return lex
