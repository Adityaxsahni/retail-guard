"""Step 7 product-name matcher: camera label <-> bill line, NER + fuzzy matching.
It plugs into Step 6's hook (backend/cart/match.py, NameMatcher.score):

    from nlp.matcher import FuzzyMatcher
    run(folder, bills, start, cfg, matcher=FuzzyMatcher())        # backend.cart.run
    python -m backend.cart.run ... --matcher fuzzy --match-mode name

    python -m nlp.matcher "maggi_noodles" "MAGGI 2MIN NDL MSL 70G"    # explain one score

How a score is made (0 = surely different, 1 = surely the same product):
  * Both sides go through the NER (nlp/ner.py): brand, product kind, size.
  * Camera says nothing ("product", "unknown")           -> 0.5, fits any line
    equally (same as Step 6's SimpleMatcher, so count mode is unchanged).
  * Both name a brand:
        same brand line (Good Day = Good Day)             -> 0.95
        one is the company of the other (Britannia / Good Day) -> 0.75
        two lines of one company (Good Day / Marie Gold)  -> 0.35
        different companies (Parle-G / Good Day)          -> 0.05
  * Only one names a brand, or neither: product kinds (from the words, or the
    ones the brand sells) overlap -> 0.80 (0.70 when the camera label is a
    stock COCO class like "bottle", which covers many kinds); no overlap -> 0.10.
  * Kinds named on both sides that do not overlap cap the score at 0.20
    (Tata salt vs Tata tea).
  * A known brand on one side and an unknown name on the other ("Gowardhan
    ghee" / "Amul ghee"): probably another brand              -> 0.45.
  * Both sizes known and more than 15% apart: -0.15 (same product, other pack).
  * Nothing known on one side: fuzzy string similarity (rapidfuzz token-set
    ratio on the expanded words) x 0.9. It also lifts a weak entity score when
    the strings are clearly alike (store brands not in the lexicon).
Every number is a GUESS, tuned on nlp/data/match_pairs.csv (made-up pairs);
check it on your own bills with `python -m nlp.evaluate`.
"""
import sys
from dataclasses import dataclass, field

from backend.cart.match import NameMatcher
from .lexicon import load_lexicon
from .ner import implied_categories, parse

try:
    from rapidfuzz.fuzz import token_set_ratio as _tsr
except ImportError:
    from difflib import SequenceMatcher

    def _tsr(a, b):
        a, b = " ".join(sorted(set(a.split()))), " ".join(sorted(set(b.split())))
        return 100.0 * SequenceMatcher(None, a, b).ratio()

GENERIC_SCORE = 0.5
SAME_BRAND, PARENT_BRAND, SIBLING_BRAND, OTHER_BRAND = 0.95, 0.75, 0.35, 0.05   # GUESS
SAME_KIND, SAME_KIND_CONTAINER, OTHER_KIND, KIND_CONFLICT_CAP = 0.80, 0.70, 0.10, 0.20   # GUESS
UNKNOWN_BRAND = 0.45            # GUESS: known brand on one side, an unknown name on the other
SIZE_PENALTY, SIZE_TOL = 0.15, 0.15                                              # GUESS
FUZZY_WEIGHT = 0.9                                                              # GUESS


@dataclass
class Explanation:
    score: float
    reason: str
    left: dict = field(default_factory=dict)
    right: dict = field(default_factory=dict)


def _info(p, lex):
    return {"brand": p.brand, "kinds": sorted(implied_categories(p, lex)), "size": p.size,
            "generic": p.generic, "container": p.container, "read_as": p.guesses}


class FuzzyMatcher(NameMatcher):
    """NER + fuzzy matcher with the Step 6 hook's method: score(camera_label, bill_name) -> 0..1."""

    def __init__(self, lexicon_path=None):
        self.lex = load_lexicon(lexicon_path)
        self._cache = {}

    def _parse(self, text):
        if text not in self._cache:
            self._cache[text] = parse(text or "", self.lex)
        return self._cache[text]

    def score(self, camera_label, bill_name):
        return self.explain(camera_label, bill_name).score

    def explain(self, a, b):
        lex = self.lex
        A, B = self._parse(a), self._parse(b)
        info = lambda s, r: Explanation(round(max(0.0, min(1.0, s)), 3), r, _info(A, lex), _info(B, lex))
        if A.generic or B.generic:
            return info(GENERIC_SCORE, "one side does not say which product")
        ka, kb = implied_categories(A, lex), implied_categories(B, lex)
        fuzzy = _tsr(" ".join(A.expanded or A.tokens), " ".join(B.expanded or B.tokens)) / 100 * FUZZY_WEIGHT
        s, why = None, ""
        if A.brand and B.brand:
            pa, pb = lex.parent(A.brand), lex.parent(B.brand)
            if A.brand == B.brand:
                s, why = SAME_BRAND, f"same brand ({lex.display(A.brand)})"
            elif A.brand == pb or B.brand == pa:
                s, why = PARENT_BRAND, f"{lex.display(pa if A.brand == pa else pb)} makes the other brand"
            elif pa == pb:
                s, why = SIBLING_BRAND, f"two different {lex.display(pa)} products"
            else:
                return info(OTHER_BRAND, f"different brands ({lex.display(A.brand)} / {lex.display(B.brand)})")
        elif (A.brand and B.other) or (B.brand and A.other):
            # "Gowardhan ghee" vs "Amul ghee": the unknown word is most likely another brand
            known, unk = (A, B) if A.brand else (B, A)
            alias_words = set(known.expanded)
            if not any(_tsr(u, w) >= 85 for u in unk.other for w in alias_words):
                if (ka & kb) or not (ka and kb):
                    return info(UNKNOWN_BRAND, f"{lex.display(known.brand)} on one side, "
                                               f"unknown name '{' '.join(unk.other)}' on the other")
        if ka and kb:
            overlap = ka & kb
            if s is None:
                if overlap:
                    container = A.container or B.container
                    s = SAME_KIND_CONTAINER if container else SAME_KIND
                    why = f"same kind of product ({', '.join(sorted(overlap))})"
                else:
                    s, why = OTHER_KIND, f"different kinds ({'/'.join(sorted(ka))} vs {'/'.join(sorted(kb))})"
            elif not overlap and A.categories and B.categories:
                s, why = min(s, KIND_CONFLICT_CAP), why + ", but different kinds of product"
        if s is None:
            return info(fuzzy, "no brand or kind known on one side: string similarity")
        if A.size and B.size and A.size[1] == B.size[1]:
            va, vb = A.size[0] * A.pack, B.size[0] * B.pack
            if max(va, vb) > 0 and abs(va - vb) / max(va, vb) > SIZE_TOL:
                s, why = s - SIZE_PENALTY, why + ", different size"
        if s < SAME_KIND and fuzzy > s and s > OTHER_KIND and not (A.brand and B.brand):
            # never lift a clear "different", nor a brand-vs-brand decision (Parle-G / Parle Monaco)
            s, why = fuzzy, why + "; strings very alike"
        return info(s, why)


def main(argv=None):
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print(__doc__)
        return
    e = FuzzyMatcher().explain(*args)
    print(f"score {e.score:.2f}: {e.reason}")
    print(f"  camera: {e.left}\n  bill:   {e.right}")


if __name__ == "__main__":
    main()
