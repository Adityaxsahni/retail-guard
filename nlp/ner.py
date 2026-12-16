"""Rule-based NER and chunking for kirana bill lines and camera labels
(NLP Unit 2: named entities, gazetteers, chunking).

    python -m nlp.ner "PRL G BISC 100G" "AMUL BTR 100GM" "Tata Namak 1kg" "maggi_noodles"

Entity types
  BRAND    Parle-G, Amul, Good Day (key from the lexicon; a product line knows its company)
  PRODUCT  the kind of product: biscuit, butter, salt (Hindi / Hinglish words included)
  SIZE     100 g, 1 L, 6 pcs (normalised to g / ml / pcs) and pack count (2 x 100 g)
  VARIANT  masala, toned, gold... (does not change which product it is)

Pipeline, one bill line:
  1. sizes first, with a regular expression (500GM, 1.5 ltr, 1/2 kg, 2x100g)
  2. tokens: lowercase, Parle-G -> parle g, letters and digits split
  3. short forms: the lexicon's list (gd -> good, dm -> dairy milk), then a guess
     for unknown short tokens: letters in order inside a lexicon word
     (btr -> butter, ndl -> noodles, tta -> tata), and spelling mistakes by
     fuzzy ratio (bislery -> bisleri, lifebouy -> lifebuoy)
  4. gazetteer chunking: longest n-gram first (folded spelling), brand before
     product before variant, so "dairy milk" is one BRAND and not milk
  5. BIO tags per token for evaluation, and a Parsed record for matching
"""
import re
import sys
from dataclasses import dataclass, field

from .lexicon import fold, load_lexicon, tokenize

try:
    from rapidfuzz.fuzz import ratio as _ratio
except ImportError:                                    # rapidfuzz is optional: difflib does the same, slower
    from difflib import SequenceMatcher

    def _ratio(a, b):
        return 100.0 * SequenceMatcher(None, a, b).ratio()

UNIT = {"kg": ("g", 1000), "kgs": ("g", 1000), "kilo": ("g", 1000), "g": ("g", 1), "gm": ("g", 1),
        "gms": ("g", 1), "gr": ("g", 1), "grm": ("g", 1), "gram": ("g", 1), "grams": ("g", 1),
        "ml": ("ml", 1), "l": ("ml", 1000), "lt": ("ml", 1000), "ltr": ("ml", 1000), "ltrs": ("ml", 1000),
        "litre": ("ml", 1000), "litres": ("ml", 1000), "liter": ("ml", 1000), "liters": ("ml", 1000),
        "pc": ("pcs", 1), "pcs": ("pcs", 1), "nos": ("pcs", 1), "n": ("pcs", 1)}
_UNITS = "|".join(sorted(UNIT, key=len, reverse=True))
SIZE_RE = re.compile(
    rf"(?<![a-z0-9.])(?:(\d+)\s*[x*]\s*)?(\d+(?:\.\d+)?|\d+/\d+)\s*({_UNITS})(?![a-z])(?:\s*[x*]\s*(\d+)(?![\d.]))?")
SPELL_MIN = 85          # GUESS: fuzzy ratio for a spelling mistake (words of 5+ letters)
VOWELS = set("aeiou")


@dataclass
class Parsed:
    text: str
    tokens: list = field(default_factory=list)          # tokens after sizes were taken out
    tags: list = field(default_factory=list)            # BIO tags, one per token
    expanded: list = field(default_factory=list)        # tokens after short forms were expanded
    brand: str = None                                    # most specific brand key
    categories: set = field(default_factory=set)        # PRODUCT entities named in the text
    container: bool = False                              # camera label like "bottle": a set of categories
    generic: bool = False                                # "product", "unknown": says nothing
    size: tuple = None                                   # (value, "g" | "ml" | "pcs")
    pack: int = 1
    variants: list = field(default_factory=list)
    other: list = field(default_factory=list)            # words the lexicon does not know
    guesses: dict = field(default_factory=dict)          # short form -> what it was read as

    def entities(self):
        """(type, value) pairs, for evaluation and display."""
        e = []
        if self.brand:
            e.append(("BRAND", self.brand))
        e += [("PRODUCT", c) for c in sorted(self.categories)]
        if self.size:
            e.append(("SIZE", f"{self.size[0]:g} {self.size[1]}"))
        return e


def _num(s):
    if "/" in s:
        a, b = s.split("/")
        return float(a) / float(b) if float(b) else 0.0
    return float(s)


def extract_size(text):
    """-> (size (value, unit) or None, pack count, text with sizes removed)"""
    low = text.lower()
    m = SIZE_RE.search(low)
    if not m:
        return None, 1, low
    unit, mult = UNIT[m.group(3)]
    val = round(_num(m.group(2)) * mult, 3)
    pack = int(m.group(1) or m.group(4) or 1)
    rest = low[:m.start()] + " " + low[m.end():]
    rest = SIZE_RE.sub(" ", rest)                   # a second size (rare) is dropped
    return (val, unit), pack, rest


def _guess(tok, lex):
    """Read an unknown short token as a lexicon word, or None."""
    if len(tok) < 3 or not tok.isalpha() or tok in lex.vocab or tok in lex.stopwords:
        return None
    best, best_s = None, 0.0
    if len(tok) >= 5:                                # spelling mistake?
        for w in lex.vocab:
            if abs(len(w) - len(tok)) <= 2 and w[0] == tok[0]:
                s = _ratio(fold(tok), fold(w))
                if s >= SPELL_MIN and s / 100 > best_s:
                    best, best_s = w, s / 100
        if best:
            return best
    n_vowels = sum(ch in VOWELS for ch in tok[1:])
    if len(tok) > 6:
        return None
    for w in lex.vocab:
        if len(w) <= len(tok) or w[0] != tok[0]:
            continue
        prefix = w.startswith(tok)
        if not (prefix and len(tok) >= 4) and n_vowels > 1:
            continue
        it = iter(w)
        if all(ch in it for ch in tok):              # letters of tok appear in w, in order
            s = len(tok) / len(w) + (0.3 if prefix else 0) + (0.2 if tok[-1] == w[-1] else 0)
            if s > best_s or (s == best_s and best and w < best):
                best, best_s = w, s
    return best


def parse(text, lex=None):
    lex = lex or load_lexicon()
    p = Parsed(text=text)
    raw = (text or "").strip()
    low = raw.lower().replace("_", " ").strip()
    if not low or low in lex.generic:
        p.generic = True
        return p
    if low in lex.containers:                        # stock COCO label: "bottle" may be water, cola, oil...
        p.container = True
        p.categories = set(lex.containers[low])
        p.tokens, p.tags, p.expanded = [low], ["B-PRODUCT"], [low]
        return p
    p.size, p.pack, rest = extract_size(raw)
    toks = tokenize(rest)
    p.tokens = toks
    # short forms -> words; remember which original token each expanded word came from
    exp, src = [], []
    for i, t in enumerate(toks):
        if t in lex.abbreviations:
            words = tokenize(lex.abbreviations[t])
            p.guesses[t] = lex.abbreviations[t]
        else:
            g = None if t.isdigit() else _guess(t, lex)
            words = [g] if g else [t]
            if g:
                p.guesses[t] = g
        exp += words
        src += [i] * len(words)
    p.expanded = exp
    folded = [fold(w) for w in exp]
    tags = ["O"] * len(toks)
    brands, i = [], 0
    while i < len(exp):
        hit = None
        for n in range(min(lex.max_n, len(exp) - i), 0, -1):
            cands = lex.ngrams.get(tuple(folded[i:i + n]))
            if cands:
                typ, key = sorted(cands, key=lambda c: ("BRAND", "PRODUCT", "VARIANT").index(c[0]))[0]
                hit = (n, typ, key)
                break
        if not hit:
            w = exp[i]
            if w not in lex.stopwords and not w.isdigit():
                p.other.append(w)
            i += 1
            continue
        n, typ, key = hit
        if typ == "BRAND":
            brands.append(key)
        elif typ == "PRODUCT":
            p.categories.add(key)
        else:
            p.variants.append(key)
        first = True
        for j in range(i, i + n):
            k = src[j]
            if tags[k] == "O":
                tags[k] = ("B-" if first else "I-") + typ
                first = False
        i += n
    p.tags = tags
    if brands:   # most specific: a product line (good_day) beats its company (britannia)
        lines = [b for b in brands if lex.parent(b) != b]
        p.brand = (lines or brands)[0]
    return p


def implied_categories(p, lex=None):
    """Categories named in the text, else the ones the brand sells."""
    lex = lex or load_lexicon()
    if p.categories:
        return set(p.categories)
    if p.brand:
        return lex.brand_categories(p.brand) or lex.brand_categories(lex.parent(p.brand))
    return set()


def canonical(text, lex=None):
    """Readable product name for alerts: 'PRL G BISC 100G' -> 'Parle-G biscuit 100 g'."""
    lex = lex or load_lexicon()
    p = parse(text, lex)
    if p.generic:
        return "item"
    if p.container:
        return text.strip().lower()
    parts = []
    if p.brand:
        parts.append(lex.display(p.brand))
    cats = sorted(p.categories) or ([] if p.brand else [])
    parts += [lex.category_display.get(c, c) for c in cats]
    if not parts:
        return text.strip()
    if p.size:
        v, u = p.size
        if u == "g" and v >= 1000:
            parts.append(f"{v / 1000:g} kg")
        elif u == "ml" and v >= 1000:
            parts.append(f"{v / 1000:g} L")
        else:
            parts.append(f"{v:g} {u}")
    if p.pack > 1:
        parts.append(f"x{p.pack}")
    return " ".join(parts)


def main(argv=None):
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print(__doc__)
        return
    lex = load_lexicon()
    for text in args:
        p = parse(text, lex)
        print(f"{text!r}")
        print("   tokens: " + " ".join(f"{t}/{g}" for t, g in zip(p.tokens, p.tags)))
        if p.guesses:
            print("   read as: " + ", ".join(f"{a} -> {b}" for a, b in p.guesses.items()))
        print(f"   entities: {p.entities()}   variants: {p.variants}   unknown words: {p.other}")
        print(f"   canonical: {canonical(text, lex)}")


if __name__ == "__main__":
    main()
