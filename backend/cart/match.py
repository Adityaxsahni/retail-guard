"""Compare one customer's virtual cart with their bill.

Name matching is only a HOOK here: `SimpleMatcher` does exact words and a
small hand-made synonym list. Step 7 (nlp/) replaces it with NER + fuzzy
matching by passing its own object with the same `score()` method:

    class FuzzyMatcher(NameMatcher):
        def score(self, camera_label, bill_name): return rapidfuzz.fuzz.WRatio(...) / 100

    compare(items, bill_lines, cfg, matcher=FuzzyMatcher())

Which units go first. Bill units are paired with cart items in this order:
  1. items seen as a product track and still visible in the cart,
  2. items seen only from hand movement (Step 5, product not seen),
  3. concealed items, last.
Reason: what is at the counter is what the customer put on it; a hidden item is
the one most likely to be missing. If the bill covers everything (hid it in
their own bag but paid for it, which is common), there is no alert at all.
"""
import re
from dataclasses import dataclass, field

from .cart import CONCEALED
from .config import CartConfig

GENERIC = {"", "product", "object", "item", "unknown"}

# camera label (stock COCO stand-ins) -> words that may appear in a bill line. GUESS: extend for your store.
SYNONYMS = {
    "bottle": ["bottle", "water", "bisleri", "kinley", "aquafina", "cola", "coke", "pepsi", "sprite", "thums",
               "limca", "maaza", "frooti", "juice", "oil", "drink", "soda"],
    "cup": ["cup", "glass", "mug", "tumbler"],
    "banana": ["banana", "kela"],
    "apple": ["apple", "seb"],
    "orange": ["orange", "santra"],
    "carrot": ["carrot", "gajar"],
    "donut": ["donut", "doughnut"],
    "cake": ["cake", "pastry", "muffin"],
    "sandwich": ["sandwich", "bread", "pav"],
    "book": ["book", "notebook", "copy", "register", "diary"],
    "cell phone": ["phone", "mobile", "charger", "earphone"],
    "toothbrush": ["toothbrush", "brush"],
    "scissors": ["scissors", "kainchi"],
    "remote": ["remote", "battery", "cell"],
}


def _words(s):
    return set(re.findall(r"[a-z]+", s.lower()))


class NameMatcher:
    """Step 7 hook. score(camera_label, bill_name) -> 0..1 (1 = surely the same product)."""
    def score(self, camera_label, bill_name):
        raise NotImplementedError


class SimpleMatcher(NameMatcher):
    def score(self, camera_label, bill_name):
        lab = (camera_label or "").strip().lower()
        if lab in GENERIC:
            return 0.5                 # camera cannot tell which product: fits any line equally
        bw = _words(bill_name)
        if lab == bill_name.strip().lower():
            return 1.0
        if _words(lab) and _words(lab) <= bw:
            return 0.9
        if bw & set(SYNONYMS.get(lab, [])):
            return 0.8
        return 0.0


def _rank(item):
    if item.status == CONCEALED:
        return 2
    return 1 if item.evidence == ["pose"] else 0


@dataclass
class MatchResult:
    pairs: list = field(default_factory=list)       # (item_no, bill line name, score)
    unscanned: list = field(default_factory=list)   # in-cart items with no bill unit
    concealed_unpaid: list = field(default_factory=list)
    unconfirmed: list = field(default_factory=list) # pose-only items with no bill unit (weak)
    concealed_paid: list = field(default_factory=list)
    extra_billed: list = field(default_factory=list)  # billed units the camera did not see (normal)
    picked: int = 0
    scanned: int = 0

    @property
    def missing(self):
        return len(self.unscanned) + len(self.concealed_unpaid) + len(self.unconfirmed)

    @property
    def severity(self):
        if self.concealed_unpaid:
            return "high"
        if self.unscanned:
            return "medium"
        if self.unconfirmed:
            return "low"
        return "none"


def compare(items, bill_lines, cfg: CartConfig = None, matcher: NameMatcher = None):
    """items: CartItems of one customer (put-back items are ignored).
    bill_lines: BillLines of the bill(s) linked to that customer."""
    cfg, matcher = cfg or CartConfig(), matcher or SimpleMatcher()
    live = sorted([i for i in items if i.in_cart], key=lambda i: (_rank(i), i.t_first))
    units = [l.name for l in bill_lines for _ in range(max(0, l.qty))]
    res = MatchResult(picked=len(live), scanned=len(units))
    free = list(range(len(units)))
    # pass 1: best name pairs (any match mode), in the priority order above
    for it in live:
        best, best_s = None, cfg.min_name_score
        for u in free:
            s = matcher.score(it.label, units[u])
            if s > best_s:
                best, best_s = u, s
        if best is not None:
            free.remove(best)
            res.pairs.append((it.item_no, units[best], round(best_s, 2)))
    paired = {p[0] for p in res.pairs}
    # pass 2 (count mode): any remaining unit covers any remaining item, same order
    for it in live:
        if it.item_no in paired:
            continue
        if cfg.match_mode == "count" and free:
            u = free.pop(0)
            res.pairs.append((it.item_no, units[u], round(matcher.score(it.label, units[u]), 2)))
            paired.add(it.item_no)
    for it in live:
        if it.item_no in paired:
            if it.status == CONCEALED:
                res.concealed_paid.append(it)
            continue
        if it.status == CONCEALED:
            res.concealed_unpaid.append(it)
        elif it.evidence == ["pose"]:
            res.unconfirmed.append(it)
        else:
            res.unscanned.append(it)
    res.extra_billed = [units[u] for u in free]
    return res
