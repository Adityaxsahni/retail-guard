"""Step 7 evaluation: NER, product-name matching, question reading.

    python -m nlp.evaluate                 # writes results/nlp/metrics.md and metrics.json
    python -m nlp.evaluate --pairs data/my_bill_pairs.csv     # your own labelled pairs

Test sets (nlp/data/, hand-written, MADE UP from typical kirana bills):
  ner_gold.csv              bill lines with their brand / product / size
  match_pairs.csv           camera label, bill line, same product? (the DEV set: rules were tuned on it)
  match_pairs_unseen.csv    the same, written after the rules and scored once (closer to honest)
  queries_gold.yaml         questions with the reading they should get (dev)
  queries_unseen.yaml       more questions, written after the parser and scored once
For the report, replace them with lines from your shop's real bills.

Matchers compared at the Step 6 threshold (min_name_score 0.6):
  Step 6 SimpleMatcher      exact words + small synonym list (classical baseline)
  rapidfuzz WRatio only     plain fuzzy string similarity, no NER
  Step 7 FuzzyMatcher       NER (lexicon, short forms, Hinglish) + rules + fuzzy
"""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import yaml

from backend.cart.match import SimpleMatcher
from .matcher import FuzzyMatcher
from .ner import parse
from .query import parse_question

DATA = Path(__file__).resolve().parent / "data"
THRESH = 0.6


class FuzzOnly:
    def score(self, a, b):
        try:
            from rapidfuzz.fuzz import WRatio
            from rapidfuzz.utils import default_process
            return WRatio(a.replace("_", " "), b, processor=default_process) / 100
        except ImportError:
            from difflib import SequenceMatcher
            return SequenceMatcher(None, a.replace("_", " ").lower(), b.lower()).ratio()


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def eval_ner(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    per = {t: [0, 0, 0] for t in ("BRAND", "PRODUCT", "SIZE")}
    errors = []
    for r in rows:
        gold = set()
        if r["brand"]:
            gold.add(("BRAND", r["brand"]))
        for c in filter(None, r["product"].split(",")):
            gold.add(("PRODUCT", c))
        if r["size"]:
            gold.add(("SIZE", r["size"]))
        pred = set(parse(r["text"]).entities())
        for t in per:
            g = {e for e in gold if e[0] == t}
            p = {e for e in pred if e[0] == t}
            per[t][0] += len(g & p)
            per[t][1] += len(p - g)
            per[t][2] += len(g - p)
        if gold != pred:
            errors.append(f"{r['text']}: expected {sorted(gold)}, got {sorted(pred)}")
    tot = [sum(v[i] for v in per.values()) for i in range(3)]
    out = {t: dict(zip(("precision", "recall", "f1"), prf(*v))) for t, v in per.items()}
    out["all"] = dict(zip(("precision", "recall", "f1"), prf(*tot)))
    out["lines"], out["lines_exact"] = len(rows), len(rows) - len(errors)
    return out, errors


def eval_pairs(path, matchers):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["camera_label"] not in ("product", "unknown")]
    res, errors = {}, []
    for name, m in matchers.items():
        tp = fp = fn = tn = 0
        t0 = time.perf_counter()
        for r in rows:
            s = m.score(r["camera_label"], r["bill_name"])
            same, said = r["same"] == "1", s >= THRESH
            tp += same and said
            fp += (not same) and said
            fn += same and not said
            tn += (not same) and not said
            if name.startswith("Step 7") and same != said:
                errors.append(f"{r['camera_label']} | {r['bill_name']}: expected {'same' if same else 'different'}, "
                              f"score {s:.2f}")
        ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
        p, rc, f = prf(tp, fp, fn)
        res[name] = {"accuracy": (tp + tn) / len(rows), "precision": p, "recall": rc, "f1": f,
                     "false_match": fp, "missed_match": fn, "ms_per_pair": ms}
    return res, len(rows), errors


def eval_queries(path):
    d = yaml.safe_load(open(path, encoding="utf-8"))
    now = datetime.fromisoformat(d["now"])
    slots = ["target", "op", "kinds", "severity", "status", "customer", "bill", "product", "window"]
    right = {s: 0 for s in slots}
    exact, errors = 0, []
    for g in d["questions"]:
        q = parse_question(g["q"], now)
        w = g.get("window")
        got = {"target": q.target, "op": q.op, "kinds": sorted(q.kinds), "severity": q.severity, "status": q.status,
               "customer": q.customer, "bill": q.bill_no, "product": q.product,
               "window": [q.window.start, q.window.end] if q.window.start else None}
        want = {"target": g.get("target", "alerts"), "op": g.get("op", "list"), "kinds": sorted(g.get("kinds", [])),
                "severity": g.get("severity"), "status": g.get("status"), "customer": g.get("customer"),
                "bill": g.get("bill"), "product": g.get("product"),
                "window": [datetime.fromisoformat(w[0]), datetime.fromisoformat(w[1])] if w else None}
        bad = [s for s in slots if got[s] != want[s]]
        for s in slots:
            right[s] += s not in bad
        exact += not bad
        if bad:
            errors.append(f"{g['q']!r}: " + "; ".join(f"{s} expected {want[s]}, got {got[s]}" for s in bad))
    n = len(d["questions"])
    return {"questions": n, "exact": exact / n, **{f"slot_{s}": right[s] / n for s in slots}}, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=None, help="extra labelled pairs CSV (camera_label,bill_name,same)")
    ap.add_argument("--out", default="results/nlp")
    a = ap.parse_args()
    matchers = {"Step 6 SimpleMatcher": SimpleMatcher(), "rapidfuzz WRatio only": FuzzOnly(),
                "Step 7 FuzzyMatcher": FuzzyMatcher()}
    ner, ner_err = eval_ner(DATA / "ner_gold.csv")
    sets = [("dev (rules tuned on it)", DATA / "match_pairs.csv"), ("unseen", DATA / "match_pairs_unseen.csv")]
    if a.pairs:
        sets.append(("yours", Path(a.pairs)))
    pairs = {name: eval_pairs(p, matchers) for name, p in sets}
    qry, q_err = eval_queries(DATA / "queries_gold.yaml")
    qry_u, q_err_u = eval_queries(DATA / "queries_unseen.yaml")

    L = ["# Step 7 NLP evaluation", "",
         "All test sets are hand-written examples of kirana bills and questions (made up, small).",
         "The dev pair set was used to tune the rules, so its numbers are optimistic; use the unseen set",
         "and, better, pairs from your own shop's bills (`--pairs`).", "",
         f"## NER on {ner['lines']} bill lines ({ner['lines_exact']} fully right)", "",
         "| Entity | Precision | Recall | F1 |", "|---|---|---|---|"]
    for t in ("BRAND", "PRODUCT", "SIZE", "all"):
        L.append(f"| {t} | {ner[t]['precision']:.2f} | {ner[t]['recall']:.2f} | {ner[t]['f1']:.2f} |")
    for name, (res, n, _) in pairs.items():
        L += ["", f"## Camera label vs bill line, {name} set ({n} pairs, threshold {THRESH})", "",
              "| Matcher | Accuracy | Precision | Recall | F1 | False match | Missed match | ms / pair |",
              "|---|---|---|---|---|---|---|---|"]
        for m, r in res.items():
            L.append(f"| {m} | {r['accuracy']:.2f} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} "
                     f"| {r['false_match']} | {r['missed_match']} | {r['ms_per_pair']:.2f} |")
    L += ["", f"## Question reading (dev {qry['questions']} questions, unseen {qry_u['questions']})", "",
          "| Slot | Dev | Unseen |", "|---|---|---|",
          f"| **every slot right** | **{qry['exact']:.0%}** | **{qry_u['exact']:.0%}** |"]
    for k, v in qry.items():
        if k.startswith("slot_"):
            L.append(f"| {k[5:]} | {v:.0%} | {qry_u[k]:.0%} |")
    errs = ner_err + [e for _, (_, _, es) in pairs.items() for e in es] + q_err + q_err_u
    L += ["", "## Mistakes (Step 7)", ""] + ([f"* {e}" for e in errs] or ["None on these sets."])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"ner": ner, "pairs": {k: v[0] for k, v in pairs.items()},
                                                  "queries": qry, "queries_unseen": qry_u}, indent=2))
    print("\n".join(L))
    print(f"\nwrote {out / 'metrics.md'}")


if __name__ == "__main__":
    main()
