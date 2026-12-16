# Step 7: NLP module (product names, alert text, plain-language search)

Step 6 knows **that** a customer picked 3 items and the bill has 2. Step 7 adds
the language side:

1. **Product-name matching.** Reads kirana bill lines (`PRL G BISC 100G`,
   `TATA NAMAK 1KG`, `CDBRY DM 50G`) with a rule-based **NER** (brand, product,
   size) and matches them to camera labels with **fuzzy matching**. It plugs into
   Step 6's hook, so `name` mode can say *which* item was not billed.
2. **Alert text and incident reports.** "Customer 14 picked 2 items and scanned
   1 at 5:42 pm (bill B-102). 1 item may not have been scanned (Good Day, picked
   5:41 pm)..." in **English, Hindi or Hinglish**, plus a Markdown incident
   report per alert.
3. **Plain-language search.** "unscanned items today", "kal shaam kitne alert
   aaye", "what did customer 14 pick?" answered from the Step 6 database
   (PostgreSQL or SQLite).

Everything runs **offline on a laptop CPU**: no model download, no internet, no
LLM. The only new package is `rapidfuzz` (and the code still works without it,
using Python's `difflib`).

Course mapping (NLP 151701): **Unit 2** gazetteer NER, BIO tags, chunking by
longest match, short-form expansion, spelling folding (`ner.py`, `lexicon.py`).
**Unit 6** question answering as semantic parsing: question -> slots -> database
query -> generated answer (`query.py`, `timeparse.py`). Textual entailment is
not used; see "Ideas for the report" below.

## Privacy

* Same rules as Step 6. Step 7 reads `checks`, `cart_items` and `bills`, and
  writes only the `alert_text` column. No faces, names or phone numbers anywhere.
* Every alert says "may", "possibly" and "please check the clip"; a test fails if
  an alert ever contains words like "thief" or "chor". Reports say they are a
  request to check, not a finding, and show the staff decision.
* Answers leave out alerts staff dismissed as false alarms and say how many
  were left out, so a dismissed customer is not shown again by default.
* Customer numbers restart for every video; an answer about "customer 14"
  uses the latest video unless a date is given, and says so.

## Files

| File | What it does |
|---|---|
| `data/lexicon.yaml` | The gazetteer: 41 product kinds (English, Hinglish, Hindi), 76 brands with their company and kinds, variants, bill short forms, COCO camera labels. **Edit this for your shop** |
| `lexicon.py` | Loads the lexicon; `fold()` spelling key for Hinglish (cheeni = chini = chinee) |
| `ner.py` | Bill-line / camera-label NER: sizes, short forms, longest-match chunking, BIO tags, `canonical()` names. `python -m nlp.ner "PRL G BISC 100G"` |
| `matcher.py` | `FuzzyMatcher`: the Step 6 hook `score(camera_label, bill_name)`, with `explain()`. `python -m nlp.matcher a b` |
| `alerts.py` | `write_alert(row, lang)` (en / hi / hinglish), `writer(lang)` for Step 6, `incident_report(row)` |
| `timeparse.py` | Time words -> window: today, kal shaam, after 5:40 pm, last 2 hours, this week, 14 dec, monday morning |
| `query.py` | Question -> slots -> database -> answer sentence + table (`ask(engine, text)`), for the CLI and Step 8 |
| `ask.py` | `python -m nlp.ask "unscanned items today"` (also `--json`, and a typing prompt) |
| `report.py` | `python -m nlp.report 3`: incident report for check 3 (`--all-pending --out-dir reports/`) |
| `evaluate.py` | NER P/R/F1, matcher comparison (Step 6 word list vs plain fuzzy vs Step 7), question-reading accuracy |
| `demo.py` | Step 6 demo shop again, with named camera labels and POS-style bills; shows all of the above |
| `data/*.csv, *.yaml` | Small hand-written test sets (see "Test results") |
| `../tests/test_nlp.py` | 15 checks, including end to end on SQLite and PostgreSQL |

Small changes to Step 6 (backward compatible: without the new options it
behaves exactly as before):

* `backend/cart/run.py`: `--matcher fuzzy` and `--alert-lang en|hi|hinglish`;
  `run(..., writer=...)` lets Step 7 write the stored alert text; `details`
  JSON now also stores the video `start` time, so alerts can give clock times
  for every pick and hide.

## Run it

```bash
pip install -r requirements.txt          # adds rapidfuzz

# 0. see everything with made-up data (SQLite, nothing to set up)
python -m nlp.demo
python -m nlp.demo --lang hi
python -m nlp.ask "unscanned items today" --now "2026-12-15 18:00"     # demo data is dated 15 Dec 2026
python -m nlp.ask "kal shaam kitne alert aaye"
python -m nlp.report 3
python tests/test_nlp.py

# 1. one bill line, one pair
python -m nlp.ner "MAGGI 2MIN NDL MSL 70G" "Tata Namak 1kg"
python -m nlp.matcher "good_day" "BRIT GD DAY 75G"

# 2. a real video (after Step 5): Step 6 with the Step 7 matcher and Hindi alerts
python -m backend.cart.run results/action_live/shop_cam1_20261215 \
    --bills data/bills/2026-12-15.csv --start "2026-12-15 17:40:00" \
    --counter-zone 0.65,0.3,1,1 --staff-zone 0.8,0,1,0.3 \
    --matcher fuzzy --alert-lang hi
python -m nlp.ask "hidden items today"

# 3. the numbers for the report
python -m nlp.evaluate                     # results/nlp/metrics.md
python -m nlp.evaluate --pairs data/my_pairs.csv   # your own labelled pairs
```

PostgreSQL works the same: set `DRISHTICART_DB` (see Step 6) or pass `--db`.

**Which match mode?** With the fine-tuned Step 4 detector (one class,
`product`) keep Step 6 in `count` mode: the camera cannot name products, the
matcher gives every line 0.5, and Step 7 still names the **billed** items and
writes the alerts. Switch to `--match-mode name --matcher fuzzy` once the
camera gives product names (a product classifier on the crops, or labelled
shelf zones). The demo shows `name` mode with made-up labels.

## How it works

**NER, one bill line** (`ner.py`):

1. Sizes by regular expression: `500GM`, `1.5 ltr`, `1/2 kg`, `4x100g`
   -> `(500, g)`, `(1500, ml)`, pack count 4.
2. Tokens: lowercase, `Parle-G` -> `parle g`, Hindi script kept.
3. Short forms: the lexicon's list (`gd` -> good, `dm` -> dairy milk), then
   two guesses for unknown tokens: **letters in order** inside a lexicon word
   (`btr` -> butter, `ndl` -> noodles, `tta` -> tata; only for 3-6 letter
   tokens with at most one vowel) and **spelling** by fuzzy ratio >= 85
   (`bislery` -> bisleri, `lifebouy` -> lifebuoy).
4. **Chunking** by longest match against the gazetteer, on spelling-folded
   words: brand before product before variant, so `Cadbury Dairy Milk` is one
   BRAND (not milk) and `Maggi Masala` keeps masala as a variant.
5. Output: BIO tags (`prl/B-BRAND g/I-BRAND bisc/B-PRODUCT`), and a record:
   brand (the most specific: Good Day over Britannia), product kinds, size,
   variants, unknown words.

```
'PRL G BISC 100G'        -> Parle-G biscuit 100 g       (prl -> parle)
'TATA NAMAK 1KG'         -> Tata salt 1 kg              (namak = salt)
'MAGGI 2MIN NDL MSL 70G' -> Maggi noodles 70 g          (msl -> masala, a variant)
'CDBRY DM 50G'           -> Dairy Milk 50 g
'Lifebouy soap 4x100g'   -> Lifebuoy soap 100 g x4      (spelling)
'अमूल दूध 500ml'           -> Amul milk 500 ml
```

**Matching score** (`matcher.py`, every number a GUESS):

| Case | Score |
|---|---|
| camera label says nothing (`product`, `unknown`) | 0.50 (fits any line; count mode unchanged) |
| same brand line (Good Day / BRIT GD DAY) | 0.95 |
| company vs its line (Britannia biscuit / Good Day) | 0.75 |
| two lines of one company (Good Day / Marie Gold) | 0.35 |
| different companies (Parle-G / Good Day) | 0.05 |
| known brand vs an unknown name (Amul ghee / Gowardhan ghee) | 0.45 |
| only kinds known, they overlap (milk / Doodh 500ml) | 0.80 (0.70 for COCO labels like `bottle`) |
| kinds do not overlap (milk / Cadbury Dairy Milk) | 0.10, and caps a brand match at 0.20 (Tata salt / Tata tea) |
| sizes more than 15% apart | -0.15 |
| nothing known on one side | fuzzy token-set ratio x 0.9 (store brands not in the lexicon) |

Step 6 pairs an item with a line at `min_name_score` 0.6.

**Alert text** (`alerts.py`): templates filled from `checks.details`, with
plural rules, list joining ("A, B and C"), 12-hour clock ("5:42 pm" /
"शाम 5:42 बजे"), product names from the NER, and a different sentence per
finding (not scanned / hidden and not billed / hand movement only / no bill).
When the camera label is `product`, the alert says the camera cannot tell which
item, and lists what **was** billed so staff know what to look for.

**Questions** (`query.py`):

1. Spelling of keywords fixed by fuzzy ratio (`unscaned` -> unscanned).
2. Time words -> a window (`timeparse.py`). "kal" is read as yesterday; "after
   5" means 5 pm (1-7 without am/pm is pm, GUESS for shop hours); no time
   words means all dates.
3. Keyword phrases -> slots: target (items / alerts / bills / cart /
   customers), kind (not billed, hidden, hidden but paid, no bill, hand movement
   only), operation (list, count, per hour, per product), severity, staff status,
   customer number, bill number. English and Hinglish phrases (chhupaya, bina
   bill, scan nahi, kitne, grahak).
4. Leftover words that the NER reads as a product ("Good Day", "maggi") filter
   by the FuzzyMatcher against camera labels and bill lines.
5. A database query (SQLAlchemy, same on PostgreSQL and SQLite), then an answer
   sentence written from the rows, the table, and **"I read this as: ..."** so a
   wrong reading is easy to spot.

```
Q: unscanned items today
A: 4 items may not have been billed today (15 Dec): 1 not scanned, 1 hidden, not billed,
   1 no bill linked, 1 hand movement only. 4 alerts are still waiting for a staff decision.
Q: what did customer 2 pick?
A: Customer 2 (demo_step7) picked 3 items: Amul butter at 5:40 pm, Maggi noodles at
   5:40 pm and Good Day at 5:41 pm. (Customer numbers are temporary and restart for every video.)
Q: kya aaj kuch chhupaya gaya?
A: 2 items went into a bag or pocket today (15 Dec): 1 hidden, not billed, 1 hidden but billed.
```

For Step 8: `ask(engine, text).to_dict()` gives `text`, `understood`,
`columns`, `rows` as JSON; `write_alert(row, lang)` gives the alert in the
staff member's language from any stored check.

## Test results so far (sandbox, made-up data)

* `tests/test_nlp.py`: 15 checks pass, including end to end on SQLite **and a
  real PostgreSQL 16 server**. All 45 repo tests pass (`python -m pytest tests -q`).
* `python -m nlp.evaluate` on the hand-written sets in `nlp/data/`:

| Test | Step 6 SimpleMatcher | plain fuzzy (rapidfuzz WRatio) | Step 7 NER + fuzzy |
|---|---|---|---|
| Camera label vs bill line, dev set (87 pairs) | 52% | 56% | 100% |
| Same, unseen set (50 pairs) | 56% | 56% | 100% (96% on the first run, see below) |

| Test | Result |
|---|---|
| NER on 52 bill lines (brand, product, size) | F1 1.00 |
| Question reading, dev (32 questions) | 100% every slot right (88% on the first run) |
| Question reading, unseen (16 questions) | 100% every slot right |
| Speed | about 0.05 ms per name pair, CPU |

**Read these numbers with care.** The same person wrote the lexicon, the rules
and the test sets, so they are far too kind. The "unseen" pair set was written
after the rules and scored once: it found 2 mistakes (Parle-G vs Parle
Krackjack scored as the same; "MDH" read as Mother Dairy), both bugs in a rule,
which were fixed. The question set's first run found 4 parser bugs, also fixed.
For the report, collect 100+ real bill lines from your shop's billing software,
label them (`camera_label,bill_name,same`), and run `python -m nlp.evaluate
--pairs`; expect lower numbers, mainly from brands and short forms not in the
lexicon. That table (word list vs plain fuzzy vs NER + fuzzy) is the
classical-vs-improved comparison for the NLP part.

* Demo (`python -m nlp.demo`), `name` mode: the Step 6 word list calls **7**
  items "not scanned" (it cannot read `PRL G BISC` or `TATA NAMAK`); Step 7
  calls **1**, the right one (customer 2's Good Day).

## Known limits (good material for the report)

* **The lexicon is the model.** A brand or short form it does not know falls
  back to plain fuzzy matching, which is weak for short POS codes. Each shop
  needs 15-30 minutes adding its own brands to `lexicon.yaml`.
* **The camera still cannot name products** with the one-class Step 4
  detector. Until a product classifier exists, name matching only helps the
  alert text, not the cart check.
* **Rule-based NER** does not learn; a trained tagger (CRF or a small
  transformer on 500+ labelled bill lines) would cope better with new formats.
* **Question reading is keyword-based.** It handles the question types in
  `queries_gold.yaml`; unusual phrasing may be read wrongly. The "I read this
  as" line is there so the user notices. Answers are in English even for
  Hinglish questions.
* Time words assume shop hours ("after 5" = 5 pm) and read "kal" as
  yesterday.
* Hindi and Hinglish sentences are templates that no native speaker has checked yet; have a Hindi
  speaker check them before showing them to staff.

## Ideas for the report (optional extensions)

* **Entailment (Unit 6):** check that a generated alert sentence is supported
  by the check's data, e.g. a small NLI model (`cross-encoder/nli-deberta-v3-small`)
  scoring "the bill has 2 items" against the alert. Useful as a safety check
  that templates never claim more than the data says.
* **spaCy EntityRuler:** the same lexicon as spaCy patterns, to compare with
  this hand-written chunker.
* **Optional LLM path:** send the slots (never video or images) to an LLM to
  rephrase answers; keep the rule-based reading as the source of truth.
