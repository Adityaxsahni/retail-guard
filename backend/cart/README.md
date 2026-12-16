# Step 6: Virtual cart and billing check

Steps 4 and 5 say **who** (a temporary ByteTrack ID) did **what** (pick,
put back, hide) and **when**. Step 6 turns that into a **virtual cart** per
customer, stores it in **PostgreSQL**, links each **bill** printed at the
counter to the customer who stood there, and compares the two. If an item
was not billed, it writes a **silent alert** with an evidence clip for staff,
who decide. Nothing happens automatically.

Everything also runs **without a database server**: leave `DRISHTICART_DB`
unset and the same code uses a SQLite file in `data/processed/`.

## Privacy

* A customer is `(video, temporary track ID)` and nothing more. No face, image,
  name or phone number goes into any table. IDs restart for every video, so
  nobody is followed across visits.
* Evidence clips are cut from Step 5's `overlay.mp4`, where heads are already
  blurred.
* Alerts are worded "please check", never as an accusation. The `status`
  column leaves `pending` only through `staff.py approve` / `dismiss` (Step 8
  puts these on the dashboard), and every decision records who made it.
* `staff.py purge --days 30` deletes old carts, bills and closed alerts
  (DPDP: keep data only as long as needed). Approved alerts stay until staff
  delete them.

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting. Hand-picked numbers are marked `GUESS`. Database URL |
| `events.py` | Reads Step 4/5 output: `events.csv`, `people.csv`, `meta.json` |
| `cart.py` | Events -> virtual cart per customer (pick, put back, conceal; joins Step 4 and Step 5) |
| `billing.py` | Bills CSV; links each bill to the customer at the counter; finds staff |
| `match.py` | Cart vs bill: unscanned, hidden and not billed, hidden but paid. **Step 7 name-matching hook** |
| `alerts.py` | Alert sentence ("Customer 14 picked 2 items and scanned 1 at 5:42 pm") and clip cutting |
| `db.py` | PostgreSQL / SQLite tables (SQLAlchemy Core), save, staff decision, purge |
| `run.py` | One video + its bills -> database, `report.md`, `checks.json`, clips |
| `staff.py` | Command-line list / show / approve / dismiss / purge (Step 8 replaces it with the dashboard) |
| `demo.py` | Made-up 5-minute shop with 9 people, to see every case without a video |
| `../../docker-compose.yml` | PostgreSQL 16 in Docker |
| `../../tests/test_cart.py` | 17 checks: cart rules, linking, matching, database, staff decisions, clips |

Small changes to earlier steps, so Step 6 has what it needs:

* `cv/deep/interactions.py`: new **putback** event. A picked product that sits
  1 s (`putback_s`, GUESS) not held and off the person's body is back on a
  shelf and leaves the cart. It can be picked again.
* `cv/deep/detector.py`: remembers each product track's class name
  (`product` for the fine-tuned model, `bottle`, `book`... for stock COCO).
  This is the item's **camera label**.
* `cv/action/live.py`: `events.csv` gains a `label` column; new `people.csv`
  (where each customer stood, boxes only) and `meta.json` (FPS, frame size).
  `cv/deep/track.py` writes the same `events.csv` columns.

## Run it

```bash
pip install -r requirements.txt          # adds sqlalchemy and psycopg

# 0. see it work with made-up data (SQLite, nothing to set up)
python -m backend.cart.demo
python -m backend.cart.staff list
python -m backend.cart.staff show 3
python -m backend.cart.staff approve 3 --by "Ramesh (counter)" --note "found in bag, billed"
python tests/test_cart.py

# 1. PostgreSQL instead of SQLite (Docker Desktop on Windows / Mac works too)
docker compose up -d db
export DRISHTICART_DB=postgresql+psycopg://drishti:drishti@localhost:5432/drishticart
#   Windows cmd: set DRISHTICART_DB=...    PowerShell: $env:DRISHTICART_DB="..."
python -m backend.cart.demo

# 2. a real video: Step 5 first, then Step 6 with the bills printed meanwhile
python -m cv.action.live --video data/own_clips/shop_cam1_20261215.mp4
python -m backend.cart.run results/action_live/shop_cam1_20261215 \
    --bills data/bills/2026-12-15.csv --start "2026-12-15 17:40:00" \
    --counter-zone 0.65,0.3,1,1 --staff-zone 0.8,0,1,0.3 --camera cam1_top
```

**Bills file** (one row per bill line; export from the billing software, or
type it for your test clips). `time` can be a full date-time or just `HH:MM:SS`
(same day as `--start`). `customer` is optional: fill it to link by hand.

```
bill_no,time,item,qty,price,customer
B-101,2026-12-15 17:40:57,Bisleri Water 1L,1,20,
B-101,2026-12-15 17:40:57,Parle-G Biscuit 100g,1,10,
B-102,2026-12-15 17:41:58,Maggi Noodles 70g,2,14,
```

**Zones** are `x1,y1,x2,y2` as fractions of the frame (0,0 = top left). Open
one frame of your camera, note where customers stand to pay (counter zone) and
where the shopkeeper stands (staff zone).

**`--start`** is the clock time of the first frame. Without it, the video
file's modified time minus its length is used, and a warning is printed.

## How it works

**Cart rules** (`cart.py`), per temporary customer ID:

| Event | Effect on the cart |
|---|---|
| Step 4 pick (product track held 0.5 s) | new item with the camera label, evidence `track` |
| Step 4 putback | that item -> `put_back` (out of the cart) |
| Step 4 conceal (held product vanished on the body / in a bag) | that item -> `concealed` |
| Step 5 pick within 3 s of a Step 4 pick (`fuse_s`, GUESS) | same item, evidence `track+pose` |
| Step 5 pick alone | new item `unknown`, evidence `pose` (product not seen, e.g. behind a shelf) |
| Step 5 conceal | joins a Step 4 conceal within 3 s, else marks the customer's latest item `concealed`, else adds an unknown hidden item |

**Staff.** People who spend at least half their time in the staff zone are
not customers: restocking is not a cart.

**Linking a bill to a customer.** For each bill, look at the 30 s before it
was printed (and 5 s after). The customer who was in the counter zone for most
of that time gets the bill; ties go to someone with items in the cart. With no
counter zone, anyone in view counts (weaker; the report says which was used).
Two bills for one customer are added together. A `customer` value in the bills
file always wins.

**Matching** (`match.py`). The bill's units are paired with cart items in this
order: items visible in the cart, then items seen only from hand movement,
then hidden items **last**. What reaches the counter is what the customer put
on it, so a hidden item is the likeliest one missing. If the bill covers
everything (hid it in their own bag but paid, common in Indian shops), there
is **no alert**; the report notes "went into a bag but was billed".

Two match modes:

* `count` (default): any camera item may pair with any billed unit; names
  only decide which pairs come first. The fine-tuned Step 4 detector has a
  single class, `product`, so the camera cannot tell Maggi from Parle-G. Count
  is the honest comparison for now.
* `name`: an item only pairs with a bill line whose name matches
  (`min_name_score` 0.6). Use this when Step 7 or a product classifier gives
  real names.

**Step 7 hook.** Name matching is one method, `score(camera_label,
bill_name) -> 0..1`. `SimpleMatcher` does exact words plus a small
synonym list (`bottle` -> water, Bisleri, cola...). Step 7 passes its own
NER + fuzzy matcher with the same method: `run(..., matcher=FuzzyMatcher())`.
Nothing else changes. From the command line: `--matcher fuzzy` (and
`--alert-lang en|hi|hinglish` for Step 7's alert sentences). See `nlp/README.md`.

**Result per customer** (`checks` table):

| Kind | When | Severity |
|---|---|---|
| `ok` | everything in the cart was billed | none (stored as `no_issue`, no alert) |
| `mismatch` | a hidden item was not billed | **high** |
| `mismatch` | a visible item was not billed | medium |
| `mismatch` | only a hand-movement-only item was not billed | low |
| `no_bill` | items in the cart, no bill linked | low (medium if something was hidden) |

Customers who only browsed, or put everything back, get no row.

**Evidence clips.** `clips/check_<id>.mp4` covers the flagged items' pick and
hide moments (3 s padding; for an unscanned item, every visible pick, because
a `product` label cannot say which one was missed).
`clips/check_<id>_counter.mp4` is the 10 s at the counter before the bill.

**Re-running** a video replaces its carts, bills and pending alerts, but
keeps any alert staff have already approved or dismissed.

## Database tables

| Table | One row per | Main columns |
|---|---|---|
| `videos` | processed video | name, camera, started_at, duration_s |
| `cart_items` | item a customer picked | video_id, customer (track ID), camera_label, status, evidence, t_pick / t_putback / t_conceal, picked_at |
| `bills` | bill printed during the video | bill_no, billed_at, customer, link (manual / counter_zone / in_view / none), link_note |
| `bill_lines` | scanned line | bill_id, name, qty, price |
| `checks` | customer result / alert | kind, severity, picked, scanned, n_unscanned, n_concealed_unpaid, alert_text, details (JSON), t_from / t_to, clip_path, **status, decided_by, decided_at, staff_note** |

Step 7 reads `checks.details` and `alert_text`; Step 8's FastAPI app reads
`checks` for the live alert list and writes the staff decision through
`db.decide()`.

## Test results so far (sandbox, no real data)

* `tests/test_cart.py`: 17 checks pass on SQLite **and on a real PostgreSQL
  16 server** (`DRISHTICART_TEST_PG=... python tests/test_cart.py`). All 30
  repo tests pass (`python -m pytest tests -q`), including the new put-back
  check in `test_deep_interactions.py`.
* Demo (made-up events, 9 people): every case comes out as intended.

| Customer | What happened | Picked | Scanned | Result |
|---|---|---|---|---|
| 1 | 2 items, billed 2 | 2 | 2 | ok |
| 2 | 3 items, billed 2 | 3 | 2 | medium: 1 not scanned |
| 3 | hid 1 of 2 items, billed 1 | 2 | 1 | **high**: hidden and not billed |
| 4 | hid 1 item (hands only), billed 1 | 1 | 1 | ok, "went into a bag but was billed" |
| 5 | picked, put back, picked another, billed 1 | 1 | 1 | ok |
| 6 | 1 item, never at the counter | 1 | 0 | low: no bill |
| 7 | 1 item + 1 from hand movement only, billed 1 | 2 | 1 | low: hand movement only |
| 8 | walked past the counter | 0 | 0 | no row |
| 9 | shopkeeper restocking | | | ignored as staff |

* Whole chain on a short generated video through `cv.action.live` (detector,
  pose and model replaced by stand-ins, since torch is not installable in the
  sandbox): `events.csv` has the new `label` column, `people.csv` and
  `meta.json` are written, Step 6 reads them, and an 8 s evidence clip is cut
  from `overlay.mp4`.

No real accuracy numbers yet: they need your own shop clips **with the bill
for each one**. When recording Step 2 clips at the counter, write down the
bill (or print it) so Step 6 can be tested for real.

## Known limits (good material for the report)

* **One camera must see both the shelf and the counter.** IDs are per video
  and per camera; a customer who walks out of view and back gets a new ID and
  their cart is split. Fine for a small kirana with one camera; a bigger shop
  needs cross-camera matching (future work, and harder to keep privacy-safe).
* **The camera cannot read product names.** With the single-class detector,
  matching is by count. Two cheap items picked and two expensive ones billed
  look fine. Real names need a product classifier or Step 7 on clearer labels.
* **Bill linking is by position and time.** Two customers paying together, or
  a family where one person picks and another pays, link wrongly. Staff can
  fix a link by typing `customer` in the bills file.
* **ID switches (Step 4)** split one customer into two carts: one looks like
  "no bill", the other like "picked 0, scanned 2". The demo would show this as
  a low alert; staff see it in the clip.
* **Missed picks** (product hidden by a shelf, Step 4 misses it, Step 5 does
  not fire) mean an item is billed that the cart never saw: harmless (counted
  as `extra_billed`), but a hidden item missed the same way is never flagged.
* Every number marked `GUESS` (fuse 3 s, link window 30 s, put-back 1 s,
  zones) was set by hand. Tune them on your clips.
