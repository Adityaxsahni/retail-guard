# POS integration layer

## Contract a till must follow

1. Customer scans their pass / QR at the counter -> `POST /api/pos/check-flag {terminal_code, customer_code}`.
2. `status: CLEAR` -> bill normally. The response also carries the **virtual cart** the cameras saw.
3. `status: FLAGGED, locked: true` -> show the hold screen, call a supervisor, do not accuse anyone.
   Every billing call for that terminal now returns **423 Locked**.
4. The hold ends only when a person acts: supervisor clears (false alarm), item surrendered, customer pays,
   or a supervisor uses **manual override** (incident stays open for review).
5. `POST /api/pos/checkout` -> 200 with the bill, 409 if camera-seen items were not scanned (scan them, mark
   them returned, or bill anyway which logs an UNSCANNED incident), 423 if a hold came in meanwhile.

Real billing software embeds `pos/interlock.py`:

```python
from pos.interlock import PosInterlock, OnHold, NeedsReview
till = PosInterlock("http://store-server:8000", terminal="POS-1", username="cashier", pin="3333",
                    fail_mode="open")
decision = till.before_billing("C-1003")      # ~1-5 ms on the shop LAN
if decision.on_hold:
    show_hold_screen(decision.reason)
    decision = till.wait_until_released("C-1003")
till.checkout("C-1003", [("ELE-CABLE-C", 1)])
```

`fail_mode="open"` keeps selling when the security server is unreachable but writes the sale to
`pos_unverified.jsonl` for a supervisor; `"closed"` pauses billing instead. The store chooses.

## States

<!-- diagram: states -->
```mermaid
stateDiagram-v2
  direction LR
  state "Terminal" as T {
    [*] --> IDLE
    IDLE --> SCANNING: pass scanned, CLEAR
    SCANNING --> LOCKED: pass FLAGGED / alert arrives while scanning / manual hold
    IDLE --> LOCKED: pass FLAGGED
    LOCKED --> SCANNING: staff clear / surrendered / paid / manual override
    SCANNING --> IDLE: checkout paid
  }
  state "Incident" as I {
    [*] --> OPEN: edge webhook
    OPEN --> ESCALATED: supervisor escalates (hold stays)
    OPEN --> RESOLVED: clear / surrendered / paid
    ESCALATED --> RESOLVED: clear / surrendered / paid
  }
```

## Rules enforced in code (`server/services.py`)

| Rule | Where |
|---|---|
| Flag lookup from Redis, PostgreSQL if Redis is down (response says `source`) | `get_flag` |
| A held terminal refuses every billing call with 423 | `require_unlocked` (called by `checkout`) |
| A held terminal refuses another customer's pass (423) | `check_flag` |
| An alert for a customer already at a till holds that till immediately | `ingest_incident` |
| Only SUPERVISOR+ can resolve, link, override or hold; CASHIER can only check and bill | route dependencies |
| A hold is released only when no OPEN/ESCALATED lock-worthy incident is left for that customer | `resolve_incident` |
| Manual override lets this checkout go through for 15 min; the incident stays OPEN | `override_terminal`, `OVERRIDE_GRACE` |
| Which behaviours hold the till is a store setting (`lock_on`) | Store Config |
| Every check, hold, release, override and decision is in `audit_log` with the person's name | `audit` |

## Virtual cart vs bill (from v1 Step 6 + Step 7)

Picks seen by the cameras become `cart_items` (IN_CART). At checkout each cart item is matched to a scanned
line by SKU, or, when the camera could only name it ("good day biscuit"), by the Step 7 **NER + fuzzy
product-name matcher** (`nlp/matcher.py`, score >= 0.6). Unmatched items come back as 409 `missing`.
Surrendered items become RETURNED, billed ones BILLED.
