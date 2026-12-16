# Testing

```bash
python -m pytest tests -q                                   # SQLite + fakeredis, ~15 s
TEST_DATABASE_URL=postgresql+psycopg://user@localhost/test python -m pytest tests/test_server.py -q
cd web && npm test
```

| File | Covers |
|---|---|
| `tests/test_server.py` (15) | login/roles, webhook HMAC + replay, idempotency, full hold -> escalate -> surrender -> bill flow, live hold when the customer is already at a till, manual override + hold, entry check-in -> track link -> cart, NLP name match at checkout, unlinked incident -> link, clip upload/download (+ token query), frames + heartbeat + health + settings validation, lock policy, Redis-down fallback to PostgreSQL, NLP search + filters, WebSocket push, POS middleware client incl. fail-open / fail-closed |
| `tests/test_edge.py` (5) | ST-GCN graph + shapes, normalisation invariance, 10 s ring-buffer clip (5 s pre / 5 s post), head blur touches only heads, detector fires on a scripted concealment and not on a normal shopper |
| `tests/test_cart.py`, `test_nlp.py`, `test_action.py`, `test_deep_interactions.py` (45) | v1 Steps 4-7, kept |
| `web/tests/format.test.mjs` (5) | time zone, money, CSV escaping, live list merge |

The backend tests also run against PostgreSQL 16, where the schema comes from the **Alembic migration**
(so model and migration are checked to agree). The dashboard was checked in headless Chrome (Playwright) at
1600 px: all pages load with no script errors, the POS hold unlocks live when a supervisor decides.
