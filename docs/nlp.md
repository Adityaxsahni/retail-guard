# NLP components (NLP course)

| Task | Code | Technique (syllabus link) |
|---|---|---|
| Alert text for every incident, in English, Hindi (Devanagari) and Hinglish | `nlp/incidents.py: incident_text` | template-based natural language generation with clock / plural / list rules reused from v1 `nlp/alerts.py` |
| Plain-language incident search | `nlp/incidents.py: parse_search, search` | slot-filling semantic parser: fuzzy spelling correction (rapidfuzz), time expressions (`nlp/timeparse.py`, English + Hinglish), keyword -> slot lexicon, fuzzy section names; the reading is shown back ("I read this as ...") |
| Camera label <-> bill line matching | `nlp/matcher.py` (v1 Step 7) | product NER (brand, kind, size) + fuzzy matching (NLP Unit 2) |
| v1 evaluation sets | `nlp/data/*`, `python -m nlp.evaluate` | NER P/R/F1, match accuracy, query accuracy |

Example alert (English): *"Customer C-1003 may have hidden an item (pocket or bag) on floor 1, Electronics at
9:15 pm (model confidence 97%). Their checkout is on HOLD until staff review the clip. Please review the
10-second clip before deciding."*

Hindi: *"शाम 9:15 बजे, फ़्लोर 1, Electronics में ग्राहक C-1003 ने शायद कोई सामान छुपाया (जेब या बैग में) (भरोसा 97%)। स्टाफ के फ़ैसले तक बिलिंग होल्ड पर है। ..."*

Wording rules: "may have", never "stole"; always points staff to the clip; the customer is a pass code.

Search examples (all tested in `tests/test_server.py`):

| Question | Read as |
|---|---|
| open concealment alerts on floor 1 today | status OPEN, behaviour CONCEALMENT, floor 1, today |
| kitne tearing alerts aaj | count, DAMAGE, today |
| escalated incidents last 7 days | status ESCALATED, last 7 days |
| consealment ground floor | spelling fixed -> CONCEALMENT, floor G |
| locked high incidents this week | severity HIGH, put a POS hold, this week |
