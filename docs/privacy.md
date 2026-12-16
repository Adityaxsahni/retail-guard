# Privacy, fairness and the DPDP Act 2023

The specification asked for an automatic POS lock and for storing "customer identities". Both conflict with
v1's design (no face storage, nothing automatic) and with the Digital Personal Data Protection Act, 2023
principles of data minimisation and purpose limitation. **Decision taken with the project owner
(15 Dec 2026):** build the lock as a **hold pending staff review**, and identify customers only by the **code
they scan**.

| Spec item | What we built | Why |
|---|---|---|
| "lock the terminal ... until an admin overrides the flag or the merchandise is surrendered" | the lock exists and blocks billing (423), but it is a *hold*: only a person releases or escalates it, the cashier screen says "do not accuse", and the alert text says "may have" | an ML false alarm must not become an accusation; humans decide (see the real-video false alarms in Evaluation) |
| "persisting customer identities" | `customers.external_code` = pass / QR code. `name`, `phone` columns exist (spec) but stay NULL unless `ALLOW_CUSTOMER_PII` is set with written consent | minimisation: the hold only needs a code |
| video evidence | 10 s clips only, heads blurred **on the edge box** before any frame leaves it, SHA-256 stored, deleted after `clip_retention_days` | no continuous recording, no biometric data |
| tracking | temporary per-visit track ids; no face recognition, no re-identification across visits | |
| accountability | every check, hold, release, override, decision, clip view and config change in `audit_log` | the store can show who decided what |
| notice | consent signage at the entrance (v1 mind map); pass scanning is voluntary for the store to require | |

Residual risks (honest): a pose model can be biased by body type, clothing (sarees, dupattas, burqas move
differently) or disability; the synthetic training data covers none of that. Real training data must include
diverse shoppers, and false-alarm rates must be checked per group before use.
