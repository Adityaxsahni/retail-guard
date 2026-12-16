# Privacy, fairness and the DPDP Act 2023

## What changed (16 Dec 2026)

Until v2.0 the design was "no faces": heads blurred, no face model, no way to recognise anyone across visits.
**The project owner then decided to add full face recognition: every customer a camera sees clearly is
recognised and given a visitor profile, so the store knows repeat visitors and can keep a watchlist.** That is
processing of biometric personal data, so this page was rewritten. It says what the system does now, what it
keeps, and the risks that remain. It is a student project's design summary, not legal advice.

Earlier decisions still stand (15 Dec 2026): the POS lock is a **hold pending staff review**, and customers are
identified at the till only by the **pass code** they scan.

## What the system does with faces

```
camera frame (on the edge box, in memory)
  -> YOLOv8-pose finds the person          (as before)
  -> YuNet finds the face in the top of the person box, SFace turns it into 128 numbers
  -> mean of 3 looks is sent to the store server: camera, track id, the 128 numbers. No picture.
  -> the face crop is dropped; the frame's heads are blurred before it is buffered, streamed or saved (as before)
store server
  -> cosine match against the store's visitor profiles (threshold 0.363, OpenCV's published SFace value)
  -> same visitor: update the profile (running mean), count a new visit after 30 min away
  -> no match: new pseudonymous profile V-00042
  -> an incident on that track is linked to the visitor; staff see "V-00042, 3 visits" on it
  -> a watchlisted visitor coming in shows a notice to supervisors. Nothing else happens.
```

## Rules the code enforces

| Rule | Where |
|---|---|
| **Off by default.** `face.enabled` cannot be switched on until an admin confirms the consent notice is up (`face.signage_confirmed`); the API refuses otherwise. | `server/main.py` settings, `server/models.py` defaults |
| **No face pictures, anywhere.** The edge sends only the embedding. Live frames and evidence clips keep heads blurred. | `edge/faces.py`, `edge/worker.py`, `edge/ring_buffer.py` |
| **Encrypted at rest.** Embeddings are stored AES-256-GCM encrypted (`FACE_KEY`), decrypted only in the server's memory to match. | `server/faces.py` |
| **Pseudonymous.** A profile is a code (V-00042), visit count, first and last seen, sightings (camera, time). Name and phone stay NULL as before; a profile links to a pass code only if that person scanned one. | `face_profiles`, `face_sightings` |
| **Retention.** Profiles not seen for `face.retention_days` (default 30) are deleted, with their sightings; watchlisted ones after `face.watch_retention_days` (default 180). Runs every 10 minutes. | `faces.purge()` |
| **Erasure on request.** A supervisor deletes a profile at once (reason required); an admin can erase all profiles. Incidents stay, unlinked. | `POST /api/faces/{code}/erase`, `/api/faces/erase-all` |
| **A person decides.** A watchlist match never opens an incident, holds a till or blocks anyone. It is a notice: "look, don't act on the match alone". Adding someone needs a written reason. | `faces.observe()`, staff app Visitors page |
| **Need to know.** Only supervisors and admins see visitors; cashiers do not. Every profile view, watchlist change and erasure is in the audit log. | `server/main.py`, `audit_log` |

## What is stored

| Data | Stored? | How long |
|---|---|---|
| Live video | No; the last 5 s in memory | seconds |
| Evidence clip (heads blurred) | when an alert fires | `clip_retention_days` (30) after the incident closes |
| Body keypoints, boxes of products and bags at the event | in the incident's details | as the incident |
| **Face embedding (128 numbers, encrypted)** | **when recognition is on, one per visitor** | **30 days after the last visit (watchlist: 180)** |
| Face sightings (camera, time, match score) | when recognition is on | 30 days |
| Face pictures | never | |
| Pass code, cart, bill | yes | the store's billing records |
| Name, phone | no, unless `ALLOW_CUSTOMER_PII` with written consent | until deletion is asked |
| Staff actions | audit log | for accountability |

## DPDP Act 2023 and Rules 2025: how this lines up, and where it does not yet

The DPDP Rules were notified in November 2025 with obligations phased in over about 18 months, so by the time
a store runs this they apply in full.

* **Consent (Section 6).** Consent must be free, specific, informed, unconditional and unambiguous, given by a
  clear affirmative action. **A sign at the door is notice, and probably not consent on its own.** For a real
  deployment the honest options are: (a) recognise only people who opted in (e.g. when they get a store pass,
  with a tick box and the notice text), or (b) take legal advice on whether a "legitimate use" under Section 7
  covers theft prevention. The code has the consent gate and the notice text; it does not yet record a
  per-person opt-in. That is the biggest open gap.
* **Notice (Section 5).** The Settings page shows the notice text to put up (English and Hindi), with retention
  and how to opt out or ask for erasure.
* **Purpose limitation.** Recognition is used for repeat-visit counts linked to loss prevention and the staff
  watchlist; not marketing, not sharing.
* **Storage limitation and erasure (Sections 8(7), 12).** Automatic retention and on-request erasure, both
  built.
* **Security safeguards (Section 8(5)).** Encryption at rest, role-based access, audit log. Set `FACE_KEY`
  (32 random bytes, base64) in production; without it the key is derived from `TOKEN_SECRET`.
* **Opt-out.** Erasure deletes a profile, but the next visit creates a new one. A true "do not recognise me"
  needs a kept suppression template, which itself is biometric data. Not built; staff can erase again, or the
  store can run opt-in only.
* **Children.** Faces of under-18s are processed like anyone else's, which the Act restricts (Section 9).
  Not solved; another reason to prefer opt-in.

## Residual risks (honest)

* **Wrong matches.** SFace's threshold was set on LFW celebrity photos, not on low, angled CCTV. Two people can
  match (false match) or one person can get two profiles. Watchlist notices therefore say "look first", and the
  threshold is a setting. Measure false match rates on your own cameras before trusting the watchlist.
* **Bias.** Face models are less accurate for some skin tones, ages and for faces partly covered (dupatta,
  hijab, masks). Pose models have their own bias (sarees, burqas move differently). Check error rates per group.
* **Function creep.** A watchlist shared between stores, or used to refuse entry, would be a different system
  with much bigger risks. The code keeps profiles per store and never blocks anyone; keep it that way.
* **Breach impact.** A leaked embedding cannot be changed like a password. Encryption, short retention and
  few people with access are the mitigations.

## Fair treatment

Alert text never accuses: it says "may have" and asks staff to watch the clip. The cashier's hold screen does
not say why. A watchlist notice is not proof of anything. Staff training should stress both, and the dashboard
shows how often alerts turn out to be false alarms.
