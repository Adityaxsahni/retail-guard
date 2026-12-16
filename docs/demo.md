# Presentation runbook (live store)

The hosted store (`python -m server.live`, or the Hugging Face Space) runs five simulated cameras and a stream
of shoppers through the real pipeline. Open two windows side by side: **left** the staff app as a supervisor
on a laptop, **right** the staff app as a cashier on a phone (or a private window).

| # | Show | Do | Expected |
|---|---|---|---|
| 1 | Live store | Live screen | cameras online with moving shoppers, last 24 h counters, open alerts |
| 2 | Concealment -> hold -> surrender | as **admin**: Health -> commissioning walk-through -> *Staged concealment* with pass code C-9001 | ~20 s later an alert on Live with a 10 s clip (heads blurred). On the cashier's POS screen check pass C-9001: **on hold**. Supervisor opens the incident, watches the clip, presses **Item surrendered**: the hold lifts by itself |
| 3 | Damage -> customer pays | *Staged damage*, code C-9002 | DAMAGE alert on the apparel camera; **Customer pays** |
| 4 | False alarm | *Phone to own pocket* | ideally no alert; if one comes, show the clip and press **False alarm**: why a person decides |
| 5 | Override | trigger 2 again, hold the till, POS -> **Override** with a reason | till continues; incident stays open; audit trail shows who and why |
| 6 | Plain-language search | Incidents: *kitne damage alerts kal*, *open concealment alerts on floor 1 today* | sentence answer + filtered list |
| 7 | Hindi / Hinglish | Settings -> alert language | incident text switches language |
| 8 | Store settings | as admin: raise a threshold, save | the edge node picks it up within 5 s |
| 9 | Real video | `python -m edge.worker --camera CAM-REAL-01 --source vtest.avi` (local) | real people, heads blurred; any alert is a false alarm -> retraining on real data |

Questions to expect: *Why not lock automatically?* (false alarms on real video; DPDP; the hold is still a
lock). *How is the customer identified without a face?* (pass code at entry + track id). *Why ST-GCN over
LSTM?* (uses the skeleton graph; fewer false alarms on noisy keypoints). *Is 98% real?* (No: synthetic stick
figures; the real-video check shows false alarms.) *Are these real shoppers?* (No: the hosted store's cameras
and shoppers are simulated, the software processing them is the real system.)
