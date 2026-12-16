# DrishtiCart: demo video script and live demo checklist

## Part 1. Demo video script (about 4 minutes)

Record the screen at 1080p with your voice over it. Each scene lists what is on screen and what to say. Times are targets.

| # | Time | On screen | What to say |
|---|---|---|---|
| 1 | 0:00-0:20 | Title slide: "DrishtiCart: low-cost theft detection and billing check" with your names | "Small kirana stores lose money to items that are hidden or never billed. Systems that catch this cost too much and some act on face matching. DrishtiCart uses one ordinary CCTV camera and leaves every decision to staff." |
| 2 | 0:20-0:45 | Architecture diagram (Figure 4.1) | "Video goes through YOLOv8 and ByteTrack, then body pose and an LSTM label each customer's actions. Picked items go into a virtual cart, which is compared with the bill. Any gap becomes a silent alert." |
| 3 | 0:45-1:15 | Terminal: `python -m cv.classical.evaluate ... --vis 2`, then play the classical overlay video | "First, the classical baseline from our CV course: background subtraction, Canny edges and a HOG people detector. It is fast, about 100 frames per second on a CPU, but it only sees motion." |
| 4 | 1:15-1:45 | Play a Step 4/5 overlay video (boxes, temporary IDs, blurred heads, "pick" / "conceal" labels) | "The deep pipeline finds people, products and bags, gives each person a temporary number, and tracks their hands. Notice the heads are blurred and there is no face anywhere." |
| 5 | 1:45-2:30 | Dashboard (`python -m backend.app.serve --open`), then run `python -m backend.app.demo --live 30` and wait for the "New alert" card | "This is the staff dashboard. A new alert has just arrived. It is silent: no sound in the shop. Here is the alert text, the clip of the picking and hiding, and the virtual cart next to the bill." |
| 6 | 2:30-2:55 | Play the alert clip, type a note, press Approve, confirm. Open a low alert and press Dismiss | "Staff watch the clip and decide. Approve means something was missed; Dismiss means false alarm. The decision is saved with the name and time and is final. The system never stops or accuses anyone." |
| 7 | 2:55-3:20 | Switch Alert language to Hindi, then Hinglish | "Alerts can be read in English, Hindi or Hinglish." |
| 8 | 3:20-3:45 | Search box: "unscanned items today", then "kya aaj kuch chhupaya gaya?" | "The owner can ask questions in plain language. The system shows how it read the question, then the answer." |
| 9 | 3:45-4:10 | Table 10.2 (comparison) and Table 7.1 (privacy) | "Our classical vs deep comparison: [say the real numbers once you have them]. And the privacy design: no faces, blurred clips, temporary IDs, and staff make every decision, in line with the DPDP Act." |
| 10 | 4:10-4:20 | Closing slide with limitations and future work | "Next steps are real-shop testing, name-based matching and running on a Jetson Nano. Thank you." |

Recording tips: run the demo once before recording so clips are already converted; close other tabs and notifications; zoom the browser to 110-125% so text is readable; keep each terminal command visible for a second before pressing Enter.

Until real clips are run, say "on our test data" rather than quoting accuracy, and do not present the stand-in numbers as real results.

## Part 2. Live demo checklist

### The day before
- [ ] Fresh copy of the code on the demo laptop; `pip install -r requirements.txt` done (OpenCV must stay below 5).
- [ ] `python setup_check.py` passes.
- [ ] All tests pass: `for t in tests/test_*.py; do python $t; done`.
- [ ] `python -m backend.app.demo` run once, so demo alerts exist and clips are converted for the browser.
- [ ] Model weights copied to the laptop (`runs/detect/drishticart/weights/best.pt`, `runs/action/*.pt|pkl`) and the MediaPipe pose model in `models/`, so nothing downloads on the day.
- [ ] Overlay videos for 2-3 own clips (normal, pick, conceal) saved locally as a backup.
- [ ] Demo video (Part 1) saved on the laptop and on a USB drive.
- [ ] Report PDF and slides on the laptop and USB drive.
- [ ] Decide who speaks for which part, and rehearse the full run once with a timer.

### One hour before
- [ ] Laptop charged and on power; notifications and auto-updates off.
- [ ] Wi-Fi not needed: everything runs on localhost. Test with Wi-Fi off.
- [ ] If showing PostgreSQL: `docker compose up -d db` and set `DRISHTICART_DB`. Otherwise SQLite needs nothing.
- [ ] Terminal 1: `python -m backend.app.serve --open`; dashboard opens at http://127.0.0.1:8000 and shows "Live".
- [ ] Terminal 2 ready with `python -m backend.app.demo --live 30` typed but not run.
- [ ] Terminal 3 ready with a classical overlay command, or the overlay video open in a player.
- [ ] Staff name typed in the dashboard ("You are"), language set to English.
- [ ] At least one high alert left pending to approve live, and one low alert to dismiss.
- [ ] Projector: check resolution and browser zoom; the clip and text must be readable from the back.

### During the demo (same order as the video)
- [ ] Problem and architecture (1 minute).
- [ ] Classical overlay, then deep overlay with blurred heads.
- [ ] Start `demo --live 30`; point out the new alert arriving silently.
- [ ] Play the clip, approve one alert with a note, dismiss another.
- [ ] Switch language to Hindi or Hinglish.
- [ ] Ask "unscanned items today" and one Hinglish question.
- [ ] Show the comparison table and privacy table.

### If something fails
- Dashboard does not load: check Terminal 1 for errors; restart `serve`. Fallback: play the recorded demo video.
- No new alert appears: wait 30 s, then check Terminal 2 is running; the dashboard refreshes every 2 s.
- Clip does not play: ffmpeg missing; the app falls back to WebM. Fallback: play the overlay video file directly.
- Camera or live video fails: use recorded clips; say the live camera path is `cv.action.live`.
- Laptop fails: use the USB drive with the demo video and report on any computer.

### Likely viva questions to prepare
- Why pose keypoints rather than raw video for actions? (privacy, less data, works across clothing)
- Why does the classical method run faster but do worse?
- What happens when two people stand at the counter? (bill linking limitation; staff can correct it)
- How is this compliant with the DPDP Act? (no faces, blurred clips, notice, purge, human decision)
- What are the false staff alerts and why do they matter most?
- What would you need to deploy this in a real shop?
