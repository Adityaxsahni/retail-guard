"""Plain alert sentences and the evidence clip for each check.

The text here is a simple template. Step 7 (nlp/alerts.py) writes fuller
sentences (product names, times, Hindi / Hinglish) from the same
`checks.details` JSON, and nlp/query.py answers questions like "unscanned items today".

Every alert is SILENT (dashboard / phone of staff, no sound in the shop) and
worded as "please check", never as an accusation. Nothing happens until a
staff member approves or dismisses it.
"""
from datetime import timedelta
from pathlib import Path


def clock(dt):
    """17:42 -> '5:42 pm' (Indian shops read 12-hour time)."""
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}"


def n_items(n):
    return f"{n} item" + ("" if n == 1 else "s")


def alert_text(kind, customer, res, when, bill_nos, n_live=0):
    who = f"Customer {customer}"
    if kind == "no_bill":
        return (f"{who} was seen with {n_items(n_live)} (last at {clock(when)}) and no bill was linked to them. "
                f"They may have paid out of camera view or left. Please check the clip.")
    bill = f" (bill {', '.join(bill_nos)})" if bill_nos else ""
    head = f"{who} picked {n_items(res.picked)} and scanned {res.scanned} at {clock(when)}{bill}."
    if kind == "ok":
        extra = (f" {n_items(len(res.concealed_paid))} went into a bag or pocket but was billed."
                 if res.concealed_paid else "")
        return head + " No issue." + extra
    parts = []
    if res.concealed_unpaid:
        parts.append(f"{n_items(len(res.concealed_unpaid))} possibly hidden (bag or pocket) and not billed")
    if res.unscanned:
        parts.append(f"{n_items(len(res.unscanned))} possibly not scanned")
    if res.unconfirmed:
        parts.append(f"{n_items(len(res.unconfirmed))} suggested by hand movement only (product not seen)")
    return head + " " + "; ".join(parts).capitalize() + ". Please check the clip before doing anything."


def clip_window(items, pad_s, duration_s=None):
    ts = [i.t_first for i in items] + [i.t_last for i in items]
    lo, hi = max(0.0, min(ts) - pad_s), max(ts) + pad_s
    if duration_s:
        hi = min(hi, duration_s)
    return round(lo, 2), round(hi, 2)


def cut_clip(video, t_from, t_to, out_path):
    """Copy [t_from, t_to] seconds of the overlay video (heads already blurred
    by Step 4/5) into its own file. Returns the path, or None."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_from * fps))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    for _ in range(int((t_to - t_from) * fps) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        wr.write(frame)
        n += 1
    cap.release()
    wr.release()
    return out_path if n else None


def wall(start, t):
    return (start + timedelta(seconds=t)).replace(microsecond=0)
