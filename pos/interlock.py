"""POS interlock middleware: drop-in guard for any billing application.

A till calls `before_billing()` when the customer's pass / QR is scanned and
`checkout()` to bill. The backend is the source of truth: if the customer has
an active security flag the terminal is put on HOLD and billing is refused
(HTTP 423) until a supervisor clears / overrides it, or the item is surrendered.

    from pos.interlock import PosInterlock, OnHold
    till = PosInterlock("http://store-server:8000", terminal="POS-1", username="cashier", pin="3333")
    d = till.before_billing("C-1003")
    if d.on_hold:
        show_lock_screen(d.reason)          # call a supervisor; do not accuse anyone
        d = till.wait_until_released("C-1003", timeout_s=600)
    receipt = till.checkout("C-1003", [("ELE-CABLE-C", 1)])

    @till.guard                            # decorator style: wraps your own billing function
    def bill(customer_code, lines): ...

Backend unreachable? `fail_mode` decides: "open" (default: keep selling, mark
the sale UNVERIFIED in the local log so a supervisor can check it later) or
"closed" (refuse to bill). A shop cannot stop selling because Wi-Fi dropped,
and a security check that silently passes must at least be visible, hence the log.

Try it from a terminal:  python -m pos.interlock C-1003 --api http://127.0.0.1:8000
"""
import functools
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

log = logging.getLogger("pos.interlock")


class OnHold(Exception):
    def __init__(self, decision):
        super().__init__(decision.reason)
        self.decision = decision


class NeedsReview(Exception):
    """Items seen in the virtual cart were not scanned: ask the customer, scan or mark returned."""

    def __init__(self, missing):
        super().__init__(f"{len(missing)} item(s) not scanned")
        self.missing = missing


@dataclass
class Decision:
    status: str                      # CLEAR | FLAGGED | OVERRIDDEN | UNVERIFIED
    on_hold: bool
    reason: str = ""
    cart: list = field(default_factory=list)
    incidents: list = field(default_factory=list)
    latency_ms: float = None


class PosInterlock:
    def __init__(self, api, terminal, username=None, pin=None, token=None, fail_mode="open", timeout_s=2.0,
                 offline_log="pos_unverified.jsonl", client=None):
        self.api, self.terminal, self.fail_mode = api.rstrip("/"), terminal, fail_mode
        self.http = client or httpx.Client(base_url=self.api, timeout=timeout_s)
        self.offline_log = Path(offline_log)
        self.token = token or self._login(username, pin)

    def _login(self, username, pin):
        r = self.http.post("/api/auth/login", json={"username": username, "pin": pin})
        r.raise_for_status()
        return r.json()["token"]

    def _post(self, path, body):
        return self.http.post(path, json=body, headers={"Authorization": f"Bearer {self.token}"})

    def _unverified(self, customer_code, why):
        rec = {"ts": time.time(), "terminal": self.terminal, "customer": customer_code, "why": str(why)}
        with self.offline_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log.warning("security check unavailable (%s): %s", why, "selling UNVERIFIED" if self.fail_mode == "open"
                    else "billing refused")

    def before_billing(self, customer_code) -> Decision:
        t = time.perf_counter()
        try:
            r = self._post("/api/pos/check-flag", {"terminal_code": self.terminal, "customer_code": customer_code})
        except httpx.HTTPError as e:
            self._unverified(customer_code, e)
            if self.fail_mode == "closed":
                return Decision("UNVERIFIED", True, "Security server unreachable: billing paused (fail-closed).")
            return Decision("UNVERIFIED", False, "Security server unreachable: sale logged as unverified.")
        ms = (time.perf_counter() - t) * 1000
        if r.status_code == 423:
            d = r.json()["detail"]
            return Decision("FLAGGED", True, d.get("message", "terminal on hold"), latency_ms=ms)
        r.raise_for_status()
        b = r.json()
        return Decision(b["status"], b["locked"], (b.get("lock") or {}).get("lock_reason") or b.get("message", ""),
                        b.get("cart", []), b.get("incidents", []), ms)

    def wait_until_released(self, customer_code, timeout_s=600, poll_s=2.0) -> Decision:
        """Polls until a supervisor releases the hold (the dashboard can also push via WebSocket)."""
        end = time.time() + timeout_s
        while time.time() < end:
            d = self.before_billing(customer_code)
            if not d.on_hold:
                return d
            time.sleep(poll_s)
        raise OnHold(d)

    def checkout(self, customer_code, lines, returned_item_ids=(), accept_missing=False):
        body = {"terminal_code": self.terminal, "customer_code": customer_code,
                "lines": [{"sku": s, "qty": q} for s, q in lines], "returned_item_ids": list(returned_item_ids),
                "accept_missing": accept_missing}
        r = self._post("/api/pos/checkout", body)
        if r.status_code == 423:
            raise OnHold(Decision("FLAGGED", True, r.json()["detail"].get("message", "on hold")))
        if r.status_code == 409:
            raise NeedsReview(r.json()["detail"]["missing"])
        r.raise_for_status()
        return r.json()

    def guard(self, fn):
        """Decorator: run the security check before your billing function; raise OnHold if held."""
        @functools.wraps(fn)
        def wrapper(customer_code, *a, **kw):
            d = self.before_billing(customer_code)
            if d.on_hold:
                raise OnHold(d)
            return fn(customer_code, *a, **kw)
        return wrapper


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Console till: check a customer and bill.")
    ap.add_argument("customer")
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--terminal", default="POS-2")
    ap.add_argument("--user", default="cashier")
    ap.add_argument("--pin", default="3333")
    ap.add_argument("--sku", action="append", default=[], help="SKU to bill (repeat)")
    ap.add_argument("--wait", action="store_true", help="wait for a supervisor if on hold")
    a = ap.parse_args(argv)
    till = PosInterlock(a.api, a.terminal, a.user, a.pin)
    d = till.before_billing(a.customer)
    print(f"{a.customer}: {d.status} ({d.latency_ms:.1f} ms) {d.reason}")
    if d.on_hold and a.wait:
        print("on hold: waiting for a supervisor...")
        d = till.wait_until_released(a.customer)
        print("released:", d.status)
    if not d.on_hold and a.sku:
        try:
            print(till.checkout(a.customer, [(s, 1) for s in a.sku]))
        except NeedsReview as e:
            print("not scanned:", [m["item_name"] for m in e.missing])


if __name__ == "__main__":
    main()
