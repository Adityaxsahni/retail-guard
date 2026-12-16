"""Build the virtual cart of every temporary customer id from Step 4 and 5 events.

Rules, in plain words:
  * Step 4 PICK (a product track was held long enough)  -> new item in that
    customer's cart, with the product's camera label.
  * Step 4 PUTBACK (the product was set down off the body) -> that item leaves the cart.
  * Step 4 CONCEAL (the held product vanished on the body / in a bag) -> that
    item is marked "concealed" (added first if no pick was seen).
  * Step 5 PICK (hand movement looked like taking something):
      - within `fuse_s` of a Step 4 pick by the same customer: same item, now
        seen by both steps (stronger evidence);
      - otherwise a new item with label "unknown" and evidence "pose" only
        (the product itself was not seen, e.g. hidden by a shelf).
  * Step 5 CONCEAL: joins a Step 4 conceal of the same customer within
    `fuse_s`, else marks that customer's latest item still in the cart as
    concealed, else adds an unknown concealed item.

A cart is keyed by the temporary ByteTrack id. IDs restart for every video and
nothing links a customer across visits: no face, no name, no phone number.
"""
from dataclasses import asdict, dataclass, field

from .config import CartConfig

IN_CART, PUT_BACK, CONCEALED = "in_cart", "put_back", "concealed"


@dataclass
class CartItem:
    item_no: int                      # 1, 2, ... within the video
    customer: int                     # temporary track id
    label: str                        # camera label: "product", "bottle", ... or "unknown"
    status: str = IN_CART             # in_cart / put_back / concealed
    evidence: list = field(default_factory=list)   # "track", "pose"
    product_track: int = None
    t_pick: float = None
    t_putback: float = None
    t_conceal: float = None
    p_pose: float = None              # Step 5 probability, if Step 5 saw it

    @property
    def in_cart(self):
        return self.status in (IN_CART, CONCEALED)

    @property
    def t_first(self):
        return min(t for t in (self.t_pick, self.t_conceal) if t is not None)

    @property
    def t_last(self):
        return max(t for t in (self.t_pick, self.t_putback, self.t_conceal) if t is not None)

    def to_dict(self):
        return asdict(self)


def build_carts(events, cfg: CartConfig = None, skip=()):
    """events: from events.load_events (sorted by time).
    skip: customer ids to ignore (staff). Returns {customer: [CartItem, ...]}."""
    cfg = cfg or CartConfig()
    items = []

    def new(customer, label, **kw):
        it = CartItem(len(items) + 1, customer, label or "unknown", **kw)
        items.append(it)
        return it

    def find_track(customer, product):
        cands = [i for i in items if i.customer == customer and i.product_track == product
                 and i.status != PUT_BACK]
        return cands[-1] if cands else None

    # pass 1: Step 4, the product tracks
    for e in events:
        if e["source"] != "step4" or e["customer"] in skip:
            continue
        c, q = e["customer"], e["product"]
        if e["type"] == "pick":
            new(c, e["label"], product_track=q, t_pick=e["t"], evidence=["track"])
        elif e["type"] == "putback":
            it = find_track(c, q)
            if it and it.status == IN_CART:
                it.status, it.t_putback = PUT_BACK, e["t"]
        elif e["type"] == "conceal":
            it = find_track(c, q) or new(c, e["label"], product_track=q, evidence=["track"])
            it.status, it.t_conceal = CONCEALED, e["t"]

    # pass 2: Step 5, the hand movement
    used = set()
    for e in events:
        if e["source"] != "step5" or e["customer"] in skip:
            continue
        c, t = e["customer"], e["t"]
        near = lambda i, key: getattr(i, key) is not None and abs(getattr(i, key) - t) <= cfg.fuse_s
        if e["type"] == "pick":
            cands = [i for i in items if i.customer == c and "track" in i.evidence and near(i, "t_pick")
                     and (i.item_no, "pick") not in used]
            if cands:
                it = min(cands, key=lambda i: abs(i.t_pick - t))
                used.add((it.item_no, "pick"))
                it.evidence.append("pose")
                it.p_pose = e["p"]
            else:
                new(c, "unknown", t_pick=t, evidence=["pose"], p_pose=e["p"])
        elif e["type"] == "conceal":
            cands = [i for i in items if i.customer == c and near(i, "t_conceal") and "track" in i.evidence
                     and (i.item_no, "conceal") not in used]
            if cands:
                it = min(cands, key=lambda i: abs(i.t_conceal - t))
                used.add((it.item_no, "conceal"))
                if "pose" not in it.evidence:
                    it.evidence.append("pose")
                it.p_pose = max(it.p_pose or 0, e["p"] or 0)
                continue
            # latest item of this customer that was in the cart at time t
            held = [i for i in items if i.customer == c and i.status == IN_CART and i.t_pick is not None
                    and i.t_pick <= t + cfg.fuse_s]
            if held:
                it = max(held, key=lambda i: i.t_pick)
                if "pose" not in it.evidence:
                    it.evidence.append("pose")
            else:
                it = new(c, "unknown", evidence=["pose"])
            it.status, it.t_conceal, it.p_pose = CONCEALED, t, e["p"]

    carts = {}
    for it in items:
        carts.setdefault(it.customer, []).append(it)
    return carts


def cart_summary(items):
    live = [i for i in items if i.in_cart]
    return {"picked": len(live), "concealed": sum(i.status == CONCEALED for i in live),
            "put_back": sum(i.status == PUT_BACK for i in items),
            "pose_only": sum(i.evidence == ["pose"] for i in live)}
