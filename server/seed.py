"""First-start setup: the store, its cameras, tills, product catalogue and staff accounts.
Runs once (skips when a store exists).

    python -m server.seed

Store profile comes from the environment (STORE_CODE, STORE_NAME, STORE_CITY).
Staff PINs come from STAFF_PINS, e.g. ``admin:482913,supervisor:250731,cashier:771204``.
Without STAFF_PINS the local-development PINs are used (admin 1111, supervisor 2222,
cashier 3333): fine on a laptop, never on a server that others can reach.
"""
import logging
import os
import secrets

import sqlalchemy as sa

from .models import Camera, PosTerminal, Product, Store, User
from .security import hash_pin

log = logging.getLogger("seed")

CAMERAS = [
    # code, name, floor, section, stream_url, is_entry
    ("CAM-M-CORRIDOR", "Mall corridor", "G", "Mall", "sim://corridor", False),
    ("CAM-G-ENTRY", "Entrance gate", "G", "Entrance", "sim://entry", True),
    ("CAM-G-GROCERY", "Grocery aisle 2", "G", "Grocery", "sim://grocery", False),
    ("CAM-G-DAIRY", "Dairy & snacks aisle", "G", "Dairy", "sim://dairy", False),
    ("CAM-1-APPAREL", "Apparel racks", "1", "Apparel", "sim://apparel", False),
    ("CAM-1-ELECTRO", "Electronics shelf", "1", "Electronics", "sim://electronics", False),
    ("CAM-G-BILLING", "Billing counters", "G", "Billing", "sim://billing", False),
]
PRODUCTS = [
    # sku, name, category, price (INR)
    ("8901058000290", "Maggi 2-Minute Noodles 70g", "Grocery", 14),
    ("8901063010185", "Britannia Good Day Cashew 100g", "Grocery", 30),
    ("8901725133979", "Tata Salt 1kg", "Grocery", 28),
    ("8901030865278", "Dove Shampoo 180ml", "Personal care", 199),
    ("8901063139329", "Britannia Marie Gold 250g", "Grocery", 40),
    ("8901725181222", "Tata Tea Gold 500g", "Grocery", 285),
    ("8906002480012", "Aashirvaad Atta 5kg", "Grocery", 265),
    ("8901262150040", "Amul Butter 100g", "Dairy", 58),
    ("8901262010016", "Amul Taaza Milk 1L", "Dairy", 68),
    ("8904004400052", "Haldiram's Bhujia 200g", "Snacks", 55),
    ("8901491101837", "Lay's Classic Salted 52g", "Snacks", 20),
    ("8901764012228", "Coca-Cola 750ml", "Beverages", 40),
    ("8901030704546", "Surf Excel Matic 1kg", "Home care", 230),
    ("8901030835851", "Vim Dishwash Bar 300g", "Home care", 30),
    ("8901314010322", "Colgate Strong Teeth 200g", "Personal care", 110),
    ("8901030612155", "Lux Soap 4x100g", "Personal care", 160),
    ("8901526100118", "Fortune Sunflower Oil 1L", "Grocery", 155),
    ("8901207010002", "Parle-G 800g", "Grocery", 90),
    ("APP-TSHIRT-M", "Cotton T-shirt (M)", "Apparel", 399),
    ("APP-SCARF-01", "Printed silk scarf", "Apparel", 649),
    ("APP-JEANS-32", "Denim jeans (32)", "Apparel", 1299),
    ("APP-KURTA-L", "Cotton kurta (L)", "Apparel", 899),
    ("APP-SOCKS-3", "Ankle socks (3 pairs)", "Apparel", 249),
    ("ELE-EARBUDS", "Wireless earbuds", "Electronics", 1499),
    ("ELE-CABLE-C", "USB-C cable 1m", "Electronics", 249),
    ("ELE-PWRBANK", "Power bank 10000mAh", "Electronics", 999),
    ("ELE-CHARGER", "20W USB-C charger", "Electronics", 699),
    ("ELE-BULB-9W", "LED bulb 9W", "Electronics", 99),
]
# username, display name, role. "shiftlead" is the supervisor on the shop floor.
USERS = [
    ("admin", "Store Owner", "ADMIN"),
    ("supervisor", "Floor Supervisor", "SUPERVISOR"),
    ("shiftlead", "Shift Lead", "SUPERVISOR"),
    ("cashier", "Cashier, Counter 1", "CASHIER"),
    ("cashier2", "Cashier, Counter 2", "CASHIER"),
]
DEV_PINS = {"admin": "1111", "supervisor": "2222", "cashier": "3333"}


def staff_pins():
    """PINs from STAFF_PINS (user:pin,user:pin). Missing users get the dev PIN, or a random one."""
    raw = os.environ.get("STAFF_PINS", "").strip()
    pins = {}
    for part in raw.split(","):
        if ":" in part:
            u, p = part.split(":", 1)
            if u.strip() and p.strip():
                pins[u.strip().lower()] = p.strip()
    out = {}
    for u, _, _ in USERS:
        out[u] = pins.get(u) or (DEV_PINS.get(u) if not raw else None) or f"{secrets.randbelow(10**6):06d}"
    return out


def ensure_cameras(db):
    """Add cameras from CAMERAS that an older database does not have yet (new simulated views)."""
    st = db.scalar(sa.select(Store))
    if st is None:
        return 0
    have = set(db.scalars(sa.select(Camera.code)))
    n = 0
    for code, name, floor, section, url, entry in CAMERAS:
        if code not in have:
            db.add(Camera(store_id=st.id, code=code, name=name, floor=floor, section=section, stream_url=url,
                          is_entry=entry))
            n += 1
    return n


def seed(db, store_code=None):
    if db.scalar(sa.select(Store)):
        return False
    st = Store(code=store_code or os.environ.get("STORE_CODE", "BLR-01"),
               name=os.environ.get("STORE_NAME", "Anand Super Mart"),
               city=os.environ.get("STORE_CITY", "Bengaluru"))
    db.add(st)
    db.flush()
    for code, name, floor, section, url, entry in CAMERAS:
        db.add(Camera(store_id=st.id, code=code, name=name, floor=floor, section=section, stream_url=url,
                      is_entry=entry))
    for i in (1, 2):
        db.add(PosTerminal(store_id=st.id, code=f"POS-{i}", name=f"Counter {i}"))
    for sku, name, cat, price in PRODUCTS:
        db.add(Product(sku=sku, name=name, category=cat, price=price))
    pins = staff_pins()
    for u, name, role in USERS:
        db.add(User(store_id=st.id, username=u, display_name=name, role=role, pin_hash=hash_pin(pins[u])))
    db.flush()
    if not os.environ.get("STAFF_PINS"):
        log.warning("STAFF_PINS not set: using development PINs (admin 1111, supervisor 2222, cashier 3333)")
    return True


if __name__ == "__main__":
    from . import db as dbm
    dbm.init_schema()
    with dbm.session_scope() as s:
        print("seeded" if seed(s) else "store already exists: nothing to do")
