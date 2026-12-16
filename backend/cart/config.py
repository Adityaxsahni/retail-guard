"""Settings for Step 6 (virtual cart and billing check).

Every number marked GUESS was picked by hand, not tuned on real store data.
"""
import os
from dataclasses import asdict, dataclass

# Where carts, bills and checks are stored. PostgreSQL in the real setup
# (docker compose up -d db, see docker-compose.yml), SQLite file otherwise, so
# everything also runs on a laptop or Colab with no database server.
DEFAULT_DB = "sqlite:///data/processed/drishticart.db"
POSTGRES_EXAMPLE = "postgresql+psycopg://drishti:drishti@localhost:5432/drishticart"


def db_url(cli_value=None):
    return cli_value or os.environ.get("DRISHTICART_DB") or DEFAULT_DB


@dataclass
class CartConfig:
    # ---- Joining Step 4 (product tracks) and Step 5 (hand movement) ----
    fuse_s: float = 3.0              # GUESS: a Step 5 pick/conceal within 3 s of a Step 4 one
                                     # for the same customer is the same action, seen twice

    # ---- Linking a bill to a customer id ----
    link_window_s: float = 30.0      # GUESS: look at who stood at the counter in the 30 s before
                                     # the bill was printed (and 5 s after)
    link_after_s: float = 5.0
    counter_zone: tuple = None       # (x1, y1, x2, y2) as fractions of the frame, customer side
                                     # of the counter. None = anyone in view (weaker link)
    staff_zone: tuple = None         # behind the counter: people who spend most of their time
                                     # here are staff (restocking is not a cart) and are ignored
    staff_frac: float = 0.5          # GUESS: >= 50% of a person's steps in staff_zone = staff

    # ---- Matching the cart with the bill ----
    match_mode: str = "count"        # "count": any camera item can pair with any billed unit,
                                     #   names only decide WHICH pairs first. Right for the
                                     #   fine-tuned detector, whose only product label is "product".
                                     # "name": an item only pairs with a bill line whose name
                                     #   matches (score >= min_name_score). Use once Step 7 gives
                                     #   real product names.
    min_name_score: float = 0.6      # GUESS

    # ---- Alerts ----
    flag_no_bill: bool = True        # customer seen with items, no bill linked -> low alert
    clip_pad_s: float = 3.0          # GUESS: evidence clip = 3 s before the first and after the
                                     # last pick / hide event of the flagged items
    counter_clip_s: float = 10.0     # GUESS: second clip, the 10 s at the counter before the bill
    retention_days: int = 30         # GUESS: purge carts, bills and dismissed checks after 30 days
                                     # (DPDP: keep data only as long as needed). Approved checks
                                     # stay until staff delete them.

    def to_dict(self):
        return asdict(self)
