"""Settings for the Step 4 deep pipeline: YOLOv8 detection, ByteTrack tracking,
and the simple pick / conceal logic that turns tracks into a clip label.

Every number marked GUESS was picked by hand, not tuned. `evaluate.py --fit`
re-tunes the three clip-rule thresholds on the training split; the rest stay
as set here.
"""
from dataclasses import asdict, dataclass, field

# Our detector classes, in this order, after fine-tuning (see prepare_data.py).
CLASSES = ["person", "product", "bag"]

# Which model class names count as which of our classes. This lets the same
# code run with
#   * the fine-tuned model (names: person, product, bag),
#   * a SKU-110K model (name: object), or
#   * the stock COCO yolov8n.pt before any fine-tuning (zero-shot baseline),
#     where "product" is approximated by everyday COCO objects.
NAME_MAP = {
    "person": ["person"],
    "product": ["product", "object", "item",
                # COCO stand-ins for shop products (zero-shot only). GUESS: pick
                # the ones that look like what your store sells.
                "bottle", "cup", "wine glass", "bowl", "banana", "apple", "orange",
                "sandwich", "carrot", "donut", "cake", "cell phone", "book",
                "scissors", "toothbrush", "remote", "vase", "teddy bear"],
    "bag": ["bag", "backpack", "handbag", "suitcase"],
}


@dataclass
class DeepConfig:
    # ---- Detector (YOLOv8) ----
    weights: str = "yolov8n.pt"      # fine-tuned: runs/detect/drishticart/weights/best.pt
    imgsz: int = 640
    conf: float = 0.20               # GUESS: low, so ByteTrack's second stage can use weak boxes
    iou: float = 0.5                 # NMS IoU
    device: str = ""                 # "" = GPU if available, else CPU
    half: bool = False               # FP16 on GPU (set True on Colab for speed)
    max_det: int = 300

    # ---- Tracker (ByteTrack, Ultralytics' bytetrack.yaml values unless noted) ----
    tracker: str = "bytetrack.yaml"
    track_buffer_s: float = 1.5      # GUESS: keep a lost track alive 1.5 s (occlusion by shelf)
    # People and products are tracked by two separate ByteTrack instances, so a
    # product box can never steal a person's ID (ByteTrack matches by IoU only).

    # ---- Holding a product ----
    hand_margin: float = 0.15        # GUESS: person box grown 15% of its width each side (arms)
    hold_ioa: float = 0.5            # GUESS: >= 50% of the product box inside the grown person box
    max_product_area: float = 0.25   # GUESS: product box <= 25% of the person box area
    move_frac: float = 0.10          # GUESS: product must move >= 10% of the person's height
                                     # from where it was first seen (shelf items stay still)

    # ---- Put back on the shelf (Step 6: the item leaves the virtual cart) ----
    putback_s: float = 1.0           # GUESS: picked product seen 1 s not held and off the body = put back

    # ---- Product vanishing (possible conceal) ----
    body_x: tuple = (0.10, 0.90)     # GUESS: "on the body" zone, fractions of the person box
    body_y: tuple = (0.20, 0.95)
    confirm_s: float = 0.6           # GUESS: holder must still be visible 0.6 s after the product vanished
    reappear_s: float = 1.0          # GUESS: product reappearing within 1 s nearby cancels the event
    reappear_dist: float = 0.25      # GUESS: "nearby" = within 25% of the person's height

    # ---- Privacy ----
    blur_heads: bool = True          # saved videos blur the top of every person box
    head_frac: float = 0.22          # GUESS: top 22% of a standing person box is the head

    # ---- Clip-level rules (tuned by --fit) ----
    rules: dict = field(default_factory=lambda: {
        "min_person_frac": 0.20,     # GUESS: person in >= 20% of frames, else "normal"
        "pick_held_s": 0.5,          # GUESS: a product held >= 0.5 s counts as a pick
        "conceal_held_s": 0.3,       # GUESS: a vanish only counts if the product was held >= 0.3 s
    })

    def to_dict(self):
        return asdict(self)
