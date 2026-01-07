import os
import sys
import cv2
from tqdm import tqdm

# ==================================================
# Make GroundingDINO importable without pip install -e .
# ==================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DINO_ROOT = os.path.join(PROJECT_ROOT, "GroundingDINO")
if DINO_ROOT not in sys.path:
    sys.path.insert(0, DINO_ROOT)

from groundingdino.util.inference import load_model, load_image, predict  # noqa: E402

# ===================== CONFIG =====================

# где лежат сырые изображения
IMAGE_DIR = os.path.join(PROJECT_ROOT, "data", "web_images_ddg")

# куда сохраняем размеченные данные
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "apple_dino")
OUT_IMG = os.path.join(OUT_DIR, "images")
OUT_LBL = os.path.join(OUT_DIR, "labels")

# GroundingDINO
CONFIG_PATH = os.path.join(
    DINO_ROOT, "groundingdino", "config", "GroundingDINO_SwinT_OGC.py"
)
WEIGHTS_PATH = os.path.join(
    DINO_ROOT, "weights", "groundingdino_swint_ogc.pth"
)

# пороги (recall-first, но уже адекватные)
BOX_THRESHOLD = 0.20
TEXT_THRESHOLD = 0.15

# bbox фильтрация (нормализованные координаты)
MIN_AREA_RATIO = 0.0003
MAX_AREA_RATIO = 0.3
MAX_BOXES_PER_IMAGE = 1

# фильтр формы
MIN_ASPECT = 0.6
MAX_ASPECT = 1.6

# edge-density фильтр (КЛЮЧЕВО)
EDGE_RATIO_THRESHOLD = 0.20  # если > 20% пикселей — границы → не логотип

# YOLO
CLASS_ID = 0  # apple_logo

# короткий и эффективный промпт
PROMPT = "apple logo . bitten apple logo ."

# ==================================================

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")
if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Weights not found: {WEIGHTS_PATH}")

print("▶ Loading GroundingDINO model...")
model = load_model(CONFIG_PATH, WEIGHTS_PATH)
model.eval()

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

saved = 0
skipped = 0

for fname in tqdm(image_files, desc="Auto-labeling Apple logos"):
    img_path = os.path.join(IMAGE_DIR, fname)

    try:
        image_source, image = load_image(img_path)
    except Exception:
        skipped += 1
        continue

    h, w = image_source.shape[:2]

    try:
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=PROMPT,
            box_threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            device="cpu"
        )
    except Exception:
        skipped += 1
        continue

    if boxes is None or len(boxes) == 0:
        skipped += 1
        continue

    yolo_lines = []

    for box in boxes[:MAX_BOXES_PER_IMAGE]:
        x1, y1, x2, y2 = box  # нормализованные [0..1]

        bw = x2 - x1
        bh = y2 - y1
        area_ratio = bw * bh

        # базовая валидация
        if bw <= 0 or bh <= 0:
            continue
        if area_ratio < MIN_AREA_RATIO:
            continue
        if area_ratio > MAX_AREA_RATIO:
            continue

        # фильтр формы
        aspect = bw / bh if bh > 0 else 0
        if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            continue

        # ------------------------------
        # Edge-density filter (NEW)
        # ------------------------------
        x1_px = max(0, int(x1 * w))
        y1_px = max(0, int(y1 * h))
        x2_px = min(w, int(x2 * w))
        y2_px = min(h, int(y2 * h))

        crop = image_source[y1_px:y2_px, x1_px:x2_px]
        if crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)

        edge_ratio = edges.sum() / (edges.size * 255.0)

        # если bbox почти целиком состоит из контуров → FP
        if edge_ratio > EDGE_RATIO_THRESHOLD:
            continue
        # ------------------------------

        xc = (x1 + x2) / 2
        yc = (y1 + y2) / 2

        yolo_lines.append(
            f"{CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        )

    if not yolo_lines:
        skipped += 1
        continue

    out_img_name = f"apple_{saved:06d}.jpg"
    out_lbl_name = f"apple_{saved:06d}.txt"

    cv2.imwrite(os.path.join(OUT_IMG, out_img_name), image_source)
    with open(os.path.join(OUT_LBL, out_lbl_name), "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

    saved += 1

print("\n================ SUMMARY ================")
print(f" Saved images:   {saved}")
print(f" Skipped images: {skipped}")
print(f" Output dir:    {OUT_DIR}")
print("========================================")
