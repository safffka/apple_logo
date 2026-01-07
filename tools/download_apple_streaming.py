import os
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

APPLE_ID = 139
OUT_DIR = "../data/apple_raw"
MAX_IMAGES = 3000

os.makedirs(f"{OUT_DIR}/images", exist_ok=True)
os.makedirs(f"{OUT_DIR}/labels", exist_ok=True)

ds = load_dataset(
    "PodYapolsky/LogoDet-3K",
    split="train",
    streaming=True
)

counter = 0

for sample in tqdm(ds, desc="Downloading Apple-only (streaming)"):
    if sample["company_name"] != APPLE_ID:
        continue

    img: Image.Image = sample["image_path"]  # PIL.Image
    w, h = img.size

    # bbox: (xmin, ymin, xmax, ymax)
    xmin, ymin, xmax, ymax = sample["bbox"]

    # YOLO: class xc yc bw bh (normalized)
    xc = ((xmin + xmax) / 2) / w
    yc = ((ymin + ymax) / 2) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h

    img_name = f"apple_{counter:06d}.jpg"
    lbl_name = f"apple_{counter:06d}.txt"

    img.save(f"{OUT_DIR}/images/{img_name}")

    with open(f"{OUT_DIR}/labels/{lbl_name}", "w", encoding="utf-8") as f:
        f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    counter += 1
    if MAX_IMAGES and counter >= MAX_IMAGES:
        break

print(f" Saved {counter} Apple images to {OUT_DIR}")
