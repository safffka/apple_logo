import os
import cv2
from tqdm import tqdm

IMG_DIR = "data/apple_dino/images"
LBL_DIR = "data/apple_dino/labels"
OUT_DIR = "data/apple_dino/vis"

os.makedirs(OUT_DIR, exist_ok=True)

for fname in tqdm(os.listdir(IMG_DIR)):
    if not fname.endswith(".jpg"):
        continue

    img = cv2.imread(os.path.join(IMG_DIR, fname))
    h, w, _ = img.shape

    label_path = os.path.join(LBL_DIR, fname.replace(".jpg", ".txt"))
    if not os.path.exists(label_path):
        continue

    with open(label_path) as f:
        lines = f.readlines()

    for line in lines:
        _, xc, yc, bw, bh = map(float, line.split())
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imwrite(os.path.join(OUT_DIR, fname), img)
