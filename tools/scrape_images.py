import os
import time
import requests
from io import BytesIO
from PIL import Image
from ddgs import DDGS
from tqdm import tqdm

# ================= CONFIG =================
QUERIES = [
    "apple logo macbook",
    "apple logo laptop back",
    "apple logo iphone",
    "apple logo ipad",
    "apple logo apple watch",
    "apple logo device",
]

OUT_DIR = "data/web_images_ddg"
MAX_PER_QUERY = 300
SLEEP_BETWEEN_REQUESTS = 0.7
TIMEOUT = 10
# =========================================

os.makedirs(OUT_DIR, exist_ok=True)

def download_image(url, path):
    try:
        r = requests.get(url, timeout=TIMEOUT, headers={
            "User-Agent": "Mozilla/5.0"
        })
        img = Image.open(BytesIO(r.content)).convert("RGB")
        img.save(path)
        return True
    except Exception:
        return False

counter = 0

with DDGS() as ddgs:
    for q in QUERIES:
        print(f"\n🔍 Query: {q}")
        results = ddgs.images(q, max_results=MAX_PER_QUERY)
        for r in tqdm(results):
            url = r.get("image")
            if not url:
                continue

            fname = f"img_{counter:06d}.jpg"
            ok = download_image(url, os.path.join(OUT_DIR, fname))
            if ok:
                counter += 1

            time.sleep(SLEEP_BETWEEN_REQUESTS)

print(f"\n Downloaded {counter} images total")
