import os
import random
import shutil

# ================= CONFIG =================

POS_IMG_DIR = "data/apple_raw/images"
POS_LBL_DIR = "data/apple_raw/labels"

NEG_IMG_DIR = "data/apple_dino/images"

OUT_DIR = "data/apple"

# desired split for positives (fixed)
SPLIT_POS = {
    "train": 26,
    "val": 6,
    "test": 5,
}

# desired split for negatives (upper bounds)
SPLIT_NEG_DESIRED = {
    "train": 10,
    "val": 5,
    "test": 4,
}

RANDOM_SEED = 42

# =========================================


def make_dirs():
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)


def copy_positive(fname, split):
    shutil.copy(
        os.path.join(POS_IMG_DIR, fname),
        os.path.join(OUT_DIR, "images", split, fname),
    )
    shutil.copy(
        os.path.join(POS_LBL_DIR, fname.replace(".jpg", ".txt")),
        os.path.join(OUT_DIR, "labels", split, fname.replace(".jpg", ".txt")),
    )


def copy_negative(fname, split):
    shutil.copy(
        os.path.join(NEG_IMG_DIR, fname),
        os.path.join(OUT_DIR, "images", split, fname),
    )
    # пустой label-файл (YOLO negative)
    open(
        os.path.join(OUT_DIR, "labels", split, fname.replace(".jpg", ".txt")),
        "w",
    ).close()


def main():
    random.seed(RANDOM_SEED)
    make_dirs()

    # ---------- POSITIVES ----------
    pos_images = sorted([f for f in os.listdir(POS_IMG_DIR) if f.endswith(".jpg")])
    random.shuffle(pos_images)

    idx = 0
    for split, count in SPLIT_POS.items():
        for _ in range(count):
            fname = pos_images[idx]
            idx += 1
            copy_positive(fname, split)

    # ---------- NEGATIVES ----------
    neg_images = sorted([f for f in os.listdir(NEG_IMG_DIR) if f.endswith(".jpg")])
    random.shuffle(neg_images)

    total_neg = len(neg_images)
    desired_total_neg = sum(SPLIT_NEG_DESIRED.values())
    used_neg = min(total_neg, desired_total_neg)

    # compute actual split sizes proportionally
    split_neg = {}
    remaining = used_neg

    for split in ["train", "val", "test"]:
        if remaining <= 0:
            split_neg[split] = 0
            continue
        want = SPLIT_NEG_DESIRED[split]
        take = min(want, remaining)
        split_neg[split] = take
        remaining -= take

    idx = 0
    for split, count in split_neg.items():
        for _ in range(count):
            fname = neg_images[idx]
            idx += 1
            copy_negative(fname, split)

    # ---------- SUMMARY ----------
    print("✅ Dataset prepared successfully\n")

    print("POSITIVES:")
    for split, count in SPLIT_POS.items():
        print(f"  {split:5s}: {count}")

    print("\nNEGATIVES:")
    for split, count in split_neg.items():
        print(f"  {split:5s}: {count}")

    print("\nFILES ON DISK:")
    for split in ["train", "val", "test"]:
        n_img = len(os.listdir(os.path.join(OUT_DIR, "images", split)))
        n_lbl = len(os.listdir(os.path.join(OUT_DIR, "labels", split)))
        print(f"  {split:5s}: images={n_img}, labels={n_lbl}")


if __name__ == "__main__":
    main()
