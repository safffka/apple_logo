from ultralytics import YOLO

DATA_YAML = "data/apple.yaml"
MODEL_WEIGHTS = "runs/apple_yolo_plus50/weights/best.pt"

IOU = 0.5
CONF = 0.25


def main():
    model = YOLO(MODEL_WEIGHTS)

    results = model.val(
        data=DATA_YAML,
        split="test",
        iou=IOU,
        conf=CONF,
        device="cpu",
        verbose=False
    )

    # YOLO возвращает средние значения
    precision = results.box.p.mean()
    recall = results.box.r.mean()

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    print("\n========== EVALUATION (IoU=0.5) ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("==========================================\n")


if __name__ == "__main__":
    main()
