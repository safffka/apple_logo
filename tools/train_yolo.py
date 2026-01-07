from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")  # веса с официального репо

    model.train(
        data="data/apple.yaml",
        epochs=120,
        imgsz=640,
        batch=4,
        workers=2,
        device="cpu",
        project="runs",
        name="apple_yolo",
    )

if __name__ == "__main__":
    main()
