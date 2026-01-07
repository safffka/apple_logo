# Apple Logo Detector — v2 (Roboflow +50)

## Dataset
- Train: apple_raw + hard positives + Roboflow (+50)
- Test: 19 images
  - Positives: 9
  - Negatives: 10

## Evaluation (IoU = 0.5)

Precision: 1.000  
Recall:    0.602  
F1-score:  0.752  

mAP@50:     0.743  
mAP@50–95:  0.303  

## Model
- Architecture: YOLOv8n
- Input size: 640×640
- Epochs: 120+
- Device: CPU (Apple M2)

