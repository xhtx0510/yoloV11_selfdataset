from ultralytics import YOLO

# Load a model
model = YOLO("runs/detect/train3/weights/best.pt")
 
results = model(
    "testImg",
    save=True,
    save_dir="detectedImg"  # 直接指定完整保存路径
)