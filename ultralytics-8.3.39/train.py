from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.train(data='./pestDetection.yaml', epochs=100, imgsz=640, batch=16)