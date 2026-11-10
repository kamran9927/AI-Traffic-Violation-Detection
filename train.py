from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="data.yaml",
    epochs=40,
    imgsz=640,
    batch=16,
    patience=10,
    project="runs",
    name="helmet",
)
metrics = model.val()
print(metrics.box.map50, metrics.box.map)
