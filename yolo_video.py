from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source="test.mp4",
    conf=0.25,
    save=True
)

print("Video detection completed!")