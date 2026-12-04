from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Run object tracking
results = model.track(
    source="test.mp4",
    tracker="bytetrack.yaml",
    conf=0.25,
    persist=True,
    save=True,
    show=True
)

print("Object tracking completed!")