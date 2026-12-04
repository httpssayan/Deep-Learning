from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source="test.jpg",
    conf=0.10,
    save=True
)

for result in results:

    boxes = result.boxes

    for box in boxes:

        # Bounding box coordinates
        coordinates = box.xyxy[0].tolist()

        # Confidence score
        confidence = float(box.conf[0])

        # Class ID
        class_id = int(box.cls[0])

        # Class name
        class_name = model.names[class_id]

        print("Object:", class_name)
        print("Coordinates:", coordinates)
        print("Confidence:", round(confidence, 4))
        print("-------------------------")