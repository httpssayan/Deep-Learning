import os
import cv2
import torch

from collections import defaultdict
from ultralytics import YOLO

# Configuration
VIDEO_PATH = "test2.mp4"
OUTPUT_DIR = "runs/tracking_project"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "output.mp4")

MODEL_PATH = "yolo11n.pt"
CONFIDENCE = 0.25
SHOW_PREVIEW = True

# Device
device = 0 if torch.cuda.is_available() else "cpu"

print("Using device:", device)

os.makedirs(OUTPUT_DIR, exist_ok=True)


model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully!")


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

cap.release()

print("Video FPS:", fps)


track_counts = defaultdict(set)

frame_count = 0
writer = None


results = model.track(
    source=VIDEO_PATH,
    tracker="botsort.yaml",
    conf=CONFIDENCE,
    persist=True,
    stream=True,
    device=device,
    verbose=False
)

for result in results:

    frame_count += 1

    # Draw bounding boxes and tracking IDs
    frame = result.plot()

    boxes = result.boxes

    if boxes is not None and boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()

        for track_id, class_id in zip(
            track_ids, class_ids
        ):

            track_counts[class_id].add(track_id)

    # Display tracking statistics
    y_position = 35

    cv2.putText(
        frame,
        "OBJECT TRACKING SYSTEM",
        (15, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    y_position += 35

    for class_id, ids in sorted(track_counts.items()):

        class_name = model.names[class_id]

        text = f"{class_name}: {len(ids)}"

        cv2.putText(
            frame,
            text,
            (15, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        y_position += 30

    # Initialize video writer using first frame
    if writer is None:

        height, width = frame.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            OUTPUT_PATH,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Could not create output video.")

    # Save annotated frame
    writer.write(frame)

    # Display preview
    if SHOW_PREVIEW:

        cv2.imshow("YOLO Object Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Preview stopped by user.")
            break

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)


if writer is not None:
    writer.release()

cv2.destroyAllWindows()

print("\n========== FINAL REPORT ==========")

for class_id, ids in sorted(track_counts.items()):

    class_name = model.names[class_id]

    print(f"{class_name}: {len(ids)} unique tracked IDs")

total_objects = sum(
    len(ids) for ids in track_counts.values()
)

print("----------------------------------")
print("Total unique tracked IDs:", total_objects)
print("Total frames processed:", frame_count)
print("Output saved at:", OUTPUT_PATH)