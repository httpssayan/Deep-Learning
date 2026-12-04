import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

image = np.zeros((400, 600, 3))

# Ground-truth box
ground_truth = [100, 100, 350, 300]

# Predicted box
predicted = [150, 130, 400, 330]

fig, ax = plt.subplots(figsize=(8, 5))

ax.imshow(image)

# Ground-truth rectangle
gt = patches.Rectangle(
    (ground_truth[0], ground_truth[1]),
    ground_truth[2] - ground_truth[0],
    ground_truth[3] - ground_truth[1],
    linewidth=2,
    edgecolor="green",
    facecolor="none",
    label="Ground Truth"
)

# Predicted rectangle
pred = patches.Rectangle(
    (predicted[0], predicted[1]),
    predicted[2] - predicted[0],
    predicted[3] - predicted[1],
    linewidth=2,
    edgecolor="red",
    facecolor="none",
    label="Prediction"
)

ax.add_patch(gt)
ax.add_patch(pred)

ax.legend()
plt.title("Ground Truth vs Predicted Bounding Box")
plt.show()


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union == 0:
        return 0

    return intersection / union


iou = calculate_iou(ground_truth, predicted)

print("IoU:", round(iou, 4))


