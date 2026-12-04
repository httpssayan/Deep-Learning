import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu3(x)

        x = self.fc2(x)

        return x


model = SimpleCNN()

x = torch.randn(1, 1, 28, 28)

print("Input:", x.shape)

x = model.conv1(x)
print("Conv1:", x.shape)

x = model.relu1(x)
x = model.pool1(x)
print("Pool1:", x.shape)

x = model.conv2(x)
print("Conv2:", x.shape)

x = model.relu2(x)
x = model.pool2(x)
print("Pool2:", x.shape)

x = model.flatten(x)
print("Flatten:", x.shape)

x = model.fc1(x)
print("FC1:", x.shape)

x = model.relu3(x)
x = model.fc2(x)
print("Output:", x.shape)

total_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Total trainable parameters:", total_params)

model.eval()

dummy_image = torch.rand(1, 1, 28, 28)

with torch.no_grad():

    features1 = model.relu1(model.conv1(dummy_image))
    features2 = model.relu2(
        model.conv2(model.pool1(features1))
    )

fig, axes = plt.subplots(2, 4, figsize=(10, 5))

for i in range(4):
    axes[0, i].imshow(
        features1[0, i].numpy(),
        cmap="gray"
    )
    axes[0, i].set_title(f"Conv1 Map {i+1}")
    axes[0, i].axis("off")

    axes[1, i].imshow(
        features2[0, i].numpy(),
        cmap="gray"
    )
    axes[1, i].set_title(f"Conv2 Map {i+1}")
    axes[1, i].axis("off")

plt.tight_layout()
plt.show()