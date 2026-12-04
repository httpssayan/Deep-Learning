import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load pretrained ResNet18
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, 10)

model = model.to(device)

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    weights.transforms()
])

# Dataset
full_train = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Use a smaller subset for this practical
train_dataset, val_dataset = random_split(
    full_train,
    [12000, 48000],
    generator=torch.Generator().manual_seed(42)
)

# Use a smaller test subset for the demonstration
test_dataset = Subset(test_dataset, range(3000))

# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

# Training function
def train_model():

    for epoch in range(3):

        model.train()

        running_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        print(
            f"Epoch [{epoch+1}/3], "
            f"Loss: {running_loss/len(train_loader):.4f}"
        )

# Evaluation function
def evaluate(loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    return accuracy

if __name__ == "__main__":

    print("\nTraining started...")
    train_model()

    val_accuracy = evaluate(val_loader)
    test_accuracy = evaluate(test_loader)

    print("\nValidation Accuracy:", round(val_accuracy, 2), "%")
    print("Test Accuracy:", round(test_accuracy, 2), "%")