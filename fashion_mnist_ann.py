
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Selected device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ==========================================
# 3. LOAD FASHION-MNIST
# ==========================================

full_train_dataset = datasets.FashionMNIST(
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

# Split training data into train and validation
train_dataset, val_dataset = random_split(
    full_train_dataset,
    [55000, 5000],
    generator=torch.Generator().manual_seed(42)
)

print("\nDataset sizes:")
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))


# ==========================================
# 4. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 5. DEFINE ANN
# ==========================================

class FashionANN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(784, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 6. INITIALIZE MODEL
# ==========================================

model = FashionANN().to(device)

print("\nModel architecture:")
print(model)

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_params)


# ==========================================
# 7. LOSS AND OPTIMIZER
# ==========================================

loss_function = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 8. VALIDATION FUNCTION
# ==========================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = loss_function(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100 * correct / total

    return avg_loss, accuracy


# ==========================================
# 9. TRAINING LOOP
# ==========================================

best_val_accuracy = 0.0

print("\nSTARTING TRAINING")

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = loss_function(outputs, labels)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        total_train_loss += loss.item() * labels.size(0)
        total += labels.size(0)

    train_loss = total_train_loss / total

    # Validation
    val_loss, val_accuracy = evaluate(
        model,
        val_loader
    )

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    # Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "fashion_mnist_ann.pth"
        )


# ==========================================
# 10. LOAD BEST MODEL
# ==========================================

model.load_state_dict(
    torch.load(
        "fashion_mnist_ann.pth",
        map_location=device
    )
)

print("\nBest validation accuracy:", best_val_accuracy)


# ==========================================
# 11. TEST EVALUATION
# ==========================================

test_loss, test_accuracy = evaluate(
    model,
    test_loader
)

print("\nFINAL TEST RESULTS")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 2), "%")


# ==========================================
# 12. INFERENCE ON ONE IMAGE
# ==========================================

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

model.eval()

with torch.no_grad():

    image, actual_label = test_dataset[0]

    image = image.unsqueeze(0).to(device)

    output = model(image)

    prediction = output.argmax(dim=1).item()

print("\nSINGLE IMAGE PREDICTION")
print("Predicted:", class_names[prediction])
print("Actual:", class_names[actual_label])

print("\nPROJECT COMPLETED SUCCESSFULLY!")
