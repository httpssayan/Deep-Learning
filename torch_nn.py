
import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# 1. DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. CREATE XOR DATASET
# ==========================================

X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

Y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
])

X = X.to(device)
Y = Y.to(device)


# ==========================================
# 3. DEFINE NEURAL NETWORK
# ==========================================

class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(2, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


# ==========================================
# 4. INITIALIZE MODEL
# ==========================================

model = NeuralNetwork().to(device)

print("\nMODEL ARCHITECTURE")
print(model)


# ==========================================
# 5. COUNT PARAMETERS
# ==========================================

total_params = sum(
    p.numel()
    for p in model.parameters()
)

print("\nTotal parameters:", total_params)


# ==========================================
# 6. LOSS FUNCTION
# ==========================================

loss_function = nn.BCEWithLogitsLoss()


# ==========================================
# 7. OPTIMIZER
# ==========================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)


# ==========================================
# 8. FORWARD PROPAGATION
# ==========================================

model.train()

logits = model(X)

loss = loss_function(logits, Y)

print("\nFORWARD PASS")
print("Logits:\n", logits)
print("Loss:", loss.item())


# ==========================================
# 9. BACKPROPAGATION
# ==========================================

optimizer.zero_grad()

loss.backward()


# ==========================================
# 10. INSPECT GRADIENTS
# ==========================================

print("\nGRADIENTS")

for name, parameter in model.named_parameters():

    print(name, parameter.grad.shape)


# ==========================================
# 11. UPDATE PARAMETERS
# ==========================================

optimizer.step()

print("\nOne optimizer update completed!")


# ==========================================
# 12. TRAINING MODE
# ==========================================

model.train()

print("\nTraining mode:", model.training)


# ==========================================
# 13. EVALUATION MODE
# ==========================================

model.eval()

with torch.no_grad():

    logits = model(X)

    probabilities = torch.sigmoid(logits)

    predictions = (probabilities >= 0.5).float()

print("\nEVALUATION")
print("Probabilities:\n", probabilities)
print("Predictions:\n", predictions)


# ==========================================
# 14. CHECK MODEL DEVICE
# ==========================================

print("\nMODEL DEVICE")

for name, parameter in model.named_parameters():

    print(name, parameter.device)


print("\nPYTORCH NN PRACTICAL COMPLETED!")
