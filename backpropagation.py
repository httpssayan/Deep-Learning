
import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset: AND gate
X = np.array([
    [0, 0, 1, 1],
    [0, 1, 0, 1]
], dtype=float)

Y = np.array([[0, 0, 0, 1]], dtype=float)

# 2. Network configuration
np.random.seed(42)

input_size = 2
hidden_size = 4
output_size = 1

m = X.shape[1]
learning_rate = 1.0
epochs = 10000

# 3. Initialize parameters
W1 = np.random.randn(hidden_size, input_size) * 0.5
b1 = np.zeros((hidden_size, 1))

W2 = np.random.randn(output_size, hidden_size) * 0.5
b2 = np.zeros((output_size, 1))


# 4. Activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


# 5. Binary cross-entropy
def compute_loss(y_hat, y):
    epsilon = 1e-8
    y_hat = np.clip(y_hat, epsilon, 1 - epsilon)

    loss = -np.mean(
        y * np.log(y_hat) +
        (1 - y) * np.log(1 - y_hat)
    )

    return loss


loss_history = []


# 6. Training loop
for epoch in range(epochs):

    # FORWARD PROPAGATION
    Z1 = W1 @ X + b1
    A1 = sigmoid(Z1)

    Z2 = W2 @ A1 + b2
    A2 = sigmoid(Z2)

    # Calculate loss
    loss = compute_loss(A2, Y)
    loss_history.append(loss)

    # BACKPROPAGATION

    # Output layer gradients
    dZ2 = A2 - Y
    dW2 = (dZ2 @ A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    # Hidden layer gradients
    dA1 = W2.T @ dZ2
    dZ1 = dA1 * A1 * (1 - A1)

    dW1 = (dZ1 @ X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    # UPDATE PARAMETERS
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")


# 7. Final predictions
predictions = (A2 >= 0.5).astype(int)

print("\nPredicted values:")
print(predictions)

print("\nActual values:")
print(Y.astype(int))

print("\nFinal accuracy:")
print(np.mean(predictions == Y))


# 8. Plot training loss
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("ANN Training Loss")
plt.grid()
plt.show()
