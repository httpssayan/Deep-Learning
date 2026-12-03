
import numpy as np
import matplotlib.pyplot as plt

# Dataset: AND gate
X = np.array([
    [0, 0, 1, 1],
    [0, 1, 0, 1]
], dtype=float)

Y = np.array([[0, 0, 0, 1]], dtype=float)

m = X.shape[1]

# Activation function
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# Binary cross-entropy
def compute_loss(y_hat, y):
    eps = 1e-8
    y_hat = np.clip(y_hat, eps, 1 - eps)

    return -np.mean(
        y * np.log(y_hat) +
        (1 - y) * np.log(1 - y_hat)
    )

# Optimizer implementation
class Optimizer:

    def __init__(self, name, lr):
        self.name = name
        self.lr = lr

        self.beta = 0.9
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

        self.state1 = {}
        self.state2 = {}
        self.t = 0

    def update(self, params, grads):

        self.t += 1

        for key in params:

            g = grads[key]

            if self.name == "GD":
                params[key] -= self.lr * g

            elif self.name == "Momentum":

                if key not in self.state1:
                    self.state1[key] = np.zeros_like(g)

                self.state1[key] = (
                    self.beta * self.state1[key] + g
                )

                params[key] -= self.lr * self.state1[key]

            elif self.name == "RMSProp":

                if key not in self.state1:
                    self.state1[key] = np.zeros_like(g)

                self.state1[key] = (
                    self.beta * self.state1[key]
                    + (1 - self.beta) * (g ** 2)
                )

                params[key] -= (
                    self.lr * g /
                    (np.sqrt(self.state1[key]) + self.eps)
                )

            elif self.name == "Adam":

                if key not in self.state1:
                    self.state1[key] = np.zeros_like(g)
                    self.state2[key] = np.zeros_like(g)

                # First moment
                self.state1[key] = (
                    self.beta1 * self.state1[key]
                    + (1 - self.beta1) * g
                )

                # Second moment
                self.state2[key] = (
                    self.beta2 * self.state2[key]
                    + (1 - self.beta2) * (g ** 2)
                )

                # Bias correction
                m_hat = self.state1[key] / (
                    1 - self.beta1 ** self.t
                )

                v_hat = self.state2[key] / (
                    1 - self.beta2 ** self.t
                )

                # Parameter update
                params[key] -= (
                    self.lr * m_hat /
                    (np.sqrt(v_hat) + self.eps)
                )

        return params

# Forward propagation
def forward(X, params):

    Z1 = params["W1"] @ X + params["b1"]
    A1 = sigmoid(Z1)

    Z2 = params["W2"] @ A1 + params["b2"]
    A2 = sigmoid(Z2)

    return A1, A2

# Train the network
def train(optimizer_name, learning_rate, epochs=10000):

    np.random.seed(42)

    params = {
        "W1": np.random.randn(4, 2) * 0.5,
        "b1": np.zeros((4, 1)),
        "W2": np.random.randn(1, 4) * 0.5,
        "b2": np.zeros((1, 1))
    }

    optimizer = Optimizer(optimizer_name, learning_rate)

    losses = []

    for epoch in range(epochs):

        # FORWARD PROPAGATION
        A1, A2 = forward(X, params)

        loss = compute_loss(A2, Y)
        losses.append(loss)

        # BACKPROPAGATION
        dZ2 = A2 - Y

        dW2 = (dZ2 @ A1.T) / m
        db2 = np.sum(dZ2, axis=1, keepdims=True) / m

        dA1 = params["W2"].T @ dZ2
        dZ1 = dA1 * A1 * (1 - A1)

        dW1 = (dZ1 @ X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m

        grads = {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2
        }

        # OPTIMIZER UPDATE
        params = optimizer.update(params, grads)

    # Recalculate predictions after final update
    _, final_output = forward(X, params)
    predictions = (final_output >= 0.5).astype(int)

    accuracy = np.mean(predictions == Y)

    print(f"\n{optimizer_name}")
    print("Final loss:", losses[-1])
    print("Predictions:", predictions)
    print("Accuracy:", accuracy)

    return losses

# Compare optimizers
settings = {
    "GD": 1.0,
    "Momentum": 0.5,
    "RMSProp": 0.01,
    "Adam": 0.05
}

results = {}

for name, lr in settings.items():
    results[name] = train(name, lr)

# Plot comparison
for name, losses in results.items():
    plt.plot(losses, label=name)

plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Optimizer Comparison")
plt.legend()
plt.grid()
plt.show()