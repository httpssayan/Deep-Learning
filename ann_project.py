
import numpy as np
import matplotlib.pyplot as plt
import copy

np.random.seed(42)

# ==================================================
# 1. DATASET GENERATION: TWO-MOONS CLASSIFICATION
# ==================================================

def create_dataset(n=1200, noise=0.12):

    n1 = n // 2
    n2 = n - n1

    t1 = np.random.rand(n1) * np.pi
    t2 = np.random.rand(n2) * np.pi

    moon1 = np.column_stack((
        np.cos(t1),
        np.sin(t1)
    ))

    moon2 = np.column_stack((
        1 - np.cos(t2),
        0.5 - np.sin(t2)
    ))

    X = np.vstack((moon1, moon2))
    y = np.concatenate((
        np.zeros(n1),
        np.ones(n2)
    )).reshape(-1, 1)

    X += np.random.normal(0, noise, X.shape)

    indices = np.random.permutation(n)

    return X[indices], y[indices]


X, y = create_dataset()

# ==================================================
# 2. TRAIN / VALIDATION / TEST SPLIT
# ==================================================

n = len(X)

train_end = int(0.70 * n)
val_end = int(0.85 * n)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:val_end]
y_val = y[train_end:val_end]

X_test = X[val_end:]
y_test = y[val_end:]

# Standardization using training data only
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8

X_train = ((X_train - mean) / std).T
X_val = ((X_val - mean) / std).T
X_test = ((X_test - mean) / std).T

y_train = y_train.T
y_val = y_val.T
y_test = y_test.T

# ==================================================
# 3. ACTIVATION AND LOSS FUNCTIONS
# ==================================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def binary_cross_entropy(y_hat, y):
    eps = 1e-8
    y_hat = np.clip(y_hat, eps, 1 - eps)

    return -np.mean(
        y * np.log(y_hat) +
        (1 - y) * np.log(1 - y_hat)
    )


# ==================================================
# 4. NEURAL NETWORK CLASS
# ==================================================

class NeuralNetwork:

    def __init__(
        self,
        hidden_layers,
        learning_rate=0.01,
        l2=0.0,
        dropout=0.0,
        seed=42
    ):

        self.learning_rate = learning_rate
        self.l2 = l2
        self.dropout = dropout

        self.rng = np.random.default_rng(seed)

        self.sizes = [2] + hidden_layers + [1]
        self.num_layers = len(self.sizes) - 1

        self.W = {}
        self.b = {}

        self.mW = {}
        self.vW = {}
        self.mb = {}
        self.vb = {}

        self.t = 0

        for i in range(1, self.num_layers + 1):

            fan_in = self.sizes[i - 1]
            fan_out = self.sizes[i]

            if i < self.num_layers:
                scale = np.sqrt(2 / fan_in)
            else:
                scale = np.sqrt(1 / fan_in)

            self.W[i] = (
                self.rng.standard_normal((fan_out, fan_in))
                * scale
            )

            self.b[i] = np.zeros((fan_out, 1))

            self.mW[i] = np.zeros_like(self.W[i])
            self.vW[i] = np.zeros_like(self.W[i])
            self.mb[i] = np.zeros_like(self.b[i])
            self.vb[i] = np.zeros_like(self.b[i])

    # ==================================================
    # 5. FORWARD PROPAGATION
    # ==================================================

    def forward(self, X, training=False):

        A = X
        activations = [A]
        pre_activations = []
        dropout_masks = []

        for i in range(1, self.num_layers + 1):

            Z = self.W[i] @ A + self.b[i]
            pre_activations.append(Z)

            if i < self.num_layers:

                A = relu(Z)

                if training and self.dropout > 0:

                    mask = (
                        self.rng.random(A.shape) >= self.dropout
                    ).astype(float)

                    A = A * mask / (1 - self.dropout)

                else:
                    mask = None

                dropout_masks.append(mask)

            else:
                A = sigmoid(Z)

            activations.append(A)

        cache = (
            activations,
            pre_activations,
            dropout_masks
        )

        return A, cache

    # ==================================================
    # 6. COST FUNCTION WITH L2
    # ==================================================

    def compute_loss(self, y_hat, y):

        loss = binary_cross_entropy(y_hat, y)

        m = y.shape[1]

        penalty = sum(
            np.sum(self.W[i] ** 2)
            for i in self.W
        )

        return loss + (self.l2 / (2 * m)) * penalty

    # ==================================================
    # 7. BACKPROPAGATION
    # ==================================================

    def backward(self, y, cache):

        activations, pre_activations, masks = cache

        m = y.shape[1]

        dW = {}
        db = {}

        # Output layer
        dZ = activations[-1] - y

        for i in range(self.num_layers, 0, -1):

            dW[i] = (
                dZ @ activations[i - 1].T / m
                + self.l2 * self.W[i] / m
            )

            db[i] = np.sum(
                dZ,
                axis=1,
                keepdims=True
            ) / m

            if i > 1:

                dA = self.W[i].T @ dZ

                # Dropout backward pass
                mask = masks[i - 2]

                if mask is not None:
                    dA = dA * mask / (1 - self.dropout)

                # ReLU derivative
                dZ = dA * (
                    pre_activations[i - 2] > 0
                )

        return dW, db

    # ==================================================
    # 8. ADAM OPTIMIZER
    # ==================================================

    def update(self, dW, db):

        self.t += 1

        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        for i in range(1, self.num_layers + 1):

            self.mW[i] = (
                beta1 * self.mW[i]
                + (1 - beta1) * dW[i]
            )

            self.vW[i] = (
                beta2 * self.vW[i]
                + (1 - beta2) * dW[i] ** 2
            )

            self.mb[i] = (
                beta1 * self.mb[i]
                + (1 - beta1) * db[i]
            )

            self.vb[i] = (
                beta2 * self.vb[i]
                + (1 - beta2) * db[i] ** 2
            )

            mW_hat = self.mW[i] / (1 - beta1 ** self.t)
            vW_hat = self.vW[i] / (1 - beta2 ** self.t)

            mb_hat = self.mb[i] / (1 - beta1 ** self.t)
            vb_hat = self.vb[i] / (1 - beta2 ** self.t)

            self.W[i] -= (
                self.learning_rate * mW_hat
                / (np.sqrt(vW_hat) + eps)
            )

            self.b[i] -= (
                self.learning_rate * mb_hat
                / (np.sqrt(vb_hat) + eps)
            )

    # ==================================================
    # 9. TRAINING WITH EARLY STOPPING
    # ==================================================

    def fit(
        self,
        X,
        y,
        X_val,
        y_val,
        epochs=500,
        batch_size=32,
        patience=40
    ):

        train_losses = []
        val_losses = []

        best_loss = float("inf")
        best_parameters = None
        wait = 0

        for epoch in range(epochs):

            indices = self.rng.permutation(X.shape[1])

            for start in range(0, X.shape[1], batch_size):

                idx = indices[start:start + batch_size]

                Xb = X[:, idx]
                yb = y[:, idx]

                y_hat, cache = self.forward(Xb, training=True)

                dW, db = self.backward(yb, cache)

                self.update(dW, db)

            # Evaluate without dropout
            train_pred, _ = self.forward(X)
            val_pred, _ = self.forward(X_val)

            train_loss = self.compute_loss(train_pred, y)
            val_loss = self.compute_loss(val_pred, y_val)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            # Save best model
            if val_loss < best_loss - 1e-7:

                best_loss = val_loss

                best_parameters = (
                    copy.deepcopy(self.W),
                    copy.deepcopy(self.b)
                )

                wait = 0

            else:
                wait += 1

            if epoch % 50 == 0:
                print(
                    f"Epoch {epoch:3d} | "
                    f"Train: {train_loss:.4f} | "
                    f"Validation: {val_loss:.4f}"
                )

            if wait >= patience:
                print("Early stopping at epoch:", epoch + 1)
                break

        # Restore best validation model
        self.W, self.b = best_parameters

        self.train_losses = train_losses
        self.val_losses = val_losses

        return train_losses, val_losses

    # ==================================================
    # 10. PREDICTION
    # ==================================================

    def predict(self, X):

        probabilities, _ = self.forward(X)

        return (probabilities >= 0.5).astype(int)


# ==================================================
# 11. EVALUATION METRICS
# ==================================================

def evaluate(model, X, y):

    predictions = model.predict(X)

    tp = np.sum((predictions == 1) & (y == 1))
    tn = np.sum((predictions == 0) & (y == 0))
    fp = np.sum((predictions == 1) & (y == 0))
    fn = np.sum((predictions == 0) & (y == 1))

    accuracy = (tp + tn) / (tp + tn + fp + fn)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-8)
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    return accuracy


# ==================================================
# 12. TRAIN THREE MODELS
# ==================================================

models = {
    "Logistic Regression": NeuralNetwork(
        [],
        learning_rate=0.01
    ),

    "2-Layer ANN": NeuralNetwork(
        [8],
        learning_rate=0.01
    ),

    "Multilayer ANN": NeuralNetwork(
        [16, 8],
        learning_rate=0.003,
        l2=0.001,
        dropout=0.10
    )
}

histories = {}

for name, model in models.items():

    print("\n==============================")
    print("Training:", name)
    print("==============================")

    histories[name] = model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=500,
        batch_size=32,
        patience=40
    )

    print("\nTest evaluation:", name)
    evaluate(model, X_test, y_test)


# ==================================================
# 13. PLOT TRAINING CURVES
# ==================================================

plt.figure(figsize=(10, 5))

for name, (train_loss, val_loss) in histories.items():

    plt.plot(
        val_loss,
        label=name + " Validation"
    )

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ANN Model Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("ann_model_comparison.png", dpi=150)
plt.show()


# ==================================================
# 14. VISUALIZE DECISION BOUNDARY
# ==================================================

plt.figure(figsize=(8, 6))

for i, (name, model) in enumerate(models.items(), 1):

    plt.subplot(1, 3, i)

    x_min, x_max = X_test[0].min() - 0.5, X_test[0].max() + 0.5
    y_min, y_max = X_test[1].min() - 0.5, X_test[1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 150),
        np.linspace(y_min, y_max, 150)
    )

    grid = np.vstack((
        xx.ravel(),
        yy.ravel()
    ))

    Z = model.predict(grid).reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(
        X_test[0],
        X_test[1],
        c=y_test.ravel(),
        s=10,
        edgecolors="k"
    )

    plt.title(name)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

plt.tight_layout()
plt.savefig("ann_decision_boundaries.png", dpi=150)
plt.show()

print("\nANN PROJECT COMPLETED!")
