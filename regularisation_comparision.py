
import numpy as np
import matplotlib.pyplot as plt
import copy

np.random.seed(42)

# ---------------------------------
# 1. CREATE XOR DATASET
# ---------------------------------

def create_data(n):
    X = np.random.uniform(-1, 1, (n, 2))
    y = ((X[:, 0] * X[:, 1]) < 0).astype(float)
    return X.T, y.reshape(1, -1)

X_train, Y_train = create_data(300)
X_val, Y_val = create_data(1500)

# Add label noise to training data only
noise = np.random.rand(Y_train.shape[1]) < 0.10
Y_train[0, noise] = 1 - Y_train[0, noise]

# ---------------------------------
# 2. MODEL INITIALIZATION
# ---------------------------------

def initialize():
    return {
        "W1": np.random.randn(32, 2) * np.sqrt(2 / 2),
        "b1": np.zeros((32, 1)),
        "gamma": np.ones((32, 1)),
        "beta": np.zeros((32, 1)),
        "W2": np.random.randn(1, 32) * 0.1,
        "b2": np.zeros((1, 1))
    }

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def bce(y_hat, y):
    eps = 1e-8
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return -np.mean(
        y * np.log(y_hat) +
        (1 - y) * np.log(1 - y_hat)
    )

# ---------------------------------
# 3. FORWARD PROPAGATION
# ---------------------------------

def forward(X, p, state, training,
            use_bn, dropout_rate):

    Z1_raw = p["W1"] @ X + p["b1"]

    if use_bn:
        if training:
            mean = np.mean(Z1_raw, axis=1, keepdims=True)
            var = np.var(Z1_raw, axis=1, keepdims=True)

            state["mean"] = (
                0.9 * state["mean"] + 0.1 * mean
            )
            state["var"] = (
                0.9 * state["var"] + 0.1 * var
            )
        else:
            mean = state["mean"]
            var = state["var"]

        inv_std = 1 / np.sqrt(var + 1e-8)
        X_norm = (Z1_raw - mean) * inv_std

        Z1 = p["gamma"] * X_norm + p["beta"]
    else:
        X_norm = None
        inv_std = None
        Z1 = Z1_raw

    A1 = np.maximum(0, Z1)

    mask = None

    # Dropout is used only during training
    if training and dropout_rate > 0:
        mask = (
            np.random.rand(*A1.shape) > dropout_rate
        ).astype(float)

        A1 = A1 * mask / (1 - dropout_rate)

    Z2 = p["W2"] @ A1 + p["b2"]
    A2 = sigmoid(Z2)

    cache = {
        "X": X,
        "Z1": Z1,
        "A1": A1,
        "X_norm": X_norm,
        "inv_std": inv_std,
        "mask": mask
    }

    return A2, cache

# ---------------------------------
# 4. BACKPROPAGATION
# ---------------------------------

def backward(Y, A2, cache, p, use_bn,
             dropout_rate, l2):

    X = cache["X"]
    Z1 = cache["Z1"]
    A1 = cache["A1"]
    m = X.shape[1]

    dZ2 = A2 - Y

    dW2 = dZ2 @ A1.T / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dA1 = p["W2"].T @ dZ2

    # Dropout backward pass
    if cache["mask"] is not None:
        dA1 = dA1 * cache["mask"] / (1 - dropout_rate)

    dZ1 = dA1 * (Z1 > 0)

    grads = {}

    if use_bn:
        dBeta = np.sum(dZ1, axis=1, keepdims=True)
        dGamma = np.sum(
            dZ1 * cache["X_norm"],
            axis=1,
            keepdims=True
        )

        dX_norm = dZ1 * p["gamma"]
        B = dX_norm.shape[1]

        dZ1_raw = (
            cache["inv_std"] / B
        ) * (
            B * dX_norm
            - np.sum(dX_norm, axis=1, keepdims=True)
            - cache["X_norm"] * np.sum(
                dX_norm * cache["X_norm"],
                axis=1,
                keepdims=True
            )
        )

        grads["gamma"] = dGamma / m
        grads["beta"] = dBeta / m

    else:
        dZ1_raw = dZ1

    dW1 = dZ1_raw @ X.T / m
    db1 = np.sum(dZ1_raw, axis=1, keepdims=True) / m

    # L2 regularization
    dW1 += (l2 / X_train.shape[1]) * p["W1"]
    dW2 += (l2 / X_train.shape[1]) * p["W2"]

    grads["W1"] = dW1
    grads["b1"] = db1
    grads["W2"] = dW2
    grads["b2"] = db2

    return grads

# ---------------------------------
# 5. ADAM OPTIMIZER
# ---------------------------------

def adam_update(p, grads, ms, vs, t, lr=0.001):

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    for key in grads:

        ms[key] = beta1 * ms[key] + (1-beta1) * grads[key]
        vs[key] = beta2 * vs[key] + (1-beta2) * grads[key]**2

        m_hat = ms[key] / (1 - beta1**t)
        v_hat = vs[key] / (1 - beta2**t)

        p[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)

# ---------------------------------
# 6. TRAINING FUNCTION
# ---------------------------------

def train_model(regularized):

    np.random.seed(42)

    p = initialize()

    use_bn = regularized
    dropout_rate = 0.25 if regularized else 0.0
    l2 = 0.01 if regularized else 0.0

    state = {
        "mean": np.zeros((32, 1)),
        "var": np.ones((32, 1))
    }

    ms = {k: np.zeros_like(v) for k, v in p.items()}
    vs = {k: np.zeros_like(v) for k, v in p.items()}

    train_losses = []
    val_losses = []

    best_val = float("inf")
    best_p = None
    best_state = None
    patience = 25
    wait = 0
    t = 0

    epochs = 300
    batch_size = 32

    for epoch in range(epochs):

        indices = np.random.permutation(X_train.shape[1])

        for start in range(0, len(indices), batch_size):

            idx = indices[start:start + batch_size]

            Xb = X_train[:, idx]
            Yb = Y_train[:, idx]

            # Forward
            A2, cache = forward(
                Xb, p, state, True,
                use_bn, dropout_rate
            )

            # Backward
            grads = backward(
                Yb, A2, cache, p,
                use_bn, dropout_rate, l2
            )

            # Adam update
            t += 1
            adam_update(p, grads, ms, vs, t)

        # Evaluate after each epoch
        train_pred, _ = forward(
            X_train, p, state, False,
            use_bn, 0
        )

        val_pred, _ = forward(
            X_val, p, state, False,
            use_bn, 0
        )

        train_loss = bce(train_pred, Y_train)
        val_loss = bce(val_pred, Y_val)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Early stopping
        if val_loss < best_val:
            best_val = val_loss
            best_p = copy.deepcopy(p)
            best_state = copy.deepcopy(state)
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            print("Early stopping at epoch:", epoch + 1)
            break

    # Restore best model
    p = best_p
    state = best_state

    final_train, _ = forward(
        X_train, p, state, False, use_bn, 0
    )

    final_val, _ = forward(
        X_val, p, state, False, use_bn, 0
    )

    train_accuracy = np.mean(
        (final_train >= 0.5) == Y_train
    )

    val_accuracy = np.mean(
        (final_val >= 0.5) == Y_val
    )

    return (
        train_losses,
        val_losses,
        train_accuracy,
        val_accuracy
    )

# ---------------------------------
# 7. COMPARE BOTH MODELS
# ---------------------------------

print("Training baseline ANN...")
baseline = train_model(False)

print("\nTraining regularized ANN...")
regularized = train_model(True)

print("\nRESULTS")
print("Baseline train accuracy:", baseline[2])
print("Baseline validation accuracy:", baseline[3])

print("\nRegularized train accuracy:", regularized[2])
print("Regularized validation accuracy:", regularized[3])

# ---------------------------------
# 8. PLOT COMPARISON
# ---------------------------------

plt.figure(figsize=(10, 5))

plt.plot(baseline[1], label="Baseline Validation Loss")
plt.plot(regularized[1], label="Regularized Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Before vs After Regularization")
plt.legend()
plt.grid()
plt.show()