import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# Cost Function
# --------------------------------------------------

def compute_loss(w):
    """
    Cost function:

        J(w) = w^2

    The minimum occurs at:
        w = 0
    """
    return w ** 2


# --------------------------------------------------
# Gradient Descent
# --------------------------------------------------

def gradient_descent(w, learning_rate, epochs):

    losses = []
    weights = []

    for epoch in range(epochs):

        # ------------------------------------------
        # 1. Calculate current loss
        # ------------------------------------------

        loss = compute_loss(w)

        # Store values for visualization
        losses.append(loss)
        weights.append(w)

        # ------------------------------------------
        # 2. Calculate gradient
        #
        # J(w) = w^2
        #
        # dJ/dw = 2w
        # ------------------------------------------

        gradient = 2 * w

        # ------------------------------------------
        # 3. Update parameter
        #
        # w_new = w - learning_rate * gradient
        # ------------------------------------------

        w = w - learning_rate * gradient

        # ------------------------------------------
        # 4. Print progress
        # ------------------------------------------

        if epoch % 10 == 0 or epoch == epochs - 1:

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Loss: {loss:.6f} | "
                f"w: {w:.6f} | "
                f"Gradient: {gradient:.6f}"
            )

    return w, losses, weights


# --------------------------------------------------
# Main Program
# --------------------------------------------------

if __name__ == "__main__":

    # Initial parameter
    w = 10.0

    # Learning rate
    learning_rate = 0.1

    # Number of epochs
    epochs = 50

    print("Starting Gradient Descent")
    print("-" * 60)

    final_w, losses, weights = gradient_descent(
        w,
        learning_rate,
        epochs
    )

    print("-" * 60)
    print(f"Final w: {final_w:.6f}")
    print(f"Final loss: {compute_loss(final_w):.6f}")


    # --------------------------------------------------
    # Plot 1: Loss vs Epoch
    # --------------------------------------------------

    plt.figure()

    plt.plot(
        range(1, epochs + 1),
        losses
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Loss vs Epoch")

    plt.grid()

    plt.show()


    # --------------------------------------------------
    # Plot 2: Parameter vs Epoch
    # --------------------------------------------------

    plt.figure()

    plt.plot(
        range(1, epochs + 1),
        weights
    )

    plt.xlabel("Epoch")
    plt.ylabel("w")

    plt.title("Parameter Value vs Epoch")

    plt.grid()

    plt.show()