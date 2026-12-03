
import numpy as np


class Perceptron:

    def __init__(self, learning_rate=0.1, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0

    # Binary step activation
    def step_function(self, z):
        return 1 if z >= 0 else 0

    # Prediction for one example
    def predict_one(self, x):
        z = np.dot(x, self.weights) + self.bias
        return self.step_function(z)

    # Training
    def fit(self, X, y):

        number_of_features = X.shape[1]

        # Initialize parameters
        self.weights = np.zeros(number_of_features)
        self.bias = 0

        for epoch in range(self.epochs):

            total_errors = 0

            for x_i, y_i in zip(X, y):

                # Prediction
                prediction = self.predict_one(x_i)

                # Calculate error
                error = y_i - prediction

                if error != 0:
                    total_errors += 1

                # Update weights
                self.weights += (
                    self.learning_rate * error * x_i
                )

                # Update bias
                self.bias += self.learning_rate * error

            # Stop if all predictions are correct
            if total_errors == 0:
                print(f"Converged at epoch {epoch + 1}")
                break

    # Prediction for multiple examples
    def predict(self, X):
        return np.array([
            self.predict_one(x_i) for x_i in X
        ])

    # Accuracy
    def accuracy(self, X, y):
        predictions = self.predict(X)
        return np.mean(predictions == y)


# ----------------------------------
# AND Gate Dataset
# ----------------------------------

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])


# ----------------------------------
# Train Model
# ----------------------------------

model = Perceptron(
    learning_rate=0.1,
    epochs=100
)

model.fit(X, y)


# ----------------------------------
# Predictions
# ----------------------------------

predictions = model.predict(X)

print("Weights:", model.weights)
print("Bias:", model.bias)

print("Predictions:", predictions)
print("Actual:", y)

print("Accuracy:", model.accuracy(X, y))
