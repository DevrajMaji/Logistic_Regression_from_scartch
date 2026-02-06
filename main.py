import numpy as np
from logistic_regression import LogisticRegressionScratch


def main():
    # Sample dataset (binary classification)
    X = np.array([
        [2, 3],
        [1, 5],
        [2, 8],
        [5, 2],
        [6, 1],
        [7, 3]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    # Initialize model
    model = LogisticRegressionScratch(
        learning_rate=0.1,
        epochs=1000
    )

    # Train model
    model.fit(X, y)

    # Predictions
    predictions = model.predict(X)

    # Output
    print("Actual labels:     ", y)
    print("Predicted labels:  ", predictions)

    # Accuracy
    accuracy = np.mean(predictions == y)
    print(f"Accuracy: {accuracy:.2f}")


if __name__ == "__main__":
    main()
