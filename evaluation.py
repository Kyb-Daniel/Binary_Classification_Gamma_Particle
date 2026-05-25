import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report


def evaluate_model(model, x_test, y_test, model_name: str = "Model", neural_network: bool = False):
    """
    Print a full classification report for a trained model.

    Args:
        model:          Trained sklearn or Keras model.
        x_test:         Test features.
        y_test:         True test labels.
        model_name:     Label shown in the printed header.
        neural_network: Set True for Keras models (uses sigmoid threshold of 0.5).
    """
    if neural_network:
        y_pred = (model.predict(x_test) > 0.5).astype(int).reshape(-1,)
    else:
        y_pred = model.predict(x_test)

    print(f"\n{'='*40}")
    print(f" {model_name}")
    print(f"{'='*40}")
    print(classification_report(y_test, y_pred, target_names=["Hadron", "Gamma"]))


def plot_history(history):
    """
    Plot training vs. validation loss and accuracy curves for a Keras model.

    Args:
        history: History object returned by model.fit().
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(history.history["loss"], label="train loss")
    ax1.plot(history.history["val_loss"], label="val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Binary Cross Entropy")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history["accuracy"], label="train accuracy")
    ax2.plot(history.history["val_accuracy"], label="val accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()
