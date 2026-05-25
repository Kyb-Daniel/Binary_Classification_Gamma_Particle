import tensorflow as tf
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


# Classical ML Models

def train_knn(x_train, y_train, n_neighbors: int = 5) -> KNeighborsClassifier:
    """
    Train a K-Nearest Neighbors classifier.
    Classifies based on the majority label among the k closest training samples
    using Euclidean distance.

    Args:
        n_neighbors: Number of neighbors to consider (default: 5).
    """
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(x_train, y_train)
    return model


def train_naive_bayes(x_train, y_train) -> GaussianNB:
    """
    Train a Gaussian Naive Bayes classifier.
    Assumes features are normally distributed and independent given the class.
    """
    model = GaussianNB()
    model.fit(x_train, y_train)
    return model


def train_logistic_regression(x_train, y_train) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.
    Models the probability of each class using a linear decision boundary.
    """
    model = LogisticRegression()
    model.fit(x_train, y_train)
    return model


def train_svm(x_train, y_train) -> SVC:
    """
    Train a Support Vector Machine classifier.
    Finds the hyperplane that maximises the margin between the two classes.
    """
    model = SVC()
    model.fit(x_train, y_train)
    return model


#  Neural Network

def train_neural_network(
    x_train, y_train,
    num_nodes: int,
    dropout_prob: float,
    learning_rate: float,
    batch_size: int,
    epochs: int,
):
    """
    Build and train a two-hidden-layer binary classification neural network.

    Architecture:
        Dense(num_nodes, relu) → Dropout → Dense(num_nodes, relu) → Dropout → Dense(1, sigmoid)

    Args:
        num_nodes:     Number of neurons per hidden layer.
        dropout_prob:  Fraction of neurons randomly dropped during training
                       to reduce overfitting.
        learning_rate: Step size for the Adam optimizer.
        batch_size:    Number of samples per gradient update.
        epochs:        Number of full passes through the training data.

    Returns:
        model:   Trained Keras model.
        history: Training history (loss & accuracy per epoch).
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(num_nodes, activation="relu", input_shape=(10,)),
        tf.keras.layers.Dropout(dropout_prob),
        tf.keras.layers.Dense(num_nodes, activation="relu"),
        tf.keras.layers.Dropout(dropout_prob),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=0,
    )

    return model, history


def hyperparameter_search(x_train, y_train, x_valid, y_valid, epochs: int = 100):
    """
    Grid search over key neural network hyperparameters to find the model
    with the lowest validation loss.

    Search space:
        num_nodes:     [16, 32, 64]
        dropout_prob:  [0.0, 0.2]
        learning_rate: [0.01, 0.005, 0.001]
        batch_size:    [32, 64, 128]

    Args:
        epochs: Number of training epochs for each candidate model.

    Returns:
        best_model: Keras model with the lowest observed validation loss.
    """
    least_val_loss = float("inf")
    best_model = None

    for num_nodes in [16, 32, 64]:
        for dropout_prob in [0, 0.2]:
            for learning_rate in [0.01, 0.005, 0.001]:
                for batch_size in [32, 64, 128]:
                    print(f"Training: {num_nodes} nodes | {dropout_prob} dropout "
                          f"| {learning_rate} lr | {batch_size} batch")

                    model, history = train_neural_network(
                        x_train, y_train,
                        num_nodes, dropout_prob,
                        learning_rate, batch_size, epochs,
                    )

                    val_loss, _ = model.evaluate(x_valid, y_valid, verbose=0)

                    if val_loss < least_val_loss:
                        least_val_loss = val_loss
                        best_model = model

    print(f"\nBest validation loss: {least_val_loss:.4f}")
    return best_model
