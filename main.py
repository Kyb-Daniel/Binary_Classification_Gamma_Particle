"""
MAGIC Gamma Telescope – Binary Classifier Comparison
=====================================================
Compares KNN, Naive Bayes, Logistic Regression, SVM, and a Neural Network
on the UCI MAGIC Gamma Telescope dataset.

Dataset: http://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
Target:  gamma (1) vs. hadron (0)

Usage:
    python main.py
"""

from data_loader import load_data, split_data, COLS
from preprocessing import scale_data, plot_feature_distributions
from models import (
    train_knn,
    train_naive_bayes,
    train_logistic_regression,
    train_svm,
    train_neural_network,
    hyperparameter_search,
)
from evaluation import evaluate_model, plot_history


DATA_PATH = "data/magic04.data"


def main():
    # 1. Load & Split
    df = load_data(DATA_PATH)
    train, valid, test = split_data(df)

    #  2. Optional: explore feature distributions
    # plot_feature_distributions(df, COLS[:-1])

    # 3. Preprocess
    x_train, y_train = scale_data(train, oversample=True)
    x_valid, y_valid = scale_data(valid, oversample=False)
    x_test,  y_test  = scale_data(test,  oversample=False)

    # 4. Classical ML Models
    knn_model = train_knn(x_train, y_train, n_neighbors=5)
    evaluate_model(knn_model, x_test, y_test, "K-Nearest Neighbors")

    nb_model = train_naive_bayes(x_train, y_train)
    evaluate_model(nb_model, x_test, y_test, "Naive Bayes")

    lg_model = train_logistic_regression(x_train, y_train)
    evaluate_model(lg_model, x_test, y_test, "Logistic Regression")

    svm_model = train_svm(x_train, y_train)
    evaluate_model(svm_model, x_test, y_test, "Support Vector Machine")

    # 5. Neural Network (single run)
    nn_model, history = train_neural_network(
        x_train, y_train,
        num_nodes=32,
        dropout_prob=0.2,
        learning_rate=0.001,
        batch_size=32,
        epochs=100,
    )
    plot_history(history)
    evaluate_model(nn_model, x_test, y_test, "Neural Network", neural_network=True)

    #  6. Neural Network Hyperparameter Search (slow!)
    # best_model = hyperparameter_search(x_train, y_train, x_valid, y_valid, epochs=100)
    # evaluate_model(best_model, x_test, y_test, "Best Neural Network", neural_network=True)


if __name__ == "__main__":
    main()
