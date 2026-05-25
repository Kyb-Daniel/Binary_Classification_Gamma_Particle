# MAGIC Gamma Telescope – Classifier Comparison 

A machine learning project comparing five classification algorithms on the [UCI MAGIC Gamma Telescope dataset](http://archive.ics.uci.edu/dataset/159/magic+gamma+telescope).

The goal is to distinguish **gamma** (signal) from **hadron** (background) events based on 10 physical features recorded by the telescope.

## Models Compared

| Model | Type |
|---|---|
| K-Nearest Neighbors | Distance-based |
| Naive Bayes | Probabilistic |
| Logistic Regression | Linear |
| Support Vector Machine | Kernel-based |
| Neural Network | Deep Learning |

## Tech Stack

- Python 3.x
- scikit-learn, imbalanced-learn
- TensorFlow / Keras
- NumPy, pandas, matplotlib

## Getting Started

```bash
git clone https://github.com/deinname/ml-gamma-classifier.git
cd ml-gamma-classifier
pip install -r requirements.txt
```

Download the dataset from [UCI](http://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) and place `magic04.data` in the `data/` folder.

```bash
python main.py
```

## Project Structure

```
ml-gamma-classifier/
│
├── main.py            # Entry point – runs all models
├── data_loader.py     # Load dataset & train/val/test split
├── preprocessing.py   # Feature scaling, oversampling, EDA plots
├── models.py          # All classifiers + neural network + hyperparameter search
├── evaluation.py      # Classification reports & training curves
├── requirements.txt
└── data/
    └── magic04.data
```

## Key Concepts

- **StandardScaler** – normalizes features to zero mean and unit variance
- **RandomOverSampler** – balances the imbalanced class distribution in training data
- **Dropout** – regularization technique to prevent neural network overfitting
- **Hyperparameter Search** – grid search over nodes, dropout, learning rate, batch size
