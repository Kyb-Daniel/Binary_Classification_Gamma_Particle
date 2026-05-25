import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler


def scale_data(dataframe: pd.DataFrame, oversample: bool = False):
    """
    Standardize features and optionally oversample the minority class.

    Args:
        dataframe:  DataFrame with features in all columns except the last,
                    and the binary target in the last column.
        oversample: If True, apply RandomOverSampler to balance class distribution.

    Returns:
        x: Scaled feature array.
        y: Target array.
    """
    x = dataframe[dataframe.columns[:-1]].values
    y = dataframe[dataframe.columns[-1]].values

    scaler = StandardScaler()
    x = scaler.fit_transform(x)

    if oversample:
        ros = RandomOverSampler(random_state=42)
        x, y = ros.fit_resample(x, y)

    return x, y


def plot_feature_distributions(df: pd.DataFrame, cols: list):
    """
    Plot overlapping histograms for each feature, separated by class label.
    Useful for identifying features that distinguish gamma from hadron events.

    Args:
        df:   Full DataFrame including the 'class' column.
        cols: List of feature column names to plot (excluding 'class').
    """
    for label in cols:
        plt.hist(df[df["class"] == 1][label], color="blue",
                 label="gamma", alpha=0.7, density=True)
        plt.hist(df[df["class"] == 0][label], color="red",
                 label="hadron", alpha=0.7, density=True)
        plt.title(label)
        plt.ylabel("Probability")
        plt.xlabel(label)
        plt.legend()
        plt.show()
