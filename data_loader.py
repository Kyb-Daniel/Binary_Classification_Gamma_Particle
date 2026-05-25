import numpy as np
import pandas as pd

# Source: http://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
COLS = ["fLength", "fWidth", "fSize", "fConc", "fConc1",
        "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"]


def load_data(filepath: str) -> pd.DataFrame:
    """Load the MAGIC Gamma Telescope dataset and encode the target class."""
    df = pd.read_csv(filepath, names=COLS)
    df["class"] = (df["class"] == "g").astype(int)  # gamma=1, hadron=0
    return df


def split_data(df: pd.DataFrame, split=(0.6, 0.8)):
    """
    Randomly shuffle and split dataframe into train, validation, test sets.
    Default ratio: 60% train / 20% validation / 20% test.
    """
    shuffled = df.sample(frac=1, random_state=42)
    n = len(shuffled)
    train = shuffled.iloc[:int(split[0] * n)]
    valid = shuffled.iloc[int(split[0] * n):int(split[1] * n)]
    test  = shuffled.iloc[int(split[1] * n):]
    return train, valid, test
