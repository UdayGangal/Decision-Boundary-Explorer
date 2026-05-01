import numpy as np
from sklearn.datasets import make_moons, make_circles, make_blobs
import pandas as pd


def get_dataset(name, file=None):

    if name == "XOR":
        X = np.array([
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ])
        y = np.array([0, 1, 1, 0])

    elif name == "Moons":
        X, y = make_moons(n_samples=200, noise=0.2, random_state=42)

    elif name == "Circles":
        X, y = make_circles(n_samples=200, noise=0.1, factor=0.5, random_state=42)

    elif name == "Linear":
        X, y = make_blobs(n_samples=200, centers=2, random_state=42)

    elif name == "Iris" and file is not None:
        df = pd.read_csv(file)
        X = df[['petal_length', 'petal_width']].values
        y = (df['species'] == 'setosa').astype(int)

    else:
        raise ValueError("Invalid dataset")

    return X, y