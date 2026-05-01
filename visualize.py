import numpy as np
import matplotlib.pyplot as plt


def plot_boundary(model, scaler, X, y, title):
    h = 0.02
    X_scaled = scaler.transform(X)

    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(5, 4))

    # Background
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")

    # Points
    scatter = ax.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=y,
        cmap="coolwarm",
        edgecolors='k'
    )

    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    return fig