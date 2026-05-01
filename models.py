from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def train_models(X, y, epochs, lr, activation):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Perceptron
    perceptron = Perceptron(max_iter=epochs, eta0=lr)
    perceptron.fit(X_scaled, y)

    # MLP
    mlp = MLPClassifier(
        hidden_layer_sizes=(10,),
        activation=activation,
        learning_rate_init=lr,
        max_iter=epochs
    )
    mlp.fit(X_scaled, y)

    # Predictions
    y_pred_p = perceptron.predict(X_scaled)
    y_pred_m = mlp.predict(X_scaled)

    acc_p = accuracy_score(y, y_pred_p)
    acc_m = accuracy_score(y, y_pred_m)

    return perceptron, mlp, scaler, acc_p, acc_m