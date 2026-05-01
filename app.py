import streamlit as st
from dataset import get_dataset
from models import train_models
from visualize import plot_boundary
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


# ================================
# PAGE
# ================================
st.set_page_config(layout="wide")
st.title("🧠 NeuroScope: Perceptron vs MLP")

# ================================
# SIDEBAR
# ================================
st.sidebar.header("⚙️ Controls")

epochs = st.sidebar.slider("Epochs", 100, 1000, 300)
lr = st.sidebar.selectbox("Learning Rate", [0.001, 0.01, 0.1])
activation = st.sidebar.selectbox("Activation", ["relu", "tanh", "logistic"])
dataset_name = st.sidebar.selectbox(
    "Select Dataset",
    ["XOR", "Moons", "Circles", "Linear", "Iris"]
)

file = None
if dataset_name == "Iris":
    file = st.sidebar.file_uploader("Upload iris.csv", type=["csv"])

file = st.sidebar.file_uploader("Upload iris.csv", type=["csv"])

train_btn = st.sidebar.button("🚀 Train Models")


# ================================
# MAIN
# ================================
if file and train_btn:


    X, y = get_dataset(dataset_name, file)

    perceptron, mlp, scaler, acc_p, acc_m = train_models(
        X, y, epochs, lr, activation
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Perceptron")
        fig1 = plot_boundary(perceptron, scaler, X, y, "Perceptron Boundary")
        st.pyplot(fig1)
        st.write(f"Accuracy: {acc_p:.2f}")

    with col2:
        st.subheader("MLP")
        fig2 = plot_boundary(mlp, scaler, X, y, "MLP Boundary")
        st.pyplot(fig2)
        st.write(f"Accuracy: {acc_m:.2f}")