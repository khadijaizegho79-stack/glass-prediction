
import numpy as np
import streamlit as st
import pickle

# Configuration de la page
st.set_page_config(
    page_title="Glass Prediction",
    page_icon="🔬",
    layout="wide"
)

# Définition du modèle
class LogisticRegressionSinglePerceptronModel:

    def __init__(self, eta, inputLayer):
        self.eta = eta
        self.w = np.zeros(inputLayer)
        self.b = 0
        self.E = []

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def feedforward(self, X):
        return self.sigmoid(np.dot(X, self.w) + self.b)

    def error(self, h, y):
        eps = 1e-9
        loss = (-y * np.log(h + eps) -
                (1 - y) * np.log(1 - h + eps)).mean()
        self.E.append(loss)

    def backprop(self, X, y, h):
        m = X.shape[0]
        self.w -= self.eta * np.dot(X.T, (h - y)) / m
        self.b -= self.eta * np.sum(h - y) / m

    def train(self, X, y, epochs):
        for _ in range(epochs):
            h = self.feedforward(X)
            self.backprop(X, y, h)
            self.error(h, y)

    def classify(self, X):
        return (self.feedforward(X) >= 0.5).astype(int)


# Chargement du modèle
with open("glass_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("glass_scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


# Design de la page
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

.main-title {
    text-align: center;
    color: #17365D;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748B;
    font-size: 17px;
}

div.stButton > button {
    background-color: #17365D;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 30px;
    font-size: 18px;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #285A8E;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Titre
st.markdown(
    '<p class="main-title">🔬 Glass Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning - Glass Classification</p>',
    unsafe_allow_html=True
)

st.divider()

st.write("### Enter the glass characteristics")
st.write("Please enter the chemical and physical properties of the glass.")

# Saisie des données
col1, col2 = st.columns(2)

with col1:
    RI = st.number_input("RI - Refractive Index", value=1.50000, format="%.5f")
    Na = st.number_input("Na - Sodium", value=13.0)
    Mg = st.number_input("Mg - Magnesium", value=3.0)
    Al = st.number_input("Al - Aluminum", value=1.0)
    Si = st.number_input("Si - Silicon", value=72.0)

with col2:
    K = st.number_input("K - Potassium", value=0.5)
    Ca = st.number_input("Ca - Calcium", value=8.0)
    Ba = st.number_input("Ba - Barium", value=0.0)
    Fe = st.number_input("Fe - Iron", value=0.0)

st.divider()

# Bouton de prédiction
if st.button("🔍 Predict Glass Type"):

    data = np.array([[RI, Na, Mg, Al, Si, K, Ca, Ba, Fe]])

    data_scaled = scaler.transform(data)

    prediction = model.classify(data_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("Group 1 - Type ≤ 4")
        st.write("The glass sample belongs to Group 1.")
    else:
        st.info("Group 0 - Type > 4")
        st.write("The glass sample belongs to Group 0.")

st.divider()

# Informations
st.markdown("### About the model")
st.write("""
This application uses a Logistic Regression Single Perceptron
model to classify glass samples into two groups based on
their physical and chemical characteristics.
""")

st.caption("Glass Classification Project | Machine Learning")
