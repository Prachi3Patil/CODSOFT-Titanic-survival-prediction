import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("titanic_model.pkl")

st.title("🚢 Titanic Survival Prediction")

st.write("Enter passenger details to predict survival.")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.selectbox("Gender", ["Male", "Female"])

age = st.slider("Age", 1, 80, 25)

sibsp = st.number_input("Number of Siblings/Spouses", 0, 10, 0)

parch = st.number_input("Number of Parents/Children", 0, 10, 0)

fare = st.number_input("Fare", 0.0, 600.0, 50.0)

embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# Encoding
sex = 1 if sex == "Female" else 0

embarked_map = {"C": 0, "Q": 1, "S": 2}
embarked = embarked_map[embarked]

# Prediction
if st.button("Predict"):

    data = pd.DataFrame(
        [[pclass, sex, age, sibsp, parch, fare, embarked]],
        columns=[
            "Pclass",
            "Sex",
            "Age",
            "SibSp",
            "Parch",
            "Fare",
            "Embarked"
        ]
    )

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("✅ Passenger Survived")
    else:
        st.error("❌ Passenger Did Not Survive")