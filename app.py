import streamlit as st
import pandas as pd
import joblib

# Load trained pipeline model
model = joblib.load("model/titanic_survival_model.pkl")

st.title("Titanic Survival Prediction System")
st.write("Enter passenger details to predict survival.")

# Inputs
pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", 0.0, 100.0, 28.0)
fare = st.number_input("Fare", 0.0, 600.0, 15.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

if st.button("Predict Survival"):
    input_df = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "Fare": fare,
        "Embarked": embarked
    }])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("✅ Survived")
    else:
        st.error("❌ Did Not Survive")
