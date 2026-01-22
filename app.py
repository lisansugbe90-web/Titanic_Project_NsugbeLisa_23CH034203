# app.py
import streamlit as st
import pandas as pd
import joblib

# Load model & scaler
model = joblib.load("model/titanic_survival_model.joblib")
scaler = joblib.load("model/scaler.joblib")

st.title("Titanic Survival Prediction")
st.markdown("Enter passenger details to see if they would have survived.")

# Input fields
pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=28.0, step=1.0)
fare = st.number_input("Fare", min_value=0.0, value=15.0, step=1.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

if st.button("Predict Survival"):
    # Create DataFrame with same structure as training
    input_data = pd.DataFrame({
        'Pclass': [pclass],
        'Age': [age],
        'Fare': [fare],
        'Sex_male': [1 if sex == "male" else 0],
        'Embarked_Q': [1 if embarked == "Q" else 0],
        'Embarked_S': [1 if embarked == "S" else 0]
    })

    # Scale numerical columns
    num_cols = ['Age', 'Fare']
    input_data[num_cols] = scaler.transform(input_data[num_cols])

    # Predict
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"**Survived** (probability: {prob:.1%})")
    else:
        st.error(f"**Did Not Survive** (probability: {prob:.1%})")