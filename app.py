import streamlit as st
import pickle
import numpy as np

with open('trained_model.sav', 'rb') as f:
    model = pickle.load(f)

st.title("Spam Email Classifier")

st.write("Enter feature values to predict whether the email is **Spam (1)** or **Not Spam (0)**.")

free = st.number_input("Word Frequency - Free", min_value=0.0, max_value=100.0, value=0.0)
money = st.number_input("Word Frequency - Money", min_value=0.0, max_value=100.0, value=0.0)
offer = st.number_input("Word Frequency - Offer", min_value=0.0, max_value=100.0, value=0.0)
length = st.number_input("Email Length", min_value=0, max_value=5000, value=100)

features = np.array([[free, money, offer, length]])

if st.button("Predict"):
    prediction = model.predict(features)
    result = "Spam" if prediction[0] == 1 else "Not Spam"
    st.success(f"Prediction: {result}")
