import streamlit as st
import pickle 
import pandas as pd
import numpy as np

model = pickle.load(open('model.pkl', 'rb'))
locations = pickle.load(open('location.pkl', 'rb'))

st.title("Bengaluru House Price Prediction")
st.write("This app predicts the price of a house in Bengaluru based on various features.")

option = st.selectbox(
    "Where is the house located",
    locations,
)

st.write("You selected:", option)

total_sqft = st.number_input("total size in square feet", min_value = 300, max_value = 30000)
st.write("The current number is ", total_sqft)

bath= st.number_input("total bathrooms", min_value = 1, max_value = 16)
st.write("The current number is ", bath)

BHK = st.number_input("BHK", min_value = 1, max_value = 16)
st.write("The current number is ", BHK)

data = {
    'location': option,
    'total_sqft': total_sqft,
    'bath': bath,
    'BHK': BHK
}

model_input = pd.DataFrame(data, index=[0])

y_pred = model.predict(model_input)

st.write("Predicted price of the house is: ", np.round(y_pred[0], 2), " lakhs")
st.write("Note: The price is an estimate based on the model and may vary in real life.")

