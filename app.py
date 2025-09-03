import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder,LabelEncoder,StandardScaler
import streamlit as st
import pickle

### Load the model
model=tf.keras.models.load_model("Regression_Model.h5",compile=False)

### Load the encoders 

with open(r"pickle_files\label_gender.pkl","rb") as file:
    label_gender=pickle.load(file)

with open(r"pickle_files\column_tranformer.pkl","rb") as file:
    preprocessor=pickle.load(file)


### Streamlit App

Geography=st.selectbox("Geography",preprocessor.named_transformers_["encoder"].categories_[0])
Credit_Score=st.number_input("Credit Score")
Gender = st.selectbox("Gender", label_gender.classes_)
Age=st.slider("Age",18,99)
Tenure=st.slider("Tenure",1,20)
Balance=st.number_input("Balance")
NumOfProducts=st.slider("Num of Prodcuts",1,10)
HasCrCard=st.selectbox("Has Credit Card",[0,1])
IsActiveMember=st.selectbox("Is Active Member",[0,1])
Exited=st.selectbox("Exited",[0,1])

### Prepare the input data
input_data=pd.DataFrame({
    "Geography":[Geography],
    "CreditScore":[Credit_Score],
    "Gender":[Gender],
    "Age":[Age],
    "Tenure":[Tenure],
    "Balance":[Balance],
    "NumOfProducts":[NumOfProducts],
    "HasCrCard":[HasCrCard],
    "IsActiveMember":[IsActiveMember],
    "Exited":[Exited],
})

### Encoding and Preprocessing
input_data["Gender"]=label_gender.transform(input_data["Gender"])
input_data_transformed=preprocessor.transform(input_data)

### Predict Churn
prediction=model.predict(input_data_transformed)
prediction_salary=prediction[0][0]

st.write(f"Predicted Estimated Salary: ${prediction_salary:.2f}")

