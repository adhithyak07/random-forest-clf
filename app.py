import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

current_dir = os.path.dirname(__file__)

model = joblib.load(
    os.path.join(
        current_dir,
        "models",
        "random_forest_classifier.pkl"
    )
)

scaler = joblib.load(
    os.path.join(
        current_dir,
        "models",
        "scaler.pkl"
    )
)

label_encoder = joblib.load(
    os.path.join(
        current_dir,
        "models",
        "label_encoder.pkl"
    )
)

feature_names = joblib.load(
    os.path.join(
        current_dir,
        "models",
        "feature_names.pkl"
    )
)

data_path = os.path.join(
    current_dir,
    "data",
    "heart.csv"
)

df = pd.read_csv(data_path)

st.set_page_config(
    page_title="Random Forest Classifier",
    layout="wide"
)

st.title("Heart Disease Prediction using Random Forest Classifier")

st.subheader("Dataset")

st.dataframe(df.head())

X = df.drop("target", axis=1)

y = df["target"]

y_encoded = label_encoder.transform(y)

X_scaled = scaler.transform(X)

predictions = model.predict(X_scaled)

accuracy = accuracy_score(
    y_encoded,
    predictions
)

st.subheader("Model Evaluation")

st.success(
    f"Accuracy: {accuracy:.2f}"
)

cm = confusion_matrix(
    y_encoded,
    predictions
)

st.subheader("Confusion Matrix")

fig1, ax1 = plt.subplots(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax1
)

ax1.set_title("Confusion Matrix")

st.pyplot(fig1)

st.subheader("Classification Report")

report = classification_report(
    y_encoded,
    predictions,
    output_dict=True
)

st.dataframe(
    pd.DataFrame(report).transpose()
)

st.subheader("Feature Distribution")

selected_feature = st.selectbox(
    "Select Feature",
    feature_names
)

fig2, ax2 = plt.subplots(figsize=(6,4))

sns.histplot(
    df[selected_feature],
    kde=True,
    ax=ax2
)

ax2.set_title(
    f"Distribution of {selected_feature}"
)

st.pyplot(fig2)

st.subheader("Manual Prediction")

age = st.number_input(
    "Age",
    value=50
)

sex = st.number_input(
    "Sex",
    value=1
)

cp = st.number_input(
    "Chest Pain Type",
    value=0
)

trestbps = st.number_input(
    "Resting Blood Pressure",
    value=120
)

chol = st.number_input(
    "Cholesterol",
    value=200
)

fbs = st.number_input(
    "Fasting Blood Sugar",
    value=0
)

restecg = st.number_input(
    "Rest ECG",
    value=1
)

thalach = st.number_input(
    "Maximum Heart Rate",
    value=150
)

exang = st.number_input(
    "Exercise Induced Angina",
    value=0
)

oldpeak = st.number_input(
    "Oldpeak",
    value=1.0
)

slope = st.number_input(
    "Slope",
    value=1
)

ca = st.number_input(
    "CA",
    value=0
)

thal = st.number_input(
    "Thal",
    value=2
)

if st.button("Predict"):

    input_df = pd.DataFrame({
        "age":[age],
        "sex":[sex],
        "cp":[cp],
        "trestbps":[trestbps],
        "chol":[chol],
        "fbs":[fbs],
        "restecg":[restecg],
        "thalach":[thalach],
        "exang":[exang],
        "oldpeak":[oldpeak],
        "slope":[slope],
        "ca":[ca],
        "thal":[thal]
    })

    input_scaled = scaler.transform(
        input_df
    )

    prediction = model.predict(
        input_scaled
    )[0]

    predicted_class = label_encoder.inverse_transform(
        [prediction]
    )[0]

    probability = np.max(
        model.predict_proba(
            input_scaled
        )
    )

    st.success(
        f"Predicted Class: {predicted_class}"
    )

    st.info(
        f"Confidence: {probability:.2f}"
    )