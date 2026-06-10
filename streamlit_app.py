import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

st.set_page_config(
    page_title="Student Habits Dashboard",
    page_icon="🎓",
    layout="centered"
)

st.sidebar.title("Student Performance App 🎓")
page = st.sidebar.selectbox(
    "Select Page",
    ["Introduction 📘", "Visualization 📊", "Prediction 🤖"]
)

df = pd.read_csv("student_habits_performance.csv")

if page == "Introduction 📘":

    st.image("student.jpg", use_container_width=True)
    st.title("🎓 Student Habits and Academic Performance")
    st.write("This app explores how student lifestyle habits relate to academic performance.")

    st.subheader("Business / Society Problem")
    st.write(
        "Students often balance studying, sleep, exercise, social media, and other daily habits. "
        "This project uses data to understand which habits are related to exam scores and builds "
        "a linear regression model to predict academic performance."
    )

    st.subheader("Dataset Preview")
    rows = st.slider("Select number of rows to display", 5, 20, 5)
    st.dataframe(df.head(rows))

    st.subheader("Dataset Information")
    st.write(f"Rows: {df.shape[0]}")
    st.write(f"Columns: {df.shape[1]}")

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    st.write(missing)

    if missing.sum() == 0:
        st.success("No missing values found.")
    else:
        st.warning("This dataset has missing values.")

    if st.button("Show Summary Statistics"):
        st.dataframe(df.describe())


elif page == "Visualization 📊":
    st.title("📊 Data Visualization")

    st.subheader("Study Hours vs Exam Score")
    fig1, ax1 = plt.subplots()
    ax1.scatter(df["study_hours_per_day"], df["exam_score"], alpha=0.5)
    ax1.set_xlabel("Study Hours Per Day")
    ax1.set_ylabel("Exam Score")
    ax1.set_title("Study Hours vs Exam Score")
    st.pyplot(fig1)

    st.write("Insight: Students who study more hours per day tend to have higher exam scores.")

    st.subheader("Attendance vs Exam Score")
    fig2, ax2 = plt.subplots()
    ax2.scatter(df["attendance_percentage"], df["exam_score"], alpha=0.5)
    ax2.set_xlabel("Attendance Percentage")
    ax2.set_ylabel("Exam Score")
    ax2.set_title("Attendance vs Exam Score")
    st.pyplot(fig2)

    st.write("Insight: Higher attendance is generally connected with stronger academic performance.")

    st.subheader("Social Media Hours vs Exam Score")
    fig3, ax3 = plt.subplots()
    ax3.scatter(df["social_media_hours"], df["exam_score"], alpha=0.5)
    ax3.set_xlabel("Social Media Hours")
    ax3.set_ylabel("Exam Score")
    ax3.set_title("Social Media Hours vs Exam Score")
    st.pyplot(fig3)

    st.write("Insight: More social media time may be related to lower academic performance.")

    st.subheader("Correlation Matrix")
    numeric_df = df.select_dtypes(include=np.number)

    fig_corr, ax_corr = plt.subplots(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax_corr)
    st.pyplot(fig_corr)


elif page == "Prediction 🤖":
    st.title("🤖 Prediction with Linear Regression")
    st.write("This model predicts a student's exam score based on daily habits.")

    df_model = df.copy()

    # Drop ID column because it is not useful for prediction
    df_model = df_model.drop(columns=["student_id"])

    # Convert categorical variables into numbers
    df_model = pd.get_dummies(df_model, drop_first=True)

    target = "exam_score"

    X = df_model.drop(columns=[target])
    y = df_model[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = metrics.mean_absolute_error(y_test, predictions)
    mse = metrics.mean_squared_error(y_test, predictions)
    r2 = metrics.r2_score(y_test, predictions)

    st.subheader("Model Evaluation")
    st.write(f"Mean Absolute Error (MAE): {mae:.2f}")
    st.write(f"Mean Squared Error (MSE): {mse:.2f}")
    st.write(f"R² Score: {r2:.3f}")

    st.success(f"On average, the model prediction is off by about {mae:.2f} exam score points.")

    st.subheader("Actual vs Predicted Exam Scores")
    fig4, ax4 = plt.subplots()
    ax4.scatter(y_test, predictions, alpha=0.5)
    ax4.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "--")
    ax4.set_xlabel("Actual Exam Score")
    ax4.set_ylabel("Predicted Exam Score")
    ax4.set_title("Actual vs Predicted Exam Score")
    st.pyplot(fig4)

    st.subheader("Try Your Own Prediction")

    study_hours = st.slider("Study Hours Per Day", 0.0, 10.0, 3.5)
    social_media = st.slider("Social Media Hours", 0.0, 8.0, 2.5)
    netflix = st.slider("Netflix Hours", 0.0, 6.0, 1.8)
    attendance = st.slider("Attendance Percentage", 50.0, 100.0, 85.0)
    sleep = st.slider("Sleep Hours", 3.0, 10.0, 7.0)
    exercise = st.slider("Exercise Frequency", 0.0, 7.0, 3.0)
    mental_health = st.slider("Mental Health Rating", 1.0, 10.0, 7.0)

    input_data = pd.DataFrame({
        "age": [20],
        "study_hours_per_day": [study_hours],
        "social_media_hours": [social_media],
        "netflix_hours": [netflix],
        "attendance_percentage": [attendance],
        "sleep_hours": [sleep],
        "exercise_frequency": [exercise],
        "mental_health_rating": [mental_health]
    })

    # Add missing dummy columns so input matches training columns
    for col in X.columns:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[X.columns]

    if st.button("Predict Exam Score"):
        predicted_score = model.predict(input_data)[0]
        st.success(f"Predicted Exam Score: {predicted_score:.2f}")
