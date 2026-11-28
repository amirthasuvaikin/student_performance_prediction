import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

with open("student_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("🎓 Student Performance Prediction")
st.write("### Machine Learning Based Prediction System")
st.info("Enter student details below to predict academic performance.")

st.subheader("Student Details")

study_hours = st.number_input("Study Hours per Day", 0.0, 24.0, 5.0)
attendance = st.number_input("Attendance (%)", 0.0, 100.0, 80.0)
previous_marks = st.number_input("Previous Marks", 0.0, 100.0, 70.0)
assignment_marks = st.number_input("Assignment Marks", 0.0, 100.0, 75.0)
sleep_hours = st.number_input("Sleep Hours", 0.0, 24.0, 7.0)

if st.button("Predict Student Performance"):
    input_data = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "assignment_marks": assignment_marks,
        "sleep_hours": sleep_hours
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed Successfully!")
    st.metric("Predicted Student Mark", f"{prediction:.2f}")

st.divider()
st.caption("Developed using Python, Pandas, Scikit-learn and Streamlit")