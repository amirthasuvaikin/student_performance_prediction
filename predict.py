import pickle
import pandas as pd

# Load trained model
with open("student_model.pkl", "rb") as file:
    model = pickle.load(file)

print("STUDENT PERFORMANCE PREDICTION")
print("--------------------------------")

study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))
previous_marks = float(input("Enter Previous Marks: "))
assignment_marks = float(input("Enter Assignment Marks: "))
sleep_hours = float(input("Enter Sleep Hours: "))

# Prepare student data
student = pd.DataFrame([{
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_marks": previous_marks,
    "assignment_marks": assignment_marks,
    "sleep_hours": sleep_hours
}])

# Predict marks
prediction = model.predict(student)

print("--------------------------------")
print("Predicted Student Marks:", round(prediction[0], 2))