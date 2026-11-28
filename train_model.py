import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

# Load Dataset
data = pd.read_csv("student_data.csv")

# Input and Output
X = data.drop("final_marks", axis=1)
y = data["final_marks"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Model Evaluation
print("Model Training Completed!")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Save Model
with open("student_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")