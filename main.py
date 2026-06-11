import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# Load Dataset
# =========================

df = pd.read_csv("mental_health.csv")

print("Dataset Shape:", df.shape)

# =========================
# Features and Target
# =========================

X = df[
    [
        "SleepHours",
        "ExerciseHours",
        "SocialInteraction",
        "OverthinkingLevel",
        "PhoneAddiction"
    ]
]

y = df["Risk"]

# =========================
# Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# =========================
# Logistic Regression
# =========================

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)

print("\n===== Logistic Regression =====")
print("Accuracy:", lr_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, lr_predictions))

# =========================
# Random Forest
# =========================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("\n===== Random Forest =====")
print("Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

# =========================
# Confusion Matrix
# =========================

cm = confusion_matrix(y_test, rf_predictions)

print("\nConfusion Matrix:")
print(cm)

# =========================
# Save Model
# =========================

joblib.dump(
    rf_model,
    "trained_model.pkl"
)

print("\nModel Saved Successfully!")

# =========================
# New User Prediction
# =========================

new_person = [[
    3,   # SleepHours
    0,   # ExerciseHours
    1,   # SocialInteraction
    10,  # OverthinkingLevel
    10   # PhoneAddiction
]]

prediction = rf_model.predict(new_person)

print("\nPredicted Mental Health Risk:")
print(prediction[0])