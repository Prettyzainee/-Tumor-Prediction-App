import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

# =============================
# Load Dataset
# =============================
# Change this path to your actual dataset
df = pd.read_csv("tumor_data.csv")

# =============================
# Select 8 Features
# =============================
feature_columns = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean"
]

X = df[feature_columns]
y = df["diagnosis"].map({"B": 0, "M": 1})  # Encode: Benign=0, Malignant=1

# =============================
# Train-Test Split
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# Train Random Forest Model
# =============================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)
model.fit(X_train, y_train)

# =============================
# Evaluate Model
# =============================
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =============================
# Save Model
# =============================
joblib.dump(model, "random_forest_tumor_model.joblib")
print("✅ Model saved as random_forest_tumor_model.joblib")
