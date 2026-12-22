import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
print("Loading SIGNBRIDGE AI dataset...")

df = pd.read_csv("hand_sign_data.csv")

# 2. Check dataset
if "label" not in df.columns:
    raise ValueError("Label column is missing!")

if df.isnull().values.any():
    raise ValueError("Dataset contains missing values!")

X = df.drop("label", axis=1)
y = df["label"]

if X.shape[1] != 63:
    raise ValueError(
        f"Expected 63 landmark features, found {X.shape[1]}"
    )

if y.nunique() != 26:
    raise ValueError("Expected all 26 alphabet labels!")

print("Total samples:", len(df))
print("Total features:", X.shape[1])
print("Unique letters:", y.nunique())

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Create machine learning model
print("\nTraining SIGNBRIDGE AI model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== RESULTS ==========")
print("Model accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 7. Save trained model
joblib.dump(model, "signbridge_model.pkl")

print("\nModel saved successfully!")
print("File: signbridge_model.pkl")
print("=============================")