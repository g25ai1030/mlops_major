from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import numpy as np

# Load dataset
print("Loading Olivetti Faces dataset...")
data = fetch_olivetti_faces(shuffle=True, random_state=42)
X = data.data
y = data.target

# Same split as train.py - MUST match exactly
print("Splitting dataset: 70% train, 30% test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Load saved model
print("Loading saved model from savedmodel.pth...")
model = joblib.load("savedmodel.pth")
print("Model loaded successfully!")

# Make predictions
print("Making predictions on test set...")
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'='*50}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Correctly classified: {sum(y_test == y_pred)}/{len(y_test)}")
print(f"{'='*50}\n")

# Detailed report
print("Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=[f"Person_{i}" for i in range(40)]
))