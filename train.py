from sklearn.datasets import fetch_olivetti_faces
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import joblib
import numpy as np

# Load dataset
print("Loading Olivetti Faces dataset...")
data = fetch_olivetti_faces(shuffle=True, random_state=42)
X = data.data
y = data.target

print(f"Dataset loaded: {X.shape[0]} images, {len(set(y))} people")

# Split 70% train, 30% test
print("Splitting dataset: 70% train, 30% test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Train model
print("Training DecisionTreeClassifier...")
model = DecisionTreeClassifier(
    random_state=42,
    max_depth=20,
    min_samples_split=2
)
model.fit(X_train, y_train)

# Check training accuracy
train_accuracy = model.score(X_train, y_train)
print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

# Save model
print("Saving model as savedmodel.pth...")
joblib.dump(model, "savedmodel.pth")
print("Model saved successfully!")
print(f"Training complete! Model trained on {len(X_train)} samples.")