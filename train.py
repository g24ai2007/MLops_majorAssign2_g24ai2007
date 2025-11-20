# train.py
"""
Train a DecisionTreeClassifier on the Olivetti faces dataset and save it as 'savedmodel.pth'.
Uses a fixed random_state so train/test split is reproducible.
"""
import joblib
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import os

MODEL_FILENAME = "savedmodel.pth"
RANDOM_STATE = 42
TEST_SIZE = 0.30  # 70% train, 30% test

def main():
    print("Loading Olivetti faces dataset...")
    data = fetch_olivetti_faces(shuffle=True, random_state=RANDOM_STATE)
    X = data.data  # shape (400, 4096)
    y = data.target

    print(f"Dataset loaded: X.shape={X.shape}, y.shape={y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train/test split: X_train={X_train.shape}, X_test={X_test.shape}")

    clf = DecisionTreeClassifier(random_state=RANDOM_STATE)
    print("Training DecisionTreeClassifier...")
    clf.fit(X_train, y_train)

    print("Evaluating on test set...")
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc:.4f}")

    print(f"Saving model to {MODEL_FILENAME} ...")
    joblib.dump(clf, MODEL_FILENAME)
    # Optionally save metadata (image shape) so Flask app knows how to preprocess
    meta = {"image_shape": (64, 64), "rstate": RANDOM_STATE}
    joblib.dump(meta, "savedmodel_meta.pth")
    print("Model and metadata saved.")

if __name__ == "__main__":
    main()
