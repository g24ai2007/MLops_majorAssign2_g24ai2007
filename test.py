# test.py
"""
Load savedmodel.pth then compute and print accuracy on the Olivetti faces test split.
Uses the same fixed random_state and split strategy as train.py.
"""
import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

MODEL_FILENAME = "savedmodel.pth"
RANDOM_STATE = 42
TEST_SIZE = 0.30

def main():
    print(f"Loading model from {MODEL_FILENAME} ...")
    clf = joblib.load(MODEL_FILENAME)

    print("Loading Olivetti faces dataset...")
    data = fetch_olivetti_faces(shuffle=True, random_state=RANDOM_STATE)
    X = data.data
    y = data.target

    print("Making the same train/test split (70/30)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("Predicting on test set...")
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy (loaded model): {acc:.4f}")

if __name__ == "__main__":
    main()
