#!/usr/bin/env python3
"""Train a logistic regression model on the processed Titanic data."""
from __future__ import annotations

import os
import sys

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"Error: required file not found: {path}")
        sys.exit(1)
    return pd.read_csv(path)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def main() -> None:
    base = os.path.join("data", "processed")
    X_train = load_csv(os.path.join(base, "X_train.csv"))
    X_test = load_csv(os.path.join(base, "X_test.csv"))
    y_train = load_csv(os.path.join(base, "y_train.csv"))
    y_test = load_csv(os.path.join(base, "y_test.csv"))

    # y may be saved as a DataFrame; convert to 1d array/Series
    if y_train.shape[1] == 1:
        y_train = y_train.iloc[:, 0]
    if y_test.shape[1] == 1:
        y_test = y_test.iloc[:, 0]

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    ensure_dir("models")
    model_path = os.path.join("models", "logistic_model.pkl")
    joblib.dump(model, model_path)

    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
