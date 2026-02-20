#!/usr/bin/env python3
"""Evaluate the trained model and save a classification report."""
from __future__ import annotations

import os
import sys

import joblib
import pandas as pd
from sklearn.metrics import classification_report


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"Error: required file not found: {path}")
        sys.exit(1)
    return pd.read_csv(path)


def main() -> None:
    model_path = os.path.join("models", "logistic_model.pkl")
    if not os.path.exists(model_path):
        print(f"Error: model not found at {model_path}. Please run training first.")
        sys.exit(1)

    model = joblib.load(model_path)

    X_test = load_csv(os.path.join("data", "processed", "X_test.csv"))
    y_test = load_csv(os.path.join("data", "processed", "y_test.csv"))

    if y_test.shape[1] == 1:
        y_test = y_test.iloc[:, 0]

    preds = model.predict(X_test)

    report = classification_report(y_test, preds)

    # Ensure results folder
    os.makedirs("results", exist_ok=True)
    report_path = os.path.join("results", "report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
