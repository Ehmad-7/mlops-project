#!/usr/bin/env python3
"""Preprocess the Titanic dataset.

Saves processed train/test splits to data/processed/.
"""
from __future__ import annotations

import os
import sys
from typing import List

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def main() -> None:
    try:
        df = pd.read_csv("data/titanic.csv")
    except FileNotFoundError:
        print("Error: data/titanic.csv not found. Please ensure the dataset exists.")
        sys.exit(1)

    # Handle missing values
    if "Age" in df.columns:
        df["Age"] = df["Age"].fillna(df["Age"].median())

    if "Embarked" in df.columns:
        try:
            mode = df["Embarked"].mode().iloc[0]
        except Exception:
            mode = "S"
        df["Embarked"] = df["Embarked"].fillna(mode)

    if "Cabin" in df.columns:
        df = df.drop(columns=["Cabin"])

    if "Survived" not in df.columns:
        print("Error: 'Survived' column not found in the dataset.")
        sys.exit(1)

    # Split features and target
    X = df.drop(columns=["Survived"]).copy()
    y = df["Survived"].copy()

    # One-hot encode categorical columns
    categorical_cols: List[str] = [c for c in ["Sex", "Embarked"] if c in X.columns]
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Keep only numeric columns (drop high-cardinality strings like Name, Ticket, PassengerId)
    X = X.select_dtypes(include=[np.number])

    # Train/test split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except Exception:
        # fallback without stratify if stratify fails (e.g., single class)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    # Ensure output directory exists
    out_dir = os.path.join("data", "processed")
    ensure_dir(out_dir)

    # Save processed splits
    X_train.to_csv(os.path.join(out_dir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(out_dir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(out_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(out_dir, "y_test.csv"), index=False)

    print("Preprocessing completed successfully")


if __name__ == "__main__":
    main()
