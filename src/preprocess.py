"""
preprocess.py — Data loading and preprocessing for Epileptic Seizure Recognition.

Loads the CSV dataset, converts the 5-class label to binary (seizure=1 vs rest=0),
performs standard scaling, and saves train/test splits to results/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(
    os.path.dirname(BASE_DIR), "data", "EEG", "EpilepticSeizure",
    "Epileptic Seizure Recognition.csv"
)
RESULTS_DIR = os.path.join(BASE_DIR, "results")

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_and_preprocess():
    """Load raw CSV, convert to binary classification, scale, and split."""
    print("[Preprocess] Loading dataset from:", DATA_PATH)
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"[Preprocess] Raw shape: {df.shape}")

    # Drop the unnamed index column
    if "Unnamed" in df.columns[0]:
        df = df.drop(columns=[df.columns[0]])

    # Features and labels
    X = df.iloc[:, :-1].values.astype(np.float64)
    y_multi = df.iloc[:, -1].values.astype(int)

    # Binary: class 1 = seizure (1), classes 2-5 = non-seizure (0)
    y_binary = (y_multi == 1).astype(int)

    print(f"[Preprocess] Feature matrix shape: {X.shape}")
    print(f"[Preprocess] Class distribution (binary): seizure={y_binary.sum()}, "
          f"non-seizure={len(y_binary) - y_binary.sum()}")

    # Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_binary
    )

    # Standard scaling (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"[Preprocess] Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")

    # Save to results/
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(os.path.join(RESULTS_DIR, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(RESULTS_DIR, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(RESULTS_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(RESULTS_DIR, "y_test.npy"), y_test)

    # Also save the multi-class labels for potential analysis
    np.save(os.path.join(RESULTS_DIR, "y_multi_train.npy"),
            y_multi[: len(y_train)]  # not used but kept for reference
            )

    # Save feature names
    feature_names = [f"X{i+1}" for i in range(X.shape[1])]
    with open(os.path.join(RESULTS_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f)

    # Save preprocessing metadata
    meta = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_train": int(X_train_scaled.shape[0]),
        "n_test": int(X_test_scaled.shape[0]),
        "seizure_count": int(y_binary.sum()),
        "non_seizure_count": int(len(y_binary) - y_binary.sum()),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
    with open(os.path.join(RESULTS_DIR, "preprocess_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("[Preprocess] Data saved to results/")
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names


def load_preprocessed():
    """Load already-preprocessed data from results/."""
    X_train = np.load(os.path.join(RESULTS_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(RESULTS_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(RESULTS_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(RESULTS_DIR, "y_test.npy"))
    with open(os.path.join(RESULTS_DIR, "feature_names.json"), "r") as f:
        feature_names = json.load(f)
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    load_and_preprocess()
