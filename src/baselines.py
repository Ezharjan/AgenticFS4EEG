"""
baselines.py — Standard ML baseline models for binary seizure classification.

Implements three baselines:
  1. Random Forest
  2. Support Vector Machine (RBF kernel)
  3. Gradient Boosting

Each model is trained, predictions are saved, and metrics are computed.
"""

import os
import sys
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RANDOM_STATE = 42


def _save_results(name, y_test, y_pred, y_prob, train_time):
    """Save predictions and metrics for a single model."""
    results = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)) if y_prob is not None else None,
        "train_time_sec": float(train_time),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    path = os.path.join(RESULTS_DIR, f"baseline_{name}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  [{name}] Accuracy={results['accuracy']:.4f}  F1={results['f1']:.4f}  "
          f"AUC={results['roc_auc']:.4f}  Time={train_time:.2f}s")
    return results


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train a Random Forest classifier."""
    print("[Baselines] Training Random Forest...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    # Save feature importances
    importances = clf.feature_importances_
    np.save(os.path.join(RESULTS_DIR, "rf_feature_importances.npy"), importances)

    return _save_results("RandomForest", y_test, y_pred, y_prob, train_time)


def train_svm(X_train, X_test, y_train, y_test):
    """Train an SVM with RBF kernel."""
    print("[Baselines] Training SVM (RBF)...")
    clf = SVC(
        kernel="rbf", C=10.0, gamma="scale", probability=True,
        random_state=RANDOM_STATE
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    return _save_results("SVM_RBF", y_test, y_pred, y_prob, train_time)


def train_gradient_boosting(X_train, X_test, y_train, y_test):
    """Train a Gradient Boosting classifier."""
    print("[Baselines] Training Gradient Boosting...")
    clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        random_state=RANDOM_STATE
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    return _save_results("GradientBoosting", y_test, y_pred, y_prob, train_time)


def train_top39_mi_filter(X_train, X_test, y_train, y_test):
    """Train a Random Forest on the top 39 features by mutual information."""
    print("[Baselines] Computing mutual information for Top-39 MI Filter...")
    mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)
    top39_indices = np.argsort(mi)[::-1][:39]
    top39_names = [f"X{i+1}" for i in top39_indices]
    
    print(f"[Baselines] Top-39 MI features: {top39_names[:10]}...")
    
    X_tr = X_train[:, top39_indices]
    X_te = X_test[:, top39_indices]
    
    print("[Baselines] Training Random Forest on Top-39 MI features...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    t0 = time.time()
    clf.fit(X_tr, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    results = _save_results("Top39_MI_Filter", y_test, y_pred, y_prob, train_time)
    
    # Save additional metadata about which features were selected
    results["n_features_selected"] = 39
    results["selected_features"] = top39_names
    results["mi_scores"] = {f"X{i+1}": float(mi[i]) for i in top39_indices}
    
    path = os.path.join(RESULTS_DIR, "baseline_Top39_MI_Filter.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Also save the predictions for ROC curve
    np.save(os.path.join(RESULTS_DIR, "top39mi_y_pred.npy"), y_pred)
    np.save(os.path.join(RESULTS_DIR, "top39mi_y_prob.npy"), y_prob)
    
    return results


def run_baselines():
    """Run all baseline models."""
    print("[Baselines] Loading preprocessed data...")
    X_train = np.load(os.path.join(RESULTS_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(RESULTS_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(RESULTS_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(RESULTS_DIR, "y_test.npy"))

    results = []
    results.append(train_random_forest(X_train, X_test, y_train, y_test))
    results.append(train_svm(X_train, X_test, y_train, y_test))
    results.append(train_gradient_boosting(X_train, X_test, y_train, y_test))
    results.append(train_top39_mi_filter(X_train, X_test, y_train, y_test))

    # Save combined results
    with open(os.path.join(RESULTS_DIR, "baselines_all.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("[Baselines] All baselines completed.")
    return results


if __name__ == "__main__":
    run_baselines()
