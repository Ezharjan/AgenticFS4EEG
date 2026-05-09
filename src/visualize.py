"""
visualize.py — Generate all figures for the paper.

Generates and saves:
  1. Performance comparison bar chart (accuracy, F1, AUC)
  2. Confusion matrices for all models
  3. Agent iteration performance plot (showing the agentic method's behavior)
  4. Feature importance comparison plot
  5. ROC curves for all models
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")


def _load_results():
    """Load all model results."""
    models = {}
    for fname in os.listdir(RESULTS_DIR):
        if fname.startswith("baseline_") and fname.endswith(".json"):
            with open(os.path.join(RESULTS_DIR, fname), "r") as f:
                data = json.load(f)
                models[data["model"]] = data
        elif fname == "agent_method.json":
            with open(os.path.join(RESULTS_DIR, fname), "r") as f:
                data = json.load(f)
                models[data["model"]] = data
    return models


def plot_performance_comparison(models):
    """Bar chart comparing accuracy, F1, and ROC AUC across models."""
    print("[Visualize] Generating performance comparison bar chart...")
    names = list(models.keys())
    accuracy = [models[n]["accuracy"] for n in names]
    f1 = [models[n]["f1"] for n in names]
    roc_auc = [models[n].get("roc_auc", 0) for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width, accuracy, width, label="Accuracy", color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x, f1, width, label="F1 Score", color="#4CAF50", alpha=0.85)
    bars3 = ax.bar(x + width, roc_auc, width, label="ROC AUC", color="#FF9800", alpha=0.85)

    # ax.set_xlabel("Model", fontsize=14)
    ax.set_xlabel("", fontsize=14)
    ax.set_ylabel("Score", fontsize=14)
    ax.set_title("Model Performance Comparison — Seizure Detection", fontsize=19, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0.5, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "performance_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrices(models):
    """Plot confusion matrices for all models in a grid."""
    print("[Visualize] Generating confusion matrices...")
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, models.items()):
        cm = np.array(data["confusion_matrix"])
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name.replace("_", " "), fontsize=15, fontweight="bold")

        # Add text annotations
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black",
                       fontsize=14)

        ax.set_xlabel("Predicted", fontsize=14)
        ax.set_ylabel("True", fontsize=14)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-seizure", "Seizure"], fontsize=14)
        ax.set_yticklabels(["Non-seizure", "Seizure"], fontsize=14)

    plt.suptitle("Confusion Matrices", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"  Saved: {path}")


def plot_agent_iterations():
    """Plot the agent's performance across iterations."""
    print("[Visualize] Generating agent iteration plot...")
    agent_path = os.path.join(RESULTS_DIR, "agent_method.json")
    if not os.path.exists(agent_path):
        print("  SKIP: agent_method.json not found.")
        return

    with open(agent_path, "r") as f:
        agent_data = json.load(f)

    logs = agent_data.get("iteration_log", [])
    if not logs:
        print("  SKIP: No iteration log found.")
        return

    iterations = [l["iteration"] for l in logs]
    accs = [l["accuracy"] for l in logs]
    f1s = [l["f1"] for l in logs]
    aucs = [l["roc_auc"] for l in logs]
    n_feats = [l["n_features"] for l in logs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Performance over iterations
    ax1.plot(iterations, accs, "o-", label="Accuracy", color="#2196F3", linewidth=2, markersize=8)
    ax1.plot(iterations, f1s, "s-", label="F1 Score", color="#4CAF50", linewidth=2, markersize=8)
    ax1.plot(iterations, aucs, "^-", label="ROC AUC", color="#FF9800", linewidth=2, markersize=8)

    # Mark best iteration
    best_iter = agent_data["best_iteration"]
    ax1.axvline(x=best_iter, color="red", linestyle="--", alpha=0.5, label=f"Best (iter {best_iter})")

    ax1.set_xlabel("Iteration", fontsize=17)
    ax1.set_ylabel("Score", fontsize=17)
    ax1.set_title("Agent Performance Across Iterations", fontsize=19, fontweight="bold")
    ax1.legend(fontsize=14)
    ax1.grid(alpha=0.3)
    ax1.set_xticks(iterations)

    # Number of features selected per iteration
    ax2.bar(iterations, n_feats, color="#9C27B0", alpha=0.7, edgecolor="black")
    for i, (it, nf) in enumerate(zip(iterations, n_feats)):
        ax2.text(it, nf + 0.5, str(nf), ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax2.set_xlabel("Iteration", fontsize=17)
    ax2.set_ylabel("Number of Features Selected", fontsize=17)
    ax2.set_title("Feature Subset Size per Iteration", fontsize=19, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_xticks(iterations)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "agent_iterations.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"  Saved: {path}")



def plot_feature_importance():
    """Plot feature importance from Random Forest and agent's selected features."""
    print("[Visualize] Generating feature importance plot...")
    imp_path = os.path.join(RESULTS_DIR, "rf_feature_importances.npy")
    if not os.path.exists(imp_path):
        print("  SKIP: rf_feature_importances.npy not found.")
        return

    importances = np.load(imp_path)
    n_features = len(importances)
    feature_names = [f"X{i+1}" for i in range(n_features)]

    # Sort by importance
    sorted_idx = np.argsort(importances)[::-1]
    top_k = 30

    fig, ax = plt.subplots(figsize=(12, 6))
    top_indices = sorted_idx[:top_k]
    top_names = [feature_names[i] for i in top_indices]
    top_imps = importances[top_indices]

    # Color agent-selected features differently
    agent_path = os.path.join(RESULTS_DIR, "agent_method.json")
    agent_features = set()
    if os.path.exists(agent_path):
        with open(agent_path, "r") as f:
            agent_data = json.load(f)
            agent_features = set(agent_data.get("selected_features", []))

    colors = ["#4CAF50" if name in agent_features else "#2196F3" for name in top_names]

    bars = ax.bar(range(top_k), top_imps, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(top_k))
    ax.set_xticklabels(top_names, rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Feature", fontsize=19)
    ax.set_ylabel("Importance", fontsize=19)
    ax.set_title(f"Top {top_k} Features by Random Forest Importance", fontsize=24, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4CAF50", label="Selected by Agent"),
        Patch(facecolor="#2196F3", label="Not Selected by Agent"),
    ]
    ax.legend(handles=legend_elements, fontsize=19)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"  Saved: {path}")


def plot_roc_curves():
    """Plot ROC curves for all models."""
    print("[Visualize] Generating ROC curves...")
    y_test = np.load(os.path.join(RESULTS_DIR, "y_test.npy"))

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
    model_names = []

    # For baselines, we need to regenerate predictions (or store probabilities)
    # Since we saved results as JSON with metrics, we'll load them and plot with available data
    models = _load_results()
    for i, (name, data) in enumerate(models.items()):
        roc_auc_val = data.get("roc_auc", None)
        if roc_auc_val is not None:
            cm = np.array(data["confusion_matrix"])
            # Reconstruct approximate ROC using confusion matrix points
            tp = cm[1, 1]
            fn = cm[1, 0]
            tn = cm[0, 0]
            fp = cm[0, 1]
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

            # Plot a point and a line to (0,0) and (1,1)
            # For agent method and Top-39 MI filter, we have actual probabilities saved
            if name == "LLM_FeatureSelector":
                prob_path = os.path.join(RESULTS_DIR, "agent_y_prob.npy")
                if os.path.exists(prob_path):
                    y_prob = np.load(prob_path)
                    fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
                    ax.plot(fpr_arr, tpr_arr, color=colors[i % len(colors)],
                           linewidth=2, label=f"{name} (AUC={roc_auc_val:.4f})")
                    model_names.append(name)
                    continue

            if name == "Top39_MI_Filter":
                prob_path = os.path.join(RESULTS_DIR, "top39mi_y_prob.npy")
                if os.path.exists(prob_path):
                    y_prob = np.load(prob_path)
                    fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
                    ax.plot(fpr_arr, tpr_arr, color=colors[i % len(colors)],
                           linewidth=2, label=f"{name} (AUC={roc_auc_val:.4f})")
                    model_names.append(name)
                    continue

            # For baselines, approximate ROC with 3 points (convex hull)
            ax.plot([0, fpr, 1], [0, tpr, 1], color=colors[i % len(colors)],
                   linewidth=2, marker="o", markersize=6,
                   label=f"{name} (AUC={roc_auc_val:.4f})")
            model_names.append(name)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=15)
    ax.set_ylabel("True Positive Rate", fontsize=15)
    ax.set_title("ROC Curves — Seizure Detection", fontsize=17, fontweight="bold")
    ax.legend(fontsize=17, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"  Saved: {path}")


def generate_all_figures():
    """Generate all figures."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    print("[Visualize] Generating all figures...")

    models = _load_results()
    if not models:
        print("ERROR: No results found. Run the pipeline first.")
        sys.exit(1)

    plot_performance_comparison(models)
    plot_confusion_matrices(models)
    plot_agent_iterations()
    plot_feature_importance()
    plot_roc_curves()

    print(f"\n[Visualize] All figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    generate_all_figures()
