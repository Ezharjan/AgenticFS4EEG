"""
evaluate.py — Evaluation module for all models.

Loads results from results/ directory, computes and prints a summary table,
and saves evaluation_summary.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def load_all_results():
    """Load results from all model JSON files."""
    models = []

    # Load baselines
    baseline_names = ["RandomForest", "SVM_RBF", "GradientBoosting", "Top39_MI_Filter"]
    for name in baseline_names:
        path = os.path.join(RESULTS_DIR, f"baseline_{name}.json")
        if os.path.exists(path):
            with open(path, "r") as f:
                models.append(json.load(f))

    # Load agent method
    agent_path = os.path.join(RESULTS_DIR, "agent_method.json")
    if os.path.exists(agent_path):
        with open(agent_path, "r") as f:
            models.append(json.load(f))

    return models


def evaluate():
    """Compute and display evaluation summary."""
    print("=" * 70)
    print("EVALUATION SUMMARY — Epileptic Seizure Detection (Binary)")
    print("=" * 70)

    models = load_all_results()
    if not models:
        print("ERROR: No results found in results/ directory.")
        print("Run the pipeline first: python main.py")
        sys.exit(1)

    # Build summary table
    rows = []
    for m in models:
        row = {
            "Model": m["model"],
            "Accuracy": m["accuracy"],
            "F1": m["f1"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "ROC_AUC": m.get("roc_auc", None),
        }

        # Add extra info for agent method and top-39 MI filter
        if m["model"] == "LLM_FeatureSelector":
            row["N_Features"] = m.get("n_features_selected", 178)
            row["Best_Iteration"] = m.get("best_iteration", None)
        elif m["model"] == "Top39_MI_Filter":
            row["N_Features"] = m.get("n_features_selected", 39)
            row["Best_Iteration"] = None
        else:
            row["N_Features"] = 178  # All features
            row["Best_Iteration"] = None

        if "train_time_sec" in m:
            row["Train_Time_Sec"] = m["train_time_sec"]
        else:
            row["Train_Time_Sec"] = None

        rows.append(row)

    df = pd.DataFrame(rows)

    # Print formatted table
    print("\n" + df.to_string(index=False, float_format="%.4f"))
    print()

    # Print confusion matrices
    print("\nConfusion Matrices:")
    print("-" * 40)
    for m in models:
        cm = np.array(m["confusion_matrix"])
        print(f"\n{m['model']}:")
        print(f"  TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
        print(f"  FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")

    # Save summary CSV
    csv_path = os.path.join(RESULTS_DIR, "evaluation_summary.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\n[Evaluate] Summary saved to {csv_path}")

    # Also print comparison insights
    print("\n" + "=" * 70)
    print("KEY FINDINGS:")
    print("=" * 70)

    best_model = df.loc[df["F1"].idxmax()]
    print(f"  Best F1 Score: {best_model['Model']} ({best_model['F1']:.4f})")

    best_acc = df.loc[df["Accuracy"].idxmax()]
    print(f"  Best Accuracy: {best_acc['Model']} ({best_acc['Accuracy']:.4f})")

    if "LLM_FeatureSelector" in df["Model"].values:
        agent_row = df[df["Model"] == "LLM_FeatureSelector"].iloc[0]
        rf_row = df[df["Model"] == "RandomForest"].iloc[0] if "RandomForest" in df["Model"].values else None
        if rf_row is not None:
            f1_diff = agent_row["F1"] - rf_row["F1"]
            n_feat = agent_row["N_Features"]
            print(f"  Agent vs RF: F1 diff = {f1_diff:+.4f} using {n_feat:.0f} features (vs 178)")

    # Compute feature overlap between LLM agent and Top-39 MI Filter
    agent_path = os.path.join(RESULTS_DIR, "agent_method.json")
    top39_path = os.path.join(RESULTS_DIR, "baseline_Top39_MI_Filter.json")
    if os.path.exists(agent_path) and os.path.exists(top39_path):
        with open(agent_path, "r") as f:
            agent_data = json.load(f)
        with open(top39_path, "r") as f:
            top39_data = json.load(f)
        agent_feats = set(agent_data.get("selected_features", []))
        top39_feats = set(top39_data.get("selected_features", []))
        if agent_feats and top39_feats:
            overlap = agent_feats & top39_feats
            overlap_pct = len(overlap) / 39 * 100
            print(f"\n  Feature Overlap (LLM Agent ∩ Top-39 MI): {len(overlap)}/39 = {overlap_pct:.1f}%")
            print(f"  Overlapping features: {sorted(overlap, key=lambda x: int(x[1:]))}")
            only_agent = agent_feats - top39_feats
            only_mi = top39_feats - agent_feats
            if only_agent:
                print(f"  Only in LLM Agent: {sorted(only_agent, key=lambda x: int(x[1:]))}")
            if only_mi:
                print(f"  Only in Top-39 MI: {sorted(only_mi, key=lambda x: int(x[1:]))}")
            
            # Save overlap info
            overlap_info = {
                "overlap_count": len(overlap),
                "overlap_percentage": overlap_pct,
                "overlapping_features": sorted(list(overlap), key=lambda x: int(x[1:])),
                "only_in_agent": sorted(list(only_agent), key=lambda x: int(x[1:])),
                "only_in_top39mi": sorted(list(only_mi), key=lambda x: int(x[1:])),
            }
            with open(os.path.join(RESULTS_DIR, "feature_overlap.json"), "w") as f:
                json.dump(overlap_info, f, indent=2)

    return df


if __name__ == "__main__":
    evaluate()
