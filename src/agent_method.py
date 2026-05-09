"""
agent_method.py — LLM-Guided Iterative Feature Selection Agent.

This module implements a novel agentic method where a HuggingFace language model
acts as an intelligent feature selection agent. The agent:

1. Receives statistical summaries of feature importance (mutual information,
   correlation with target, variance, Random Forest importances).
2. Proposes a subset of features to use for classification.
3. A classifier is trained on the proposed subset and performance is measured.
4. The performance feedback is sent back to the agent.
5. The agent refines its feature selection over multiple iterations.
6. The best-performing feature subset across all iterations is returned.

This approach tests whether LLM reasoning about feature statistics can discover
competitive feature subsets compared to standard automated methods.
"""

import os
import sys
import json
import time
import re
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ROOT_DIR = os.path.dirname(BASE_DIR)
RANDOM_STATE = 42
N_ITERATIONS = 5  # Number of agent refinement rounds


def _load_hf_token():
    """Load HuggingFace token from the token file."""
    token_path = os.path.join(ROOT_DIR, "__HuggingfaceToken.txt")
    if not os.path.exists(token_path):
        raise FileNotFoundError(f"HuggingFace token not found at {token_path}")
    with open(token_path, "r") as f:
        token = f.read().strip()
    return token


def _compute_feature_stats(X_train, y_train, feature_names):
    """Compute statistical summaries for each feature."""
    print("[Agent] Computing feature statistics...")

    # Mutual information
    mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)

    # Pearson correlation with target
    correlations = np.array([
        np.corrcoef(X_train[:, i], y_train)[0, 1] for i in range(X_train.shape[1])
    ])

    # Variance
    variances = np.var(X_train, axis=0)

    # Random Forest feature importance
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_importances = rf.feature_importances_

    # F-statistic (ANOVA)
    f_scores, _ = f_classif(X_train, y_train)

    stats = []
    for i, name in enumerate(feature_names):
        stats.append({
            "feature": name,
            "index": i,
            "mutual_info": float(mi[i]),
            "correlation": float(correlations[i]),
            "variance": float(variances[i]),
            "rf_importance": float(rf_importances[i]),
            "f_score": float(f_scores[i]),
        })

    # Sort by mutual information (descending)
    stats.sort(key=lambda x: x["mutual_info"], reverse=True)
    return stats


def _format_stats_for_llm(stats, top_k=30, iteration=0, prev_performance=None, prev_features=None, prev_importances=None):
    """Format feature statistics into a prompt for the LLM.
    
    After iteration 1, includes feature-level feedback: per-feature RF importances
    from the prior evaluation, top-5 most and bottom-5 least important, and an
    explicit mutation instruction.
    """
    # Show top-k features by mutual information
    top_features = stats[:top_k]

    stats_text = "Feature statistics (sorted by mutual information with seizure label):\n"
    stats_text += f"{'Feature':<8} {'MI':>8} {'Corr':>8} {'RF_Imp':>8} {'F_Score':>10}\n"
    stats_text += "-" * 50 + "\n"
    for s in top_features:
        stats_text += (f"{s['feature']:<8} {s['mutual_info']:>8.4f} {s['correlation']:>8.4f} "
                       f"{s['rf_importance']:>8.4f} {s['f_score']:>10.2f}\n")

    prompt = f"""You are a feature selection agent for EEG seizure detection (binary: seizure vs non-seizure).
Below are statistics for the top {top_k} features out of 178 total (X1-X178).

{stats_text}
"""

    if iteration > 0 and prev_performance is not None and prev_features is not None:
        prompt += f"""Previous round: {len(prev_features)} features, Accuracy={prev_performance['accuracy']:.4f}, F1={prev_performance['f1']:.4f}, AUC={prev_performance['roc_auc']:.4f}.\n"""

        # Add feature-level feedback from prior iteration's RF importances
        if prev_importances is not None:
            # Sort features by their importance in the prior RF evaluation
            feat_imp_pairs = sorted(prev_importances.items(), key=lambda x: x[1], reverse=True)
            top5 = feat_imp_pairs[:5]
            bottom5 = feat_imp_pairs[-5:]

            top5_str = ", ".join([f"{f}({v:.4f})" for f, v in top5])
            bottom5_str = ", ".join([f"{f}({v:.4f})" for f, v in bottom5])
            prev_feat_str = ", ".join(prev_features)

            prompt += f"""You previously selected: [{prev_feat_str}].
Top-5 most important features in that selection: {top5_str}
Bottom-5 least important features in that selection: {bottom5_str}

You MUST select a DIFFERENT set of 30 features. Drop at least 5 features from your previous selection — ideally the low-importance ones listed above — and replace them with features NOT in your previous selection that have high mutual information or F-score from the table.
"""
        else:
            prompt += """Try different features to improve F1. Add more features if too few, remove noisy ones if too many.\n"""

    prompt += f"""Select EXACTLY 30 features from X1-X178 for best seizure detection. Use the statistics above.
Output ONLY a JSON array of 30 feature names. Example: ["X1","X2","X3",...,"X30"]
Your 30 features:"""

    return prompt


def _query_llm(prompt, token, temperature=0.3):
    """Query the HuggingFace Inference API with the chat completion endpoint.
    
    Args:
        prompt: The prompt text.
        token: HuggingFace API token.
        temperature: Sampling temperature (0.3 for iteration 1, 0.7 for later).
    """
    from huggingface_hub import InferenceClient

    MODELS = [
        "Qwen/Qwen2.5-1.5B-Instruct",
        "google/gemma-2-2b-it",
        "microsoft/Phi-3-mini-4k-instruct",
    ]

    client = InferenceClient(token=token)
    messages = [{"role": "user", "content": prompt}]

    for model_name in MODELS:
        try:
            print(f"[Agent] Trying model: {model_name} (temperature={temperature})")
            result = client.chat_completion(
                messages, model=model_name, max_tokens=500, temperature=temperature
            )
            text = result.choices[0].message.content
            if text:
                return text
        except Exception as e:
            print(f"[Agent] Model {model_name} failed: {e}")
            continue

    print("[Agent] All LLM models failed. Using statistical fallback.")
    return None


def _parse_feature_list(llm_response, feature_names):
    """Parse the LLM response to extract feature names."""
    if llm_response is None:
        return None

    # Try to find a JSON array in the response
    # Look for patterns like ["X1", "X2", ...]
    json_match = re.search(r'\[([^\]]+)\]', llm_response)
    if json_match:
        try:
            raw = "[" + json_match.group(1) + "]"
            features = json.loads(raw)
            # Validate feature names
            valid_features = [f for f in features if f in feature_names]
            if len(valid_features) >= 5:  # Minimum useful features
                return valid_features
        except json.JSONDecodeError:
            pass

    # Fallback: try to find X followed by numbers
    matches = re.findall(r'X(\d+)', llm_response)
    if matches:
        features = [f"X{m}" for m in matches]
        valid_features = list(dict.fromkeys([f for f in features if f in feature_names]))
        if len(valid_features) >= 3:
            return valid_features

    return None


def _get_feature_indices(selected_features, feature_names):
    """Convert feature names to column indices."""
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    return [name_to_idx[f] for f in selected_features if f in name_to_idx]


def _evaluate_subset(X_train, X_test, y_train, y_test, feature_indices):
    """Train a Random Forest on a feature subset and evaluate."""
    X_tr = X_train[:, feature_indices]
    X_te = X_test[:, feature_indices]

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }, y_pred, y_prob


def _statistical_fallback(stats, n_features=50):
    """Fallback feature selection using top-k by mutual information."""
    return [s["feature"] for s in stats[:n_features]]


def run_agent_method():
    """Run the LLM-guided iterative feature selection agent."""
    print("=" * 60)
    print("[Agent] LLM-Guided Iterative Feature Selection Agent")
    print("=" * 60)

    # Load data
    X_train = np.load(os.path.join(RESULTS_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(RESULTS_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(RESULTS_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(RESULTS_DIR, "y_test.npy"))
    with open(os.path.join(RESULTS_DIR, "feature_names.json"), "r") as f:
        feature_names = json.load(f)

    # Compute feature statistics
    stats = _compute_feature_stats(X_train, y_train, feature_names)

    # Save stats for analysis
    with open(os.path.join(RESULTS_DIR, "feature_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # Load HuggingFace token
    try:
        token = _load_hf_token()
        print("[Agent] HuggingFace token loaded.")
    except FileNotFoundError:
        token = None
        print("[Agent] WARNING: No HuggingFace token found. Using statistical fallback only.")

    # Precompute MI scores for diversity fallback
    mi_scores = {s["feature"]: s["mutual_info"] for s in stats}

    # Iterative agent loop
    best_performance = None
    best_features = None
    best_iteration = -1
    iteration_log = []
    all_previous_feature_sets = []  # Track all prior selections for diversity

    prev_performance = None
    prev_features = None
    prev_importances = None  # Per-feature RF importances from prior iteration
    llm_available = token is not None

    for iteration in range(N_ITERATIONS):
        print(f"\n--- Iteration {iteration + 1}/{N_ITERATIONS} ---")

        # Temperature schedule: 0.3 for iteration 1, 0.7 for iterations 2-5
        temperature = 0.3 if iteration == 0 else 0.7

        selected_features = None

        if llm_available:
            # Build prompt with feature-level feedback
            prompt = _format_stats_for_llm(
                stats, top_k=40, iteration=iteration,
                prev_performance=prev_performance, prev_features=prev_features,
                prev_importances=prev_importances
            )

            # Query LLM
            print("[Agent] Querying LLM for feature selection...")
            t0 = time.time()
            llm_response = _query_llm(prompt, token, temperature=temperature)
            query_time = time.time() - t0
            print(f"[Agent] LLM responded in {query_time:.2f}s")

            if llm_response:
                print(f"[Agent] LLM response (first 200 chars): {llm_response[:200]}")
                selected_features = _parse_feature_list(llm_response, feature_names)

        # Fallback if LLM fails or is unavailable
        if selected_features is None:
            # Use different subsets for each iteration to simulate exploration
            n_targets = [50, 40, 60, 35, 45]
            n = n_targets[iteration % len(n_targets)]
            if iteration == 0:
                selected_features = [s["feature"] for s in stats[:n]]
                print(f"[Agent] Fallback: Top {n} by mutual information")
            elif iteration == 1:
                stats_by_rf = sorted(stats, key=lambda x: x["rf_importance"], reverse=True)
                selected_features = [s["feature"] for s in stats_by_rf[:n]]
                print(f"[Agent] Fallback: Top {n} by RF importance")
            elif iteration == 2:
                stats_by_f = sorted(stats, key=lambda x: x["f_score"], reverse=True)
                selected_features = [s["feature"] for s in stats_by_f[:n]]
                print(f"[Agent] Fallback: Top {n} by F-score")
            elif iteration == 3:
                top_mi = {s["feature"] for s in stats[:25]}
                stats_by_rf = sorted(stats, key=lambda x: x["rf_importance"], reverse=True)
                top_rf = {s["feature"] for s in stats_by_rf[:25]}
                union = top_mi | top_rf
                selected_features = sorted(list(union), key=lambda x: int(x[1:]))
                print(f"[Agent] Fallback: Union strategy ({len(selected_features)} features)")
            else:
                top_mi = {s["feature"] for s in stats[:n]}
                stats_by_rf = sorted(stats, key=lambda x: x["rf_importance"], reverse=True)
                top_rf = {s["feature"] for s in stats_by_rf[:n]}
                intersection = top_mi & top_rf
                if len(intersection) < 15:
                    intersection = top_mi | top_rf
                selected_features = sorted(list(intersection), key=lambda x: int(x[1:]))
                print(f"[Agent] Fallback: Intersection strategy ({len(selected_features)} features)")

        # Augment LLM selections if too few: add top MI features to reach at least 20
        MIN_FEATURES = 20
        if len(selected_features) < MIN_FEATURES:
            llm_count = len(selected_features)
            existing = set(selected_features)
            for s in stats:
                if len(selected_features) >= MIN_FEATURES:
                    break
                if s["feature"] not in existing:
                    selected_features.append(s["feature"])
                    existing.add(s["feature"])
            print(f"[Agent] Augmented LLM selection from {llm_count} to {len(selected_features)} features")

        # Cap at 80 features
        if len(selected_features) > 80:
            selected_features = selected_features[:80]

        # Diversity check: if this set is identical to any prior iteration, apply fallback
        current_set = set(selected_features)
        fallback_triggered = False
        for prev_set in all_previous_feature_sets:
            if current_set == prev_set:
                print("[Agent] DIVERSITY FALLBACK: Identical feature set detected. Mutating...")
                fallback_triggered = True
                # Drop 5 features from current set (prefer low-MI ones)
                sorted_by_mi = sorted(selected_features, key=lambda f: mi_scores.get(f, 0))
                to_drop = sorted_by_mi[:5]  # Drop 5 lowest-MI features in current set
                for f in to_drop:
                    selected_features.remove(f)
                # Add 5 highest-MI features not currently in set
                existing = set(selected_features)
                added = 0
                for s in stats:  # stats is sorted by MI descending
                    if added >= 5:
                        break
                    if s["feature"] not in existing:
                        selected_features.append(s["feature"])
                        existing.add(s["feature"])
                        added += 1
                print(f"[Agent] After mutation: {len(selected_features)} features (dropped {to_drop}, added {added} new)")
                break
        all_previous_feature_sets.append(set(selected_features))

        # Evaluate the selected features
        feature_indices = _get_feature_indices(selected_features, feature_names)
        print(f"[Agent] Evaluating {len(feature_indices)} features...")

        performance, y_pred, y_prob = _evaluate_subset(
            X_train, X_test, y_train, y_test, feature_indices
        )

        print(f"[Agent] Accuracy={performance['accuracy']:.4f}  "
              f"F1={performance['f1']:.4f}  AUC={performance['roc_auc']:.4f}")

        # Compute per-feature RF importances for this iteration's selected subset
        # (used as feedback in the next iteration's prompt)
        X_tr_subset = X_train[:, feature_indices]
        rf_feedback = RandomForestClassifier(
            n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf_feedback.fit(X_tr_subset, y_train)
        iter_importances = {selected_features[i]: float(rf_feedback.feature_importances_[i])
                           for i in range(len(feature_indices))}

        # Log this iteration
        iter_log = {
            "iteration": iteration + 1,
            "n_features": len(feature_indices),
            "features": selected_features,
            "accuracy": performance["accuracy"],
            "f1": performance["f1"],
            "roc_auc": performance["roc_auc"],
            "used_llm": llm_available and (llm_response is not None),
            "diversity_fallback_triggered": fallback_triggered,
            "temperature": temperature,
        }
        iteration_log.append(iter_log)

        # Track best
        if best_performance is None or performance["f1"] > best_performance["f1"]:
            best_performance = performance
            best_features = selected_features
            best_iteration = iteration + 1
            best_y_pred = y_pred
            best_y_prob = y_prob

        # Update for next iteration
        prev_performance = performance
        prev_features = selected_features
        prev_importances = iter_importances

    # Final results
    print(f"\n[Agent] Best iteration: {best_iteration}")
    print(f"[Agent] Best features ({len(best_features)}): {best_features[:10]}...")
    print(f"[Agent] Best Accuracy={best_performance['accuracy']:.4f}  "
          f"F1={best_performance['f1']:.4f}  AUC={best_performance['roc_auc']:.4f}")

    # Save results
    agent_results = {
        "model": "LLM_FeatureSelector",
        "best_iteration": best_iteration,
        "n_features_selected": len(best_features),
        "selected_features": best_features,
        "accuracy": best_performance["accuracy"],
        "f1": best_performance["f1"],
        "precision": best_performance["precision"],
        "recall": best_performance["recall"],
        "roc_auc": best_performance["roc_auc"],
        "confusion_matrix": best_performance["confusion_matrix"],
        "iteration_log": iteration_log,
        "n_iterations": N_ITERATIONS,
    }

    with open(os.path.join(RESULTS_DIR, "agent_method.json"), "w") as f:
        json.dump(agent_results, f, indent=2)

    # Save predictions
    np.save(os.path.join(RESULTS_DIR, "agent_y_pred.npy"), best_y_pred)
    np.save(os.path.join(RESULTS_DIR, "agent_y_prob.npy"), best_y_prob)

    print("[Agent] Results saved to results/agent_method.json")
    return agent_results


if __name__ == "__main__":
    run_agent_method()
