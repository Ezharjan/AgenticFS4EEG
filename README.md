# LLM-Guided Feature Selection for EEG-Based Seizure Detection

## Abstract

This project investigates whether a language model (LLM) can serve as an intelligent feature selection agent for EEG-based epileptic seizure detection. Using the Epileptic Seizure Recognition dataset (11,500 EEG segments, 178 time-domain features), we compare three standard ML baselines — Random Forest, SVM, and Gradient Boosting — trained on all 178 features, plus a Top-39 Mutual Information (MI) Filter baseline that selects features by statistical ranking, against a novel agentic method where an LLM iteratively analyzes feature importance statistics and proposes optimized feature subsets. The LLM agent selects 40 features from the original 178, achieving a 77.5% dimensionality reduction with an F1-score of 0.9107 and accuracy of 96.48%, performing on par with the Top-39 MI Filter (F1 = 0.9109). The agent's 40-feature selection contains all 39 top-MI features plus one additional feature (X61), yielding a 100% overlap with the statistical baseline. While the best full-feature baseline (SVM-RBF) achieves F1 = 0.9462 and accuracy of 97.87% using all 178 features, the LLM agent demonstrates that meaningful dimensionality reduction is achievable with only modest accuracy trade-offs. However, the complete alignment with a simple MI ranker indicates that the 1.5B-parameter model's independent reasoning contribution is limited at this scale.

## Research Question

**Can an LLM-guided iterative feature selection agent achieve competitive EEG seizure detection performance while using a substantially reduced feature set, compared to standard ML classifiers operating on all available features?**

### Motivation

Feature selection is critical in medical EEG applications where interpretability and computational efficiency matter. Traditional methods such as mutual information, ANOVA F-test, and embedded tree importance are statistically principled but operate independently — they do not reason about feature interactions or adapt selection strategy based on downstream performance. We hypothesize that an LLM, given statistical summaries of features and iterative performance feedback, can synthesize multiple selection criteria to propose competitive feature subsets.

## Novel Agentic Method

### Mechanism

The LLM-Guided Iterative Feature Selection Agent begins by computing five statistical metrics for all 178 features on the training set: mutual information with the seizure label, Pearson correlation, feature variance, Random Forest importance, and ANOVA F-score. These statistics are sorted by mutual information in descending order and the top 40 are formatted into a structured prompt that establishes the LLM's role as a feature selection expert for EEG seizure detection.

At each iteration, the LLM (Qwen2.5-1.5B-Instruct, accessed via a hosted inference endpoint) receives this statistical summary and is asked to select exactly 30 features for optimal seizure classification. A temperature schedule governs sampling diversity: iteration 1 uses temperature 0.3 to produce a stable, near-deterministic baseline selection, while iterations 2 through 5 use temperature 0.7 to encourage exploratory deviation. Starting from the second iteration onward, the prompt is enriched with feature-level feedback from the previous round, including per-feature Random Forest importances computed on the previously selected subset. The top-5 most important and bottom-5 least important features from the prior selection are explicitly listed, alongside the prior round's accuracy, F1, and AUC, with a mutation instruction directing the model to drop at least 5 low-importance features and replace them with new high-MI or high-F-score candidates.

To ensure meaningful iteration diversity, the agent maintains a record of all previously proposed feature sets. If the LLM returns a set identical to any prior iteration, a deterministic diversity fallback is triggered: the 5 lowest-MI features in the current set are dropped and replaced with the 5 highest-MI features not already selected. If the LLM selects fewer than 20 features, the subset is augmented with top-MI features up to a minimum of 20; if it selects more than 80, the list is truncated. The selected subset is then used to train a Random Forest classifier (200 trees, maximum depth 20) on the training set and evaluate on the held-out test set. After all 5 iterations, the iteration with the highest F1-score is retained as the final selection.

### Limitations

The small LLM (1.5B parameters) selected a 40-feature subset with 100% overlap with the top-39 MI features — the agent's selection is a strict superset of those 39 features, with X61 as the sole additional feature. This indicates that the model's selection strategy is predominantly driven by the mutual information ranking presented in the prompt, with negligible independent feature reasoning. Under the temperature schedule (0.3 for iteration 1, 0.7 for iterations 2 through 5) combined with feature-level feedback, iterations 2 through 5 produced genuinely different subsets containing 20 to 23 features each, but all underperformed the 40-feature initial selection, with F1 scores ranging from 0.8869 to 0.8947. The best iteration remained iteration 1, suggesting that at the 1.5B parameter scale, increasing temperature causes the model to output shorter feature lists rather than exploring compositionally different subsets of similar size. The agent does not directly model feature interactions — it operates on marginal statistics presented in tabular form. Furthermore, performance on the reduced-feature subsets is consistently below the full-feature baselines, which is expected given the information loss from aggressive dimensionality reduction.

## Folder Structure

```
project/
├── src/
│   ├── __init__.py        # Package init
│   ├── preprocess.py      # Data loading, binary encoding, scaling, train/test split
│   ├── baselines.py       # Random Forest, SVM, Gradient Boosting, Top-39 MI Filter
│   ├── agent_method.py    # LLM-guided iterative feature selection agent
│   ├── evaluate.py        # Metrics computation and summary table generation
│   └── visualize.py       # All figure generation (bar charts, confusion matrices, etc.)
├── figures/               # Generated PNG plots
│   ├── performance_comparison.png
│   ├── confusion_matrices.png
│   ├── agent_iterations.png
│   ├── feature_importance.png
│   └── roc_curves.png
├── results/               # All saved metrics, predictions, and intermediate data
│   ├── progress.json      # Pipeline checkpoint tracker
│   ├── evaluation_summary.csv
│   ├── baseline_*.json    # Per-model results
│   ├── agent_method.json  # Agent results with iteration log
│   ├── feature_overlap.json  # Feature overlap between agent and MI filter
│   ├── X_train.npy, X_test.npy, y_train.npy, y_test.npy  # Preprocessed data
│   └── feature_stats.json # Computed feature statistics
├── main.py                # Unified entry point with resume logic
└── README.md              # This file
```

> **Note:** The academic paper (`main.tex`) and bibliography (`references.bib`) are located in the `paper/` folder at the repository root, not in this `project/` folder. To compile the paper, run `pdflatex` and `bibtex` from the `paper/` directory.

## Reproducing Results

### Prerequisites

- Python 3.8+ in a conda environment named `ml`
- Required packages: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `huggingface_hub`
- The dataset must be present at `data/EEG/EpilepticSeizure/Epileptic Seizure Recognition.csv`
- A HuggingFace API token in `__HuggingfaceToken.txt` at the repository root

### Step-by-Step

1. **Activate the environment**:
   ```bash
   conda activate ml
   ```

2. **Run the full pipeline**:
   ```bash
   cd project
   python main.py
   ```
   This will run all 5 stages in order: preprocessing → baselines → agent_method → evaluation → visualization.

3. **View results**:
   - Metrics: `results/evaluation_summary.csv`
   - Figures: `figures/*.png`
   - Detailed model results: `results/baseline_*.json`, `results/agent_method.json`

4. **Run individual components**:
   ```bash
   python src/evaluate.py     # Print evaluation summary
   python src/visualize.py    # Regenerate all figures
   ```

### Using `--from-scratch`

By default, `main.py` resumes from the last completed stage (tracked in `results/progress.json`). To force a complete re-run:

```bash
python main.py --from-scratch
```

To run only a specific stage:

```bash
python main.py --stage baselines
```

## Dependencies

- `numpy` >= 1.21
- `pandas` >= 1.3
- `scikit-learn` >= 1.0
- `matplotlib` >= 3.5
- `huggingface_hub` >= 0.14
- `requests`

Install all dependencies:
```bash
conda activate ml
pip install numpy pandas scikit-learn matplotlib huggingface_hub requests
```

## Key Results

| Model | Accuracy | F1 | Precision | Recall | ROC AUC | Features |
|-------|----------|-----|-----------|--------|---------|----------|
| Random Forest | 0.9709 | 0.9245 | 0.9602 | 0.8913 | 0.9960 | 178 |
| SVM (RBF) | 0.9787 | 0.9462 | 0.9557 | 0.9370 | 0.9961 | 178 |
| Gradient Boosting | 0.9743 | 0.9336 | 0.9674 | 0.9022 | 0.9962 | 178 |
| Top-39 MI Filter | 0.9648 | 0.9109 | 0.9220 | 0.9000 | 0.9926 | 39 |
| LLM Feature Selector | 0.9648 | 0.9107 | 0.9239 | 0.8978 | 0.9928 | 40 |

The LLM agent achieves 96.48% accuracy using 40 of the original 178 features, representing a 77.5% dimensionality reduction at the cost of a 1.39 percentage-point accuracy decrease relative to the best baseline (SVM-RBF at 97.87%). Among the reduced-feature methods, the LLM agent and the Top-39 MI Filter achieve nearly identical F1 scores (0.9107 vs. 0.9109, a difference of just 0.0002), indicating that the LLM's 40-feature selection performs essentially at parity with a simple statistical ranker using 39 features. The feature overlap between these two methods is 100%: the agent's 40-feature subset is a strict superset of the 39 top-MI features, with X61 as the sole additional selection. All five methods achieve AUC above 0.992, confirming the high discriminability of the dataset for binary seizure classification.

### Agent Iteration Behavior

| Iteration | Temperature | Features | F1 | Accuracy | AUC |
|-----------|------------|----------|------|----------|------|
| 1 | 0.3 | 40 | 0.9107 | 0.9648 | 0.9928 |
| 2 | 0.7 | 23 | 0.8943 | 0.9583 | 0.9883 |
| 3 | 0.7 | 21 | 0.8869 | 0.9552 | 0.9866 |
| 4 | 0.7 | 21 | 0.8879 | 0.9557 | 0.9867 |
| 5 | 0.7 | 20 | 0.8947 | 0.9583 | 0.9868 |

The temperature schedule and feature-level feedback successfully induced iteration diversity: each of the five iterations produced a distinct feature subset, with no diversity fallback triggered. Iteration 1, operating at temperature 0.3, selected 40 features and attained the best F1 (0.9107) and accuracy (96.48%). Iterations 2 through 5, at temperature 0.7, selected substantially fewer features (20 to 23) and achieved lower F1 scores ranging from 0.8869 to 0.8947. The F1 spread across iterations is 0.0238, demonstrating meaningful variation in both subset composition and downstream performance. Notably, iteration 5 achieved an F1 of 0.8947 with only 20 features, outperforming iterations 3 and 4 despite using fewer features, which suggests that certain compact subsets can rival larger ones when they capture the right combination of informative features. However, none of the exploratory iterations surpassed the initial conservative selection, confirming that at the 1.5B parameter scale, higher temperature tends to reduce the length of the LLM's output rather than encouraging equally-sized but compositionally different feature subsets.
