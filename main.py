"""
main.py — Unified entry point for the Epileptic Seizure Detection pipeline.

Stages:
  1. Preprocessing — Load and prepare the dataset
  2. Baselines     — Train standard ML baselines
  3. Agent Method  — Run LLM-guided feature selection agent
  4. Evaluation    — Compute and save all metrics
  5. Visualization — Generate all figures

Supports resume logic via results/progress.json.
Use --from-scratch to re-run everything from the beginning.
"""

import os
import sys
import json
import argparse
import time

# Add project root to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
PROGRESS_FILE = os.path.join(RESULTS_DIR, "progress.json")

STAGES = ["preprocessing", "baselines", "agent_method", "evaluation", "visualization"]


def load_progress():
    """Load progress from progress.json."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return json.load(f)
    return {"completed_stages": []}


def save_progress(progress):
    """Save progress to progress.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=2)


def mark_stage_done(progress, stage):
    """Mark a stage as completed."""
    if stage not in progress["completed_stages"]:
        progress["completed_stages"].append(stage)
    save_progress(progress)


def is_stage_done(progress, stage):
    """Check if a stage is already completed."""
    return stage in progress["completed_stages"]


def run_preprocessing():
    """Stage 1: Preprocessing."""
    from src.preprocess import load_and_preprocess
    load_and_preprocess()


def run_baselines():
    """Stage 2: Baselines."""
    from src.baselines import run_baselines as _run_baselines
    _run_baselines()


def run_agent():
    """Stage 3: Agentic Method."""
    from src.agent_method import run_agent_method
    run_agent_method()


def run_evaluation():
    """Stage 4: Evaluation."""
    from src.evaluate import evaluate
    evaluate()


def run_visualization():
    """Stage 5: Visualization."""
    from src.visualize import generate_all_figures
    generate_all_figures()


def main():
    parser = argparse.ArgumentParser(
        description="Epileptic Seizure Detection — Full Pipeline"
    )
    parser.add_argument(
        "--from-scratch", action="store_true",
        help="Re-run all stages from scratch (ignore previous progress)"
    )
    parser.add_argument(
        "--stage", type=str, default=None, choices=STAGES,
        help="Run only a specific stage"
    )
    args = parser.parse_args()

    # Load or reset progress
    if args.from_scratch:
        print("=" * 60)
        print("RUNNING FROM SCRATCH — All previous progress will be ignored")
        print("=" * 60)
        progress = {"completed_stages": []}
        save_progress(progress)
    else:
        progress = load_progress()
        if progress["completed_stages"]:
            print(f"[Resume] Previously completed stages: {progress['completed_stages']}")

    # Stage runners
    stage_runners = {
        "preprocessing": run_preprocessing,
        "baselines": run_baselines,
        "agent_method": run_agent,
        "evaluation": run_evaluation,
        "visualization": run_visualization,
    }

    # Run specific stage or all stages
    stages_to_run = [args.stage] if args.stage else STAGES

    total_start = time.time()

    for stage in stages_to_run:
        if is_stage_done(progress, stage) and not args.from_scratch:
            print(f"\n[SKIP] Stage '{stage}' already completed. Use --from-scratch to re-run.")
            continue

        print(f"\n{'=' * 60}")
        print(f"STAGE: {stage.upper()}")
        print(f"{'=' * 60}")

        stage_start = time.time()
        try:
            stage_runners[stage]()
            stage_time = time.time() - stage_start
            print(f"\n[DONE] Stage '{stage}' completed in {stage_time:.2f}s")
            mark_stage_done(progress, stage)
        except Exception as e:
            print(f"\n[ERROR] Stage '{stage}' failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    total_time = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"PIPELINE COMPLETE — Total time: {total_time:.2f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
