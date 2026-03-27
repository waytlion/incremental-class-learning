# Incremental Class Learning for Imbalanced Multi-Class Wine Quality Prediction

A PyTorch-based experimental project that investigates whether incremental class learning with dynamic network growth can improve macro-averaged F1 performance on an imbalanced multi-class classification task.

## Overview

Class imbalance can degrade model quality by biasing predictions toward frequent classes. This repository evaluates two learning paradigms on the UCI White Wine Quality dataset:

- **Baseline training**: train on all classes jointly.
- **Incremental training**: introduce classes progressively from rare to frequent while expanding model capacity.

Across multiple random seeds, the project compares these paradigms under two model-selection strategies:

- **direct**: select checkpoints by lowest validation loss.
- **sophisticated**: select checkpoints by highest validation macro-F1.

## Experiment Snapshots

These two figures give a quick visual overview of the experimental behavior:

1. Baseline architecture learning dynamics (seed 42, sophisticated selection)

![Baseline learning curves across candidate MLP architectures](results_baseline/sophisticated/seed_42/soph_baseline_42_learning_curves.png)

2. Incremental phase-wise growth behavior (seed 42, sophisticated selection)

![Incremental phase heuristics: loss and macro-F1 vs hidden neurons](results_incremental/sophisticated/seed_42/sophisticated_incremental_42_phase_heuristics.png)

## Full Technical Report

A complete technical write-up is available at:

- `report/Incremental_Class_Learning_Under_Class_Imbalance.pdf`

The report documents the research motivation, methodological design, architecture search process, incremental growth strategy, statistical analysis across seeds, and conclusions about catastrophic forgetting and metric-aligned model selection.

## Methodology

1. **Dataset**
   - UCI White Wine Quality dataset (target classes 3-9).
   - Stratified train/validation/test splitting.

2. **Preprocessing**
   - Feature standardization using `StandardScaler` fitted on training data only.

3. **Baseline experiments**
   - Multiple MLP architectures with varying depth/width.
   - Per-strategy checkpoint selection (`direct` vs `sophisticated`).

4. **Incremental experiments**
   - Start with the rarest classes.
   - Add one class per phase.
   - Expand hidden layer size dynamically.
   - Track per-phase macro-F1 and per-class behavior.

5. **Evaluation**
   - Primary metric: macro-averaged F1.
   - Multi-seed aggregation.
   - Paired t-test comparison for baseline vs final incremental model.

## Key Findings

From the generated summaries and the full report:

- The **sophisticated** model-selection strategy consistently outperforms loss-only selection for imbalanced evaluation objectives.
- Incremental growth alone does **not** improve final macro-F1 over a tuned baseline.
- Performance on minority classes degrades in later incremental phases, indicating **catastrophic forgetting**.
- The strongest practical setup in this project is a tuned baseline with metric-aligned checkpoint selection.

## Repository Structure

```text
.
├─ main.py                          # Main experiment pipeline (baseline + incremental)
├─ ass3.ipynb                       # Exploratory notebook used during development
├─ report/
│  └─ Incremental_Class_Learning_Under_Class_Imbalance.pdf
├─ results_baseline/                # Aggregated and per-seed baseline outputs
└─ results_incremental/             # Aggregated and per-seed incremental outputs
```

## Tech Stack

- Python 3.10+
- PyTorch
- NumPy, pandas
- scikit-learn
- matplotlib
- SciPy
- Jupyter Notebook (optional, exploratory)

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the experiment pipeline:

```bash
python main.py
```

Notes:

- The pipeline can take substantial time due to repeated architecture searches over multiple seeds.
- Existing outputs in `results_baseline/` and `results_incremental/` provide reproducible reference results without re-running all experiments.

## Reproducibility Notes

- Random seeds are explicitly defined in the experiment configuration.
- Outputs are organized by strategy and seed.
- Summary reports include aggregated statistics and direct model comparisons.

## Practical Next Improvements

- Add unit tests for data preprocessing and split integrity.
- Add CLI flags (e.g., strategy, seed list, epoch limits) for faster selective runs.
- Refactor `main.py` into modular package files (`data.py`, `models.py`, `train.py`, `analysis.py`) while preserving behavior.
