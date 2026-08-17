# Incremental Class Learning for Imbalanced Multi-Class Wine Quality Prediction

Investigation of Class Imbalance: Finding that incremental class learning leads to catastrophic forgetting of early-learned minority classes, resulting in worse performance than learning all classes at once. While cross-entropy loss is not robust to class imbalance, test-set performance can be improved by replacing validation loss as the model selection criterion with the macro-F1 score on the validation set.

## Full Technical Report

A complete technical write-up is available at:

- `report/Incremental_Class_Learning_Under_Class_Imbalance.pdf`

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


