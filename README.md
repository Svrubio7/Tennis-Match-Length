# Pre-Match Prediction of Total Games in Professional Tennis

Bachelor thesis, IE University -- School of Science & Technology
**Author:** Sergio Verdugo Rubio
**Supervisor:** Prof. M. Leonelli
**Degree:** Computer Science & Artificial Intelligence
**Year:** 2026

## Research question

How do competitive balance, playstyle interaction, and recent workload jointly shape the pre-match predictability of total games in professional tennis matches?

## Data

The analysis uses a publicly available ATP match database accessed as a local SQLite copy. The raw data contains approximately 947,000 match records, 65,000 player entries, and 3.2 million ranking snapshots. After filtering for Grand Slam, Masters, and main-tour events and validating scores, the supervised table contains 68,803 matches (2000--2024) with 146 features. The held-out test set covers May 2023 to May 2024 (n = 3,261).

The database file is not included in this repository due to its size. It can be obtained from the original Kaggle/GitHub sources referenced in the thesis.

## Notebooks

The analysis is organized across eight Jupyter notebooks. They should be run in roughly the order listed below, since later notebooks depend on features and splits constructed in the EDA.

| Notebook | Description |
|---|---|
| `full_eda_tennis_datasets.ipynb` | Data extraction, filtering, score parsing, Elo computation (all four variants), fatigue construction, serve-and-return rolling averages, fuzzy k-medoids playstyle clustering, and final feature matrix assembly. |
| `compact_regression.ipynb` | Direct regression on the compact feature set (Elo variants, fatigue, surface/tournament context -- 10 predictors). Random forest and XGBoost with temporal CV. |
| `enriched_regression.ipynb` | Direct regression on the full feature set (162 predictors including serve-return profiles, playstyle memberships, head-to-head, demographics). Includes SHAP analysis and feature-ablation comparisons. |
| `two_stage_decomposition.ipynb` | Structural decomposition that first classifies whether the match reaches three sets, then regresses games per set. Reconstructs total-games predictions from both stages. |
| `point_level_simulation.ipynb` | Estimates service-point win probabilities and simulates each match point-by-point across 1,000 Monte Carlo realizations to produce distributional forecasts of total games. |
| `set_conditional_full.ipynb` | Predicts second-set games using the full pre-match feature set plus first-set outcomes (total games, tiebreak, margin, Elo-favourite result). |
| `set_conditional_compact.ipynb` | Compact variant of the set-conditional strategy using 22 features (core pre-match context plus first-set variables and interaction terms). |
| `winner_classification_sanity_check.ipynb` | Sanity-check pipeline that predicts match winners (binary classification) using the same features, folds, and models to verify consistency with published benchmarks. |

## Dependencies

The notebooks were developed in Python 3.11. Key third-party packages:

- `pandas`, `numpy` -- data manipulation
- `scikit-learn` -- random forests, preprocessing, cross-validation
- `xgboost` -- gradient boosting
- `shap` -- feature-importance explanations
- `matplotlib`, `seaborn` -- visualisation
- `networkx` -- winner-loser graph for network Elo
- `tqdm` -- progress bars
- `joblib` -- model serialisation

Standard library modules used: `sqlite3`, `json`, `os`, `pathlib`, `re`, `random`, `warnings`, `collections`, `itertools`, `typing`, `ast`, `dataclasses`.

## Reproducibility

All notebooks use a fixed random seed (42) and deterministic row sorting so that results are fully reproducible from the raw data. Model selection is locked before test evaluation: hyperparameters are chosen by fold-averaged validation RMSE across four expanding temporal folds, and the test set is scored once per strategy with no further tuning.
