# Preserved experiment results

This directory contains the tables and figures used in the project report and README.

- `eda/` documents data quality, correlations, anomaly rates, and selected operational zones.
- `forecasting/` contains deterministic and probabilistic comparison tables and representative plots.
- `xai/` contains SHAP, permutation-importance, uncertainty-error, and cross-model ranking outputs.

The CSV files are the authoritative source for the numerical values shown in the repository documentation. Generated outputs from new runs are written to the ignored `outputs/` directory so that reference results are not overwritten accidentally.
