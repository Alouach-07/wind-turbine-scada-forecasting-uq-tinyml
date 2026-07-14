# Results guide

The repository preserves result tables and publication-resolution figures so that reported values can be audited without rerunning every training experiment.

## EDA outputs

`results/eda` contains data-quality summaries, anomaly rates, power correlations, a correlation matrix, target-distribution diagnostics, and detailed plots for a selected operational zone. These files document the checks that motivated feature selection and leakage controls.

## Forecasting outputs

`results/forecasting/model_comparison.csv` contains MAE, RMSE, and R² for deterministic and hybrid approaches. `fastkan_uq_methods_comparison.csv` contains all probabilistic metrics, including coverage, interval width, sharpness, Gaussian NLL, CRPS, calibration error, severe-error scores, and OOD discrimination.

The strongest deterministic baseline is XGBoost with an MAE of 86.37 kW. XGBoost + FastKAN-UQ preserves nearly identical point accuracy and adds probabilistic output. GRU + FastKAN-UQ reaches 97.16% empirical coverage for the nominal 95% interval, with wider intervals than the XGBoost hybrid.

## XAI outputs

`results/xai` contains SHAP and permutation-importance tables and plots for the predictive mean and standard deviation. The uncertainty-error diagnostic figures compare error magnitude, predicted sigma, and operating regimes. `xai_importance_comparison.csv` aligns feature ranks across methods and models.

## TinyML outputs

`models/tinyml/validation_summary.csv` reports teacher fidelity and held-out accuracy for both INT8 students. The reported correlations are fidelity measures against the corresponding teacher, not independent measures of calibration. Board-level latency, energy, and memory measurements remain future validation work.
