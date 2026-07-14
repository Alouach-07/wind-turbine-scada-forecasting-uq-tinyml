# Model artifacts

## Teacher models

`teachers/` contains the final weights used for forecasting comparisons and explainability:

| File | Size | Role |
|---|---:|---|
| `xgboost_forecaster.json` | 5.33 MiB | Deterministic XGBoost base forecaster |
| `xgboost_fastkan_uq.pt` | 8.05 MiB | FastKAN residual and uncertainty head for the XGBoost hybrid |
| `gru_fastkan_uq_forecaster.pt` | 2.22 MiB | GRU + FastKAN-UQ teacher |
| `gru_forecaster.pt` | 0.65 MiB | Deterministic GRU baseline |
| `tcn_forecaster.pt` | 1.31 MiB | Deterministic TCN baseline |
| `snap_uq_activation_predictors.pt` | 0.09 MiB | SNAP-UQ activation predictors |
| `x_scaler.pkl` | 1.3 KiB | Training-fitted feature scaler |
| `y_scaler.pkl` | 0.6 KiB | Training-fitted target scaler |

The PyTorch files contain model state dictionaries and require the matching architectures defined in the notebooks. The XGBoost JSON file is portable across compatible XGBoost versions. Pickle files must only be loaded from trusted sources.

## TinyML models

`tinyml/` contains two independent students distilled from the GRU + FastKAN-UQ and XGBoost + FastKAN-UQ teachers. Each `model_int8.tflite` file is 80,056 bytes and uses an INT8 input and output. See [the deployment guide](../docs/tinyml-deployment.md) for interface and firmware details.

These students approximate their teachers; they are not direct conversions. Their uncertainty output represents the learned heteroscedastic component with dropout disabled.
