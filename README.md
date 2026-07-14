# Wind Turbine SCADA Power Forecasting with Uncertainty Quantification and TinyML

<p align="center">
  <img src="assets/figures/project_overview.png" alt="End-to-end SCADA forecasting, uncertainty quantification, and TinyML workflow" width="100%">
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.x"></a>
  <a href="https://www.tensorflow.org/lite/microcontrollers"><img src="https://img.shields.io/badge/TensorFlow%20Lite%20Micro-INT8-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow Lite Micro"></a>
  <a href="https://doi.org/10.5281/zenodo.8252025"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.8252025.svg" alt="Kelmarsh dataset DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20license-MIT-0B7285" alt="MIT License"></a>
</p>

An end-to-end research implementation for next-step wind-turbine power forecasting from multivariate SCADA histories. The repository covers data auditing, leakage-aware time-series construction, deterministic forecasting, probabilistic prediction, explainability, knowledge distillation, full INT8 quantization, and TensorFlow Lite Micro firmware export.

The work was designed and implemented by **ALOUACH Abdenour**, an M2 student in the **AI & Emerging Techs Master** programme.

## Research objective

Point forecasts alone do not describe whether a predicted power value is reliable. Real turbine output is affected by wind variability, control actions, curtailment, mechanical states, grid constraints, and abnormal operating regimes. This project therefore predicts both the expected next-step power and the uncertainty associated with that prediction.

The input to the forecasting models is a 24-step multivariate SCADA window. With the source data sampled every ten minutes, the window represents four hours of turbine history. The target is power at the following time step. Sequences are created independently for every turbine, and chronological partitions are used to reduce temporal leakage.

## Main contributions

- A unified analysis of six turbines from the open Kelmarsh Wind Farm SCADA collection.
- A leakage-aware comparison of XGBoost, GRU, TCN, deterministic FastKAN, GRU + FastKAN-UQ, XGBoost + FastKAN-UQ, Bayesian FastKAN-UQ, and SNAP-UQ.
- Heteroscedastic uncertainty estimates evaluated through coverage, interval width, Gaussian NLL, CRPS, and calibration error.
- SHAP and permutation analyses for both the predictive mean and predictive standard deviation.
- Two separate TinyML students distilled from the GRU + FastKAN-UQ and XGBoost + FastKAN-UQ teachers.
- Fully integer-quantized TFLite models and firmware-ready C/C++ artifacts for embedded inference.

## Dataset

The study is based on the **Kelmarsh Wind Farm dataset**, released by Cubico Sustainable Investments Ltd under **CC BY 4.0**. The public record contains ten-minute SCADA and event data for six Senvion MM92 turbines, together with static turbine information and available meter data. The current Zenodo release covers 2016 to the end of 2022 and is available under DOI [10.5281/zenodo.8252025](https://doi.org/10.5281/zenodo.8252025).

The original turbine-level files were cleaned and combined into a single multivariate table named `Turbines_dataset.csv`. The prepared table retains the turbine identifier, the power target, operational measurements, environmental signals, electrical variables, mechanical variables, control variables, and cyclic time features used by the forecasting pipeline. A prepared copy is available through the author's [Kaggle dataset page](https://www.kaggle.com/datasets/abdennouralouach/turbine-dataset).

Raw and prepared SCADA files are intentionally excluded from Git because of their size. See [data/README.md](data/README.md) for acquisition, placement, licensing, and expected-schema instructions.

## Forecasting pipeline

<p align="center">
  <img src="assets/figures/hybrid_uq_architectures.png" alt="GRU plus FastKAN-UQ and XGBoost plus FastKAN-UQ architectures" width="100%">
</p>

The workflow begins with a data-quality and leakage audit. Missing targets are removed, numeric gaps are imputed, turbine identifiers are encoded, and windows are constructed inside turbine boundaries. Feature and target scalers are fitted only on the training partition. The data are divided chronologically into 70% training, 15% validation, and 15% test partitions.

The **GRU + FastKAN-UQ** model uses a recurrent encoder to summarize temporal dynamics before FastKAN layers estimate a predictive mean and log-variance. This combination was selected because the GRU captures sequential dependence while FastKAN provides a flexible nonlinear mapping for the probabilistic heads.

The **XGBoost + FastKAN-UQ** model uses XGBoost as a strong deterministic base predictor. A FastKAN head learns residual correction and heteroscedastic variance from the flattened SCADA history. This design preserves the accuracy and robustness of boosted trees while adding uncertainty information that the baseline cannot provide by itself.

For a Gaussian predictive distribution, the network returns the mean $\mu$ and log-variance $\log(\sigma^2)$. The standard deviation and a nominal 95% interval are reconstructed as

$$
\sigma = \sqrt{\exp(\log(\sigma^2))}, \qquad
[L,U] = [\mu - 1.96\sigma,\;\mu + 1.96\sigma].
$$

## Test-set results

### Deterministic accuracy

| Model | MAE (kW) | RMSE (kW) | R² |
|---|---:|---:|---:|
| XGBoost + FastKAN-UQ | 86.51 | 135.76 | 0.9521 |
| XGBoost | **86.37** | 135.79 | 0.9521 |
| GRU | 86.79 | 138.06 | 0.9505 |
| GRU + FastKAN-UQ | 88.16 | 139.61 | 0.9494 |
| Bayesian FastKAN-UQ | 87.85 | 139.75 | 0.9493 |
| TCN | 87.88 | 141.41 | 0.9480 |
| FastKAN deterministic | 107.97 | 149.64 | 0.9418 |
| SNAP-UQ | 98.35 | 150.56 | 0.9411 |

### Probabilistic quality

| Model | 95% coverage | Mean interval width (kW) | Gaussian NLL | Gaussian CRPS | Calibration ECE |
|---|---:|---:|---:|---:|---:|
| GRU + FastKAN-UQ | 0.9716 | 528.12 | 5.9770 | **64.03** | **0.1052** |
| Bayesian FastKAN-UQ | 0.9787 | 558.81 | **5.9680** | 64.92 | 0.1428 |
| XGBoost + FastKAN-UQ | 0.9378 | **469.57** | 6.1677 | 66.49 | 0.1125 |
| SNAP-UQ | 0.9497 | 644.03 | 6.3907 | 78.71 | 0.1478 |

The values above are read from the preserved experiment tables in [results/forecasting](results/forecasting). They should be interpreted jointly: high coverage is useful only when interval width remains operationally informative.

<p align="center">
  <img src="assets/figures/probabilistic_forecasting_and_calibration.png" alt="Probabilistic forecasting intervals and calibration" width="100%">
</p>

## Explainability

The explainability notebook applies SHAP and permutation importance to the two principal hybrid models. Forecast and uncertainty outputs are examined separately because a variable that drives the expected power need not be the variable that drives predictive risk. The analysis also measures the association between uncertainty and absolute forecast error and exports comparable feature rankings.

Representative figures and tables are available in [results/xai](results/xai), including GRU and XGBoost importance plots for both mean and uncertainty outputs.

## TinyML deployment

Direct conversion of the original teachers is not practical for TensorFlow Lite Micro: the pipeline contains an 800-tree XGBoost model, PyTorch GRU operations, and custom FastKAN radial-basis layers. Two compact neural students were therefore trained through knowledge distillation.

Each student receives the same flattened $24 \times 30$ SCADA history and uses the architecture `Dense(96) → ReLU → Dense(48) → ReLU → Dense(2)`. The two outputs approximate the corresponding teacher's mean and log-variance. Post-training full integer quantization converts the inputs, activations, weights, and outputs to INT8.

| TinyML student | TFLite size | Mean correlation with teacher | Sigma correlation with teacher | Test MAE (kW) | Test RMSE (kW) |
|---|---:|---:|---:|---:|---:|
| Distilled XGBoost + FastKAN-UQ | 80,056 bytes (78.18 KiB) | 0.9867 | 0.9909 | 121.75 | 167.75 |
| Distilled GRU + FastKAN-UQ | 80,056 bytes (78.18 KiB) | 0.9869 | 0.9463 | 128.53 | 174.47 |

Both embedded models retain uncertainty output, but they approximate the teachers with dropout disabled. Their variance therefore represents the learned **aleatoric** component and does not include the extra epistemic variance produced by repeated Monte Carlo dropout passes.

<p align="center">
  <img src="assets/figures/tinyml_int8_pipeline.png" alt="INT8 TinyML conversion and firmware pipeline" width="100%">
</p>

Each TinyML folder includes the TFLite flatbuffer, a C byte array, preprocessing constants, a TensorFlow Lite Micro wrapper, an Arduino-style example, metadata, validation metrics, and the floating-point student retained for audit. The firmware has not yet been benchmarked on a physical board; latency, energy, and actual tensor-arena consumption must be measured on the selected microcontroller. See [docs/tinyml-deployment.md](docs/tinyml-deployment.md).

## Repository structure

```text
.
├── assets/figures/               Publication and architecture figures
├── data/                         Data acquisition and local placement guide
├── docs/                         Methodology, results, and deployment notes
├── models/
│   ├── teachers/                 Final forecasting weights and scalers
│   └── tinyml/                   Two distilled INT8 deployment packages
├── notebooks/
│   ├── 01_eda_and_data_quality.ipynb
│   ├── 02_forecasting_and_uq.ipynb
│   └── 03_explainability.ipynb
├── results/
│   ├── eda/                      Data-quality tables and diagnostic figures
│   ├── forecasting/              Accuracy and UQ comparisons
│   └── xai/                      SHAP, permutation, and uncertainty diagnostics
├── scripts/validate_repository.py
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Quick start

### 1. Clone and create an environment

```bash
git clone https://github.com/<your-username>/wind-turbine-scada-forecasting-uq-tinyml.git
cd wind-turbine-scada-forecasting-uq-tinyml
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux and macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Obtain the prepared dataset

Place `Turbines_dataset.csv` in `data/processed/`. If using the Kaggle command-line client with access to the prepared dataset:

```bash
kaggle datasets download -d abdennouralouach/turbine-dataset -p data/processed --unzip
```

The original open source can alternatively be downloaded from [Zenodo](https://doi.org/10.5281/zenodo.8252025) and prepared according to [data/README.md](data/README.md).

### 3. Run the notebooks

```bash
jupyter lab
```

Run the notebooks in numerical order. They detect the repository root automatically and also retain explicit fallbacks for Kaggle execution.

### 4. Validate the repository

```bash
python scripts/validate_repository.py
```

The validation checks notebook readability, required artifacts, model sizes, result-table schemas, and accidental inclusion of private SCADA data.

## Reproducibility and leakage controls

- Random seeds are fixed to 42 where supported.
- Windows are formed independently inside each turbine sequence.
- Training, validation, and test partitions follow chronological order.
- Scalers are fitted only on training data.
- Model selection and calibration use the validation partition.
- Final performance is reported on the held-out test partition.
- Anomaly labels are not used as forecasting inputs.
- Potential target proxies and control variables must be assessed for availability at the intended forecast time.

For a precise description of the evaluation design, see [docs/methodology.md](docs/methodology.md).

## Known limitations

The results represent one wind farm and one-step-ahead forecasting from SCADA measurements. Generalisation to other turbine platforms, sites, sampling frequencies, and forecast horizons requires external validation. Operational variables such as setpoints may be unavailable in some real deployments and must be removed or replaced accordingly. Prediction intervals remain sensitive to regime shift and should be recalibrated after quantization or domain transfer. The embedded packages require board-specific compilation and physical measurements before operational use.

## Citation

If this repository contributes to academic work, cite the project using [CITATION.cff](CITATION.cff). The Kelmarsh dataset must be cited separately using its Zenodo record.

```bibtex
@software{alouach2026wind,
  author  = {Alouach, Abdenour},
  title   = {Wind Turbine SCADA Power Forecasting with Uncertainty Quantification and TinyML},
  year    = {2026},
  version = {1.0.0}
}
```

## Author

**ALOUACH Abdenour**  
M2 Student, **AI & Emerging Techs Master**  
Research interests: time-series forecasting, uncertainty quantification, explainable machine learning, renewable-energy analytics, and embedded intelligence.

## License and attribution

The source code and original project documentation are released under the [MIT License](LICENSE). Model weights are provided for research and reproducibility under the same repository terms. The Kelmarsh data are not redistributed here and remain governed by the dataset owner's **CC BY 4.0** license and attribution requirements.

## Acknowledgements

The project uses the Kelmarsh Wind Farm data released by Cubico Sustainable Investments Ltd and Charlie Plumley. Their decision to publish operational wind-energy data makes reproducible research of this kind possible.
