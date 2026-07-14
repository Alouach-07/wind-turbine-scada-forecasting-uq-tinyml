# Methodology

## Problem formulation

Let $X_t \in \mathbb{R}^{L \times F}$ denote the multivariate SCADA history ending at time $t$, where $L=24$ observations and $F=30$ selected features. The task is to estimate the active power at the next observation, $y_{t+1}$. At a ten-minute sampling rate, each input covers four hours and the forecast horizon is ten minutes.

Sequences are formed independently for each turbine. The resulting examples are split chronologically into 70% training, 15% validation, and 15% test partitions. Feature and target standardisation parameters are estimated from the training partition only.

## Deterministic models

XGBoost provides a strong nonlinear tabular baseline after flattening the temporal window. GRU models recurrent dependencies through gated hidden states. TCN uses dilated causal convolutions to represent temporal structure without recurrent execution. A deterministic FastKAN model evaluates the contribution of radial-basis Kolmogorov-Arnold-style layers independently of uncertainty estimation.

## Hybrid uncertainty-aware models

GRU + FastKAN-UQ first encodes the SCADA history with a two-layer GRU. FastKAN layers transform the final temporal representation and separate heads estimate the conditional mean and log-variance. The combination separates temporal feature extraction from flexible nonlinear distribution modelling.

XGBoost + FastKAN-UQ uses the boosted-tree estimate as a base forecast. A FastKAN component models residual structure from the complete flattened history and predicts heteroscedastic uncertainty. This construction was chosen to preserve XGBoost's deterministic accuracy while extending it with prediction intervals.

Bayesian FastKAN-UQ and SNAP-UQ provide complementary uncertainty mechanisms. The Bayesian variant introduces parameter uncertainty, whereas SNAP-UQ predicts uncertainty from internal activation behaviour in a single forward pass.

## Predictive distribution

The probabilistic heads are trained with a Gaussian heteroscedastic objective. For target $y$, predicted mean $\mu$, and predicted log-variance $s=\log(\sigma^2)$, the loss is proportional to

$$
\mathcal{L}(y,\mu,s)=\frac{1}{2}\left[s+(y-\mu)^2\exp(-s)\right].
$$

Monte Carlo dropout adds an epistemic approximation for compatible teacher models. Total predictive variance combines variance across stochastic mean predictions with the average conditional variance. The embedded students use deterministic teacher targets and retain the conditional aleatoric component only.

## Evaluation

Point accuracy is measured with MAE, RMSE, and $R^2$. Probabilistic quality is assessed with empirical 95% coverage, average interval width, sharpness, Gaussian negative log-likelihood, Gaussian CRPS, interval coverage deviation, and calibration ECE. Severe-error calibration and out-of-distribution discrimination are retained in the complete result table.

## Explainability

SHAP and permutation importance are calculated separately for the mean and standard-deviation outputs. This distinction identifies variables that drive production and variables that drive uncertainty. Rank correlations compare explanations across model families and attribution methods. Uncertainty-error diagnostics test whether larger predicted uncertainty is associated with more difficult forecasting cases.

## Embedded conversion

The original teachers cannot be represented directly with the restricted TensorFlow Lite Micro operator set. Separate dense students are trained against the mean and log-variance outputs of the two teachers. Full INT8 post-training quantization uses representative SCADA windows to quantize weights, activations, inputs, and outputs. Each final graph contains three fully connected operations with fused ReLU activations.
