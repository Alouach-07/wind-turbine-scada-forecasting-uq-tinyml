# Publish this repository on GitHub

## Recommended repository settings

- Repository name: `wind-turbine-scada-forecasting-uq-tinyml`
- Description: `Uncertainty-aware wind turbine SCADA power forecasting with FastKAN-UQ, explainability, knowledge distillation, and INT8 TinyML deployment.`
- Visibility: public, if permitted by the academic programme and model-sharing policy
- Topics: `wind-energy`, `scada`, `time-series-forecasting`, `uncertainty-quantification`, `xgboost`, `gru`, `fastkan`, `explainable-ai`, `tinyml`, `tensorflow-lite-micro`, `int8`

## Initial publication

Create an empty repository on GitHub without generating a README, license, or `.gitignore`. Then run inside this project folder:

```bash
git init
git branch -M main
git add .
git commit -m "Initial public research release"
git remote add origin https://github.com/Alouach-07/wind-turbine-scada-forecasting-uq-tinyml.git
git push -u origin main
```

Replace `<your-username>` with the GitHub account name. Do not commit `Turbines_dataset.csv`; the existing `.gitignore` keeps raw and processed data outside version control.

## Suggested release

After the first push, create a GitHub release tagged `v1.0.0` with the title `Initial research release`. The release notes should identify the three analysis notebooks, the two teacher hybrids, the two 80,056-byte TinyML models, and the preserved test metrics. If the project later receives a Zenodo software DOI, add it to `CITATION.cff` and replace the repository badge accordingly while retaining the separate dataset DOI.
