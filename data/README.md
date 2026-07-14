# Dataset guide

## Source

This project uses the Kelmarsh Wind Farm dataset published on Zenodo:

- Record: <https://zenodo.org/records/8252025>
- DOI: <https://doi.org/10.5281/zenodo.8252025>
- Creator: Charlie Plumley, Cubico
- License: Creative Commons Attribution 4.0 International
- Site: Kelmarsh Wind Farm, United Kingdom
- Turbines: six Senvion MM92 units
- Nominal farm capacity: 12.3 MW
- Sampling: ten-minute SCADA statistics
- Current record coverage: 2016 to the end of 2022

The source record also contains event data, turbine metadata, signal mappings, and selected grid or substation measurements.

## Prepared project table

The notebooks consume a unified table named:

```text
data/processed/Turbines_dataset.csv
```

The prepared table was produced by cleaning and combining the original turbine-level files. It contains six turbine identifiers and a common multivariate schema. The exact input feature selection used for training is recorded in the forecasting and explainability notebooks and in each TinyML `firmware_metadata.json` file.

Required columns include `Turbine_ID` and `Power (kW)`. The forecasting configuration uses 30 available features, including wind measurements, turbine controls, temperatures, rotational speeds, electrical measurements, mechanical signals, and cyclic time encodings.

## Obtain the prepared table

If the Kaggle command-line client is installed and authenticated, run from the repository root:

```bash
kaggle datasets download -d abdennouralouach/turbine-dataset -p data/processed --unzip
```

Confirm that the resulting CSV is named `Turbines_dataset.csv`. The notebooks also recognise the same Kaggle dataset when executed in a Kaggle environment.

## Prepare from the original source

When rebuilding the unified table from Zenodo, preserve the following principles:

1. Download the SCADA archives and the official signal mapping from the same Zenodo release.
2. Standardise signal names before concatenation and retain the original timestamp and turbine identity.
3. Parse timestamps explicitly, remove exact duplicate rows, replace infinite values with missing values, and discard rows without a power target.
4. Sort observations chronologically inside each turbine.
5. Generate cyclic hour and day-of-year features only from the timestamp.
6. Do not fit imputers or scalers on validation or test observations.
7. Create look-back windows independently for each turbine so that no sequence crosses a turbine boundary.

The original archive contains more signals and a longer record than the compact modelling table. A rebuilt table must therefore be checked against the feature list in `notebooks/02_forecasting_and_uq.ipynb` before model reuse.

## Data governance

Do not commit raw or processed SCADA files to this repository. The `.gitignore` excludes common data formats under `data/raw` and `data/processed`. Keep the dataset citation and license notice in any derived publication or redistributed data product.
