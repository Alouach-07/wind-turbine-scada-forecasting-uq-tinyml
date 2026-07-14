# Contributing

Contributions that improve reproducibility, calibration, embedded portability, documentation, or validation on additional wind farms are welcome.

Before proposing a change:

1. Open an issue describing the motivation and the expected scientific or engineering benefit.
2. Create a focused branch and avoid committing raw SCADA data, credentials, local paths, or generated archives.
3. Preserve chronological splitting and training-only preprocessing when changing the data pipeline.
4. Report both point and probabilistic metrics when modifying an uncertainty-aware model.
5. Run `python scripts/validate_repository.py` before submitting a pull request.

Model-performance changes should include the random seed, data partition, relevant hyperparameters, and a comparison against the preserved result tables. Embedded changes should report the board, toolchain, TFLite Micro revision, Flash usage, RAM usage, latency, and measurement procedure.
