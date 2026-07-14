# Two distilled TinyML forecasting models

This package contains two fully integer-quantized TensorFlow Lite models:

1. `xgboost_fastkan_uq_tinyml`: distilled from the saved XGBoost + FastKAN-UQ teacher.
2. `gru_fastkan_uq_tinyml`: distilled from the saved GRU + FastKAN-UQ teacher.

## What "distilled" means

These models are not direct conversions of the original operators. TensorFlow Lite Micro does not natively execute the saved 800-tree XGBoost model, PyTorch GRU, or custom FastKAN radial-basis layers. A compact `Dense(96)-ReLU-Dense(48)-ReLU-Dense(2)` student was trained for each teacher. The student receives the same flattened 24 x 30 SCADA window and approximates the teacher's predictive mean and log-variance.

The teacher targets were generated with dropout disabled. The embedded variance therefore approximates the aleatoric variance head; it does not include the additional epistemic variance obtained from repeated MC-dropout passes.

## Shared embedded interface

Both TFLite files have an INT8 input tensor of shape `[1, 720]`, an INT8 output tensor of shape `[1, 2]`, and only three `FULLY_CONNECTED` operations. ReLU activations are fused into the fully connected operators. The firmware wrapper returns the mean power, predictive standard deviation, and a Gaussian 95% interval.

The 720 inputs must contain 24 consecutive SCADA rows in time-major order, with 30 features per row in the exact order recorded in `firmware_metadata.json`.

## Main files in each folder

- `model_int8.tflite`: fully INT8 TensorFlow Lite model.
- `model_data.h`: firmware-ready C byte array.
- `firmware_constants.h`: preprocessing and output reconstruction constants.
- `tinyml_inference.h/.cc`: TensorFlow Lite Micro wrapper.
- `arduino_example.ino`: minimal Arduino-style integration example.
- `firmware_metadata.json`: feature order, scalers, and quantization parameters.
- `metrics.json`: teacher fidelity and test metrics.
- `student_float.keras`: floating-point student retained for audit and retraining.

## Validation summary

Each TFLite model is 80,056 bytes. For XGBoost + FastKAN-UQ, the INT8 student's mean has correlation 0.9867 with the teacher and the standard deviation has correlation 0.9909. For GRU + FastKAN-UQ, the corresponding correlations are 0.9869 and 0.9463. These figures are measured on 2,500 held-out windows.

The firmware code has not been compiled against a specific board support package, and physical latency, arena usage, energy, and Flash measurements remain to be obtained on the target microcontroller.
