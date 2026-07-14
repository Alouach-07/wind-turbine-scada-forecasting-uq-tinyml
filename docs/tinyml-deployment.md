# TinyML deployment guide

## Why distillation is required

The original XGBoost + FastKAN-UQ pipeline combines an 800-tree XGBoost model with a PyTorch FastKAN uncertainty head. The GRU + FastKAN-UQ pipeline contains PyTorch recurrent operations and custom radial-basis FastKAN layers. These operators are not directly supported by the standard TensorFlow Lite Micro runtime used for small microcontrollers.

Two model-specific students were therefore trained by knowledge distillation. This is an architectural replacement, not a bit-level conversion of the original teachers.

## Student interface

Both students use:

```text
Input:  int8[1, 720]
Graph:  Dense(96) -> ReLU -> Dense(48) -> ReLU -> Dense(2)
Output: int8[1, 2]
```

The 720 inputs represent 24 consecutive time steps with 30 features per step, flattened in time-major order. Feature ordering and scaling constants are stored in `firmware_metadata.json` and `firmware_constants.h`.

The two outputs are the scaled predictive mean and log-variance. The wrapper dequantizes them, restores target units, computes the predictive standard deviation, and returns the Gaussian 95% interval.

## Package contents

Each model directory contains:

| File | Purpose |
|---|---|
| `model_int8.tflite` | Fully INT8 TensorFlow Lite flatbuffer |
| `model_data.h` | Model serialized as a constant C byte array |
| `firmware_constants.h` | Feature scaling and output reconstruction constants |
| `tinyml_inference.h/.cc` | TensorFlow Lite Micro inference wrapper |
| `arduino_example.ino` | Minimal Arduino-style integration example |
| `firmware_metadata.json` | Feature order, scaler values, and quantization metadata |
| `metrics.json` | Teacher fidelity and held-out evaluation metrics |
| `student_float.keras` | Floating-point student retained for audit or retraining |

The `scripts` directory contains teacher-target export, student training, and firmware generation utilities.

## Memory and operator requirements

Each TFLite flatbuffer is 80,056 bytes. The reference wrapper reserves a 64 KiB tensor arena and registers only the fully connected operator because ReLU is fused. The final arena requirement is runtime- and board-dependent and must be measured with `ArenaUsedBytes()` after successful allocation.

A realistic target should provide sufficient Flash for the 78.18 KiB model plus firmware and sufficient RAM for the tensor arena, input buffers, and application logic. Boards based on an ESP32-S3, STM32 with adequate memory, Arduino Nano 33 BLE Sense, or similar Cortex-M/embedded targets are plausible candidates, but compatibility must be confirmed by compilation and measurement.

## Integration sequence

1. Select either the GRU-teacher or XGBoost-teacher student package.
2. Add TensorFlow Lite Micro to the board project.
3. Compile `model_data.h`, `firmware_constants.h`, and `tinyml_inference.cc` with the application.
4. Maintain a rolling buffer of 24 SCADA observations in the exact metadata feature order.
5. Call the wrapper to scale, quantize, invoke, dequantize, and reconstruct the UQ outputs.
6. Check return codes, interval bounds, and tensor-arena use.
7. Benchmark latency, Flash, RAM, and energy on the actual target.
8. Recalibrate or retrain if deployment coverage differs from the offline validation.

## UQ limitation

The embedded output approximates the heteroscedastic variance head of each teacher with dropout disabled. It does not preserve the epistemic component obtained from repeated Monte Carlo dropout passes. The resulting interval remains useful as a low-cost conditional uncertainty estimate, but it must not be described as the complete teacher uncertainty distribution.
