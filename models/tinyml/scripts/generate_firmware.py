import argparse
import json
from pathlib import Path


HEADER = r'''#pragma once

#include <cstddef>

struct TinyMlUqOutput {
  float mean_kw;
  float sigma_kw;
  float lower_95_kw;
  float upper_95_kw;
};

class DistilledFastKanUqTinyMl {
 public:
  bool Begin();
  bool Predict(const float raw_window[720], TinyMlUqOutput* output);
  size_t ArenaUsedBytes() const;
};
'''


SOURCE_TEMPLATE = r'''#include "tinyml_inference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "firmware_constants.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
constexpr int kTensorArenaSize = 64 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output_tensor = nullptr;
size_t arena_used = 0;
using Resolver = tflite::MicroMutableOpResolver<1>;
Resolver resolver;

int8_t Quantize(float value, float scale, int zero_point) {
  const int q = static_cast<int>(std::round(value / scale)) + zero_point;
  return static_cast<int8_t>(std::max(-128, std::min(127, q)));
}

float Dequantize(int8_t value, float scale, int zero_point) {
  return (static_cast<int>(value) - zero_point) * scale;
}
}  // namespace

bool DistilledFastKanUqTinyMl::Begin() {
  model = tflite::GetModel(kModelData);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;
  if (resolver.AddFullyConnected() != kTfLiteOk) return false;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) return false;
  input = interpreter->input(0);
  output_tensor = interpreter->output(0);
  if (input->type != kTfLiteInt8 || output_tensor->type != kTfLiteInt8) return false;
  if (input->bytes != 720 || output_tensor->bytes != 2) return false;
  arena_used = interpreter->arena_used_bytes();
  return true;
}

bool DistilledFastKanUqTinyMl::Predict(
    const float raw_window[720], TinyMlUqOutput* result) {
  if (!interpreter || !result) return false;
  for (int i = 0; i < 720; ++i) {
    const int feature = i % 30;
    const float scaled = (raw_window[i] - kXMean[feature]) / kXScale[feature];
    input->data.int8[i] = Quantize(scaled, input->params.scale,
                                  input->params.zero_point);
  }
  if (interpreter->Invoke() != kTfLiteOk) return false;
  const float z_mean = Dequantize(output_tensor->data.int8[0],
                                  output_tensor->params.scale,
                                  output_tensor->params.zero_point);
  const float z_logvar = Dequantize(output_tensor->data.int8[1],
                                    output_tensor->params.scale,
                                    output_tensor->params.zero_point);
  const float mean_scaled = z_mean * kTargetScale[0] + kTargetCenter[0];
  float logvar_scaled = z_logvar * kTargetScale[1] + kTargetCenter[1];
  logvar_scaled = std::max(-8.0f, std::min(5.0f, logvar_scaled));
  result->mean_kw = mean_scaled * kYScale + kYMean;
  result->sigma_kw = std::exp(0.5f * logvar_scaled) * kYScale;
  result->lower_95_kw = std::max(0.0f, result->mean_kw - 1.96f * result->sigma_kw);
  result->upper_95_kw = result->mean_kw + 1.96f * result->sigma_kw;
  return true;
}

size_t DistilledFastKanUqTinyMl::ArenaUsedBytes() const { return arena_used; }
'''


def floats(values):
    return ", ".join(f"{float(x):.9g}f" for x in values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    args = ap.parse_args()
    folder = Path(args.folder)
    meta = json.loads((folder / "firmware_metadata.json").read_text(encoding="utf-8"))
    prefix = "xgb" if folder.name.startswith("xgboost") else "gru"
    symbol = f"g_{prefix}_fastkan_uq_student"
    model_bytes = (folder / "model_int8.tflite").read_bytes()
    lines = [", ".join(str(b) for b in model_bytes[i:i + 16])
             for i in range(0, len(model_bytes), 16)]
    body = ",\n".join(lines)
    model_header = (
        "#pragma once\n#include <cstddef>\n#include <cstdint>\n\n"
        f"alignas(16) const unsigned char {symbol}[] = {{\n{body}\n}};\n"
        f"const unsigned int {symbol}_len = {len(model_bytes)};\n"
    )
    (folder / "model_data.h").write_text(model_header, encoding="utf-8")
    constants = f'''#pragma once
#include "model_data.h"

#define kModelData {symbol}
constexpr int kInputDimension = 720;
constexpr int kFeatureCount = 30;
constexpr float kXMean[30] = {{{floats(meta["x_mean"])}}};
constexpr float kXScale[30] = {{{floats(meta["x_scale"])}}};
constexpr float kTargetCenter[2] = {{{floats(meta["target_center"])}}};
constexpr float kTargetScale[2] = {{{floats(meta["target_scale"])}}};
constexpr float kYMean = {float(meta["y_mean"]):.9g}f;
constexpr float kYScale = {float(meta["y_scale"]):.9g}f;
'''
    (folder / "firmware_constants.h").write_text(constants, encoding="utf-8")
    (folder / "tinyml_inference.h").write_text(HEADER, encoding="utf-8")
    (folder / "tinyml_inference.cc").write_text(SOURCE_TEMPLATE, encoding="utf-8")
    example = r'''#include "tinyml_inference.h"

DistilledFastKanUqTinyMl model;
float scada_window[720];

void setup() {
  Serial.begin(115200);
  while (!Serial) {}
  if (!model.Begin()) {
    Serial.println("TinyML initialization failed");
    while (true) {}
  }
  Serial.print("Tensor arena used (bytes): ");
  Serial.println(model.ArenaUsedBytes());
}

void loop() {
  // Replace this placeholder with 24 ordered SCADA rows x 30 features.
  for (int i = 0; i < 720; ++i) scada_window[i] = 0.0f;
  TinyMlUqOutput prediction;
  if (model.Predict(scada_window, &prediction)) {
    Serial.print("Mean kW: "); Serial.println(prediction.mean_kw, 3);
    Serial.print("Sigma kW: "); Serial.println(prediction.sigma_kw, 3);
    Serial.print("95% interval: ["); Serial.print(prediction.lower_95_kw, 3);
    Serial.print(", "); Serial.print(prediction.upper_95_kw, 3); Serial.println("]");
  }
  delay(1000);
}
'''
    (folder / "arduino_example.ino").write_text(example, encoding="utf-8")


if __name__ == "__main__":
    main()
