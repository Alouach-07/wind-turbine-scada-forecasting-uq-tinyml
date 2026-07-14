#include "tinyml_inference.h"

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
