#include "tinyml_inference.h"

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
