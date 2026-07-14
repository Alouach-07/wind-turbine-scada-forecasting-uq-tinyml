#pragma once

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
