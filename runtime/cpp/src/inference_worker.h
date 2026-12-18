#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "bsnn_model.h"
#include "mobilenet_cls_processor.h"

struct InferenceOutput {
  std::vector<int16_t> logits;
};

class InferenceWorker {
 public:
  explicit InferenceWorker(const std::string& model_path);
  bool valid() const;
  bool run(const std::vector<uint8_t>& input, InferenceOutput& output);
  float input_scale() const;
  float logits_scale() const;

 private:
  std::vector<int16_t> logits_;
  BsnnModel model_;
};
