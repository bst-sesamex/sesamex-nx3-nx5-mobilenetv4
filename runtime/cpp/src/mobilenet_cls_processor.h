#pragma once
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

struct ClsPrediction {
  int class_id;
  float prob;
  float logit;
};

class MobilenetClsProcessor {
 public:
  static constexpr int kClasses = 1000;
  static constexpr int kInputPixelStride = 3;
  static constexpr int kMaxSize = 384;  // mobilenetv4-large
  static constexpr size_t kMaxInputBytes = kMaxSize * kMaxSize * kInputPixelStride;

  bool load_labels(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    labels_.clear();
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      labels_.push_back(line);
    }
    return !labels_.empty();
  }

  std::string label_name(int class_id) const {
    if (class_id >= 0 && static_cast<size_t>(class_id) < labels_.size()) {
      return labels_[class_id];
    }
    return "class_" + std::to_string(class_id);
  }

  // Preprocessing per variant (detected from the model path, e.g. ".../mobilenetv1-cls.meta"):
  //   mobilenetv2 / v3 (torchvision): 224, short side 256, bilinear, ImageNet mean/std
  //   mobilenetv1 (timm ra4):         224, short side 256, bicubic,  mean/std 0.5
  //   mobilenetv4-small (timm):       224, short side 256, bicubic,  ImageNet mean/std
  //   mobilenetv4-medium (timm):      224, short side 236, bicubic,  ImageNet mean/std
  //   mobilenetv4-large (timm):       384, short side 404, bicubic,  ImageNet mean/std
  void configure(const std::string& model_path) {
    auto has = [&](const char* k) { return model_path.find(k) != std::string::npos; };
    if (has("mobilenetv1")) {
      for (int c = 0; c < 3; ++c) mean_[c] = std_[c] = 0.5f;
      interp_ = cv::INTER_CUBIC;
    } else if (has("mobilenetv4")) {
      interp_ = cv::INTER_CUBIC;
      if (has("mobilenetv4-medium")) resize_ = 236;
      if (has("mobilenetv4-large")) { size_ = 384; resize_ = 404; }
    }
  }

  size_t input_bytes() const { return static_cast<size_t>(size_) * size_ * kInputPixelStride; }

  void set_input_scale(float scale) {
    const float* kMean = mean_;
    const float* kStd = std_;
    for (int c = 0; c < 3; ++c)
      for (int v = 0; v < 256; ++v) {
        const float x = (v / 255.0f - kMean[c]) / kStd[c];
        long q = std::lround(std::floor(x / scale + 0.5f));
        q = std::min<long>(127, std::max<long>(-128, q));
        lut_[c][v] = static_cast<uint8_t>(static_cast<int8_t>(q));
      }
  }

  // Resize shorter side, center crop, BGR->RGB, mean/std, int8 quantize (input scale from
  // the model .meta), planar (WHD) layout.
  bool prepare(const cv::Mat& image, std::vector<uint8_t>& input) const {
    if (image.empty()) return false;
    const int kSize = size_;
    const float scale = static_cast<float>(resize_) / std::min(image.rows, image.cols);
    const int nw = static_cast<int>(std::lround(image.cols * scale));
    const int nh = static_cast<int>(std::lround(image.rows * scale));
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(nw, nh), 0, 0, interp_);
    const int x0 = (nw - kSize) / 2;
    const int y0 = (nh - kSize) / 2;
    cv::Mat crop = resized(cv::Rect(x0, y0, kSize, kSize));

    input.resize(input_bytes());
    const size_t plane = static_cast<size_t>(kSize) * kSize;
    uint8_t* r = input.data();
    uint8_t* g = r + plane;
    uint8_t* b = g + plane;
    for (int y = 0; y < kSize; ++y) {
      const uint8_t* row = crop.ptr<uint8_t>(y);
      const size_t o = static_cast<size_t>(y) * kSize;
      for (int x = 0; x < kSize; ++x) {
        b[o + x] = lut_[2][row[3 * x + 0]];
        g[o + x] = lut_[1][row[3 * x + 1]];
        r[o + x] = lut_[0][row[3 * x + 2]];
      }
    }
    return true;
  }

  std::vector<ClsPrediction> decode(const int16_t* logits_q, size_t count,
                                    float scale, int topk = 5) const {
    const int n = std::min<int>(kClasses, static_cast<int>(count));
    std::vector<float> vals(n);
    float max_v = -1e30f;
    for (int i = 0; i < n; ++i) {
      vals[i] = logits_q[i] * scale;
      max_v = std::max(max_v, vals[i]);
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n; ++i) sum_exp += std::exp(vals[i] - max_v);

    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    const int k = std::min(topk, n);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return vals[a] > vals[b]; });

    std::vector<ClsPrediction> out;
    out.reserve(k);
    for (int i = 0; i < k; ++i) {
      int c = idx[i];
      float p = static_cast<float>(std::exp(vals[c] - max_v) / sum_exp);
      out.push_back({c, p, vals[c]});
    }
    return out;
  }

  void draw(cv::Mat& image, const std::vector<ClsPrediction>& preds) const {
    const int lines = std::min<int>(3, static_cast<int>(preds.size()));
    for (int i = 0; i < lines; ++i) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "#%d %s (%.1f%%)", i + 1,
                    label_name(preds[i].class_id).c_str(), preds[i].prob * 100.0f);
      cv::putText(image, buf, cv::Point(10, 26 + i * 24),
                  cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 0), 2);
    }
  }

 private:
  std::vector<std::string> labels_;
  uint8_t lut_[3][256] = {};
  float mean_[3] = {0.485f, 0.456f, 0.406f};
  float std_[3] = {0.229f, 0.224f, 0.225f};
  int interp_ = cv::INTER_LINEAR;
  int size_ = 224;
  int resize_ = 256;
};
