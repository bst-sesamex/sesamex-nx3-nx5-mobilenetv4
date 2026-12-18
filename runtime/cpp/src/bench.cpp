// Batch tool over an image list: per-frame timing medians and top-5 dump for accuracy.
// Usage: mobilenet_cls_bench -m <.meta> --list <image list> [-w 10] [--dump <top5.txt>]
// Each dump line: <image path> <top1> <top2> <top3> <top4> <top5>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "mobilenet_cls_processor.h"
#include "inference_worker.h"
#include "timing.h"

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  std::string model_path, list_path, dump_path;
  int warmup = 10;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-m" && i + 1 < argc) model_path = argv[++i];
    else if (arg == "--list" && i + 1 < argc) list_path = argv[++i];
    else if (arg == "--dump" && i + 1 < argc) dump_path = argv[++i];
    else if (arg == "-w" && i + 1 < argc) warmup = std::stoi(argv[++i]);
  }
  if (model_path.empty() || list_path.empty()) {
    std::cerr << "usage: mobilenet_cls_bench -m <.meta> --list <image list> [-w 10] [--dump top5.txt]" << std::endl;
    return 1;
  }
  std::vector<std::string> images;
  {
    std::ifstream in(list_path);
    std::string line;
    while (std::getline(in, line))
      if (!line.empty()) images.push_back(line);
  }
  InferenceWorker worker(model_path);
  if (!worker.valid() || worker.input_scale() <= 0.0f) {
    std::cerr << "model initialization failed" << std::endl;
    return 4;
  }
  MobilenetClsProcessor processor;
  processor.configure(model_path);
  processor.set_input_scale(worker.input_scale());
  std::ofstream dump;
  if (!dump_path.empty()) dump.open(dump_path);

  Timing timer;
  std::vector<double> pre_ms, inf_ms, post_ms, total_ms;
  std::vector<uint8_t> input;
  InferenceOutput output;
  for (size_t i = 0; i < images.size(); ++i) {
    cv::Mat image = cv::imread(images[i]);
    if (image.empty()) {
      std::cerr << "cannot read " << images[i] << std::endl;
      return 2;
    }
    timer.start();
    if (!processor.prepare(image, input)) return 3;
    const double pre = timer.elapsed_ms();
    timer.start();
    if (!worker.run(input, output)) return 5;
    const double inf = timer.elapsed_ms();
    timer.start();
    const auto preds = processor.decode(output.logits.data(), output.logits.size(), worker.logits_scale(), 5);
    const double post = timer.elapsed_ms();
    if (dump.is_open()) {
      dump << images[i];
      for (const auto& p : preds) dump << ' ' << p.class_id;
      dump << '\n';
    }
    if (static_cast<int>(i) < warmup) continue;
    pre_ms.push_back(pre);
    inf_ms.push_back(inf);
    post_ms.push_back(post);
    total_ms.push_back(pre + inf + post);
  }
  std::cout << "frames: " << inf_ms.size() << std::endl;
  std::cout << "preprocess_median_ms: " << median(pre_ms) << std::endl;
  std::cout << "inference_median_ms: " << median(inf_ms) << std::endl;
  std::cout << "postprocess_median_ms: " << median(post_ms) << std::endl;
  std::cout << "total_median_ms: " << median(total_ms) << std::endl;
  return 0;
}
