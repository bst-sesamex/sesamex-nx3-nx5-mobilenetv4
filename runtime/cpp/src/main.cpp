// MobileNet classification demo: preprocess -> BSNN run+wait -> top-5 decode -> draw.
// Usage: mobilenet_cls -m <model.meta> -i <image> -o <result.jpg> [--labels <txt>] [-w 10] [-l 50]
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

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
  std::string image_path = "../../test_data/sample.jpg";
  std::string model_path = "../../model/c1200/mobilenetv2-cls-c1200/mobilenetv2-cls.meta";
  std::string output_path = "../../test_data/mobilenetv2-cls_inferresult.jpg";
  std::string labels_path = "../../test_data/imagenet_classes.txt";
  int warmup = 10;
  int loops = 50;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-i" && i + 1 < argc) image_path = argv[++i];
    else if (arg == "-m" && i + 1 < argc) model_path = argv[++i];
    else if (arg == "-o" && i + 1 < argc) output_path = argv[++i];
    else if (arg == "--labels" && i + 1 < argc) labels_path = argv[++i];
    else if (arg == "-w" && i + 1 < argc) warmup = std::max(0, std::stoi(argv[++i]));
    else if (arg == "-l" && i + 1 < argc) loops = std::max(1, std::stoi(argv[++i]));
  }

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "cannot read image: " << image_path << std::endl;
    return 2;
  }

  InferenceWorker worker(model_path);
  if (!worker.valid()) {
    std::cerr << "model initialization failed: " << model_path << std::endl;
    return 4;
  }
  if (worker.input_scale() <= 0.0f) {
    std::cerr << "model input is not quantized as expected" << std::endl;
    return 4;
  }

  MobilenetClsProcessor processor;
  processor.load_labels(labels_path);
  processor.configure(model_path);
  processor.set_input_scale(worker.input_scale());

  std::vector<uint8_t> input;
  InferenceOutput output;
  std::vector<ClsPrediction> preds;
  std::vector<double> pre_ms, inf_ms, post_ms, total_ms;
  Timing timer;
  for (int it = 0; it < warmup + loops; ++it) {
    timer.start();
    if (!processor.prepare(image, input)) return 3;
    const double pre = timer.elapsed_ms();
    timer.start();
    if (!worker.run(input, output)) return 5;
    const double inf = timer.elapsed_ms();
    timer.start();
    preds = processor.decode(output.logits.data(), output.logits.size(), worker.logits_scale(), 5);
    const double post = timer.elapsed_ms();
    if (it < warmup) continue;
    pre_ms.push_back(pre);
    inf_ms.push_back(inf);
    post_ms.push_back(post);
    total_ms.push_back(pre + inf + post);
  }

  processor.draw(image, preds);
  if (!cv::imwrite(output_path, image)) {
    std::cerr << "failed to write output image: " << output_path << std::endl;
    return 6;
  }
  for (size_t i = 0; i < preds.size(); ++i) {
    std::cout << "top" << (i + 1) << ": class=" << preds[i].class_id << " ("
              << processor.label_name(preds[i].class_id) << "), prob=" << preds[i].prob << std::endl;
  }
  const double inf = median(inf_ms);
  std::cout << "frames: " << loops << " (warmup " << warmup << ")" << std::endl;
  std::cout << "preprocess_median_ms: " << median(pre_ms) << std::endl;
  std::cout << "inference_median_ms: " << inf << " (FPS " << (inf > 0 ? 1000.0 / inf : 0) << ")" << std::endl;
  std::cout << "postprocess_median_ms: " << median(post_ms) << std::endl;
  std::cout << "total_median_ms: " << median(total_ms) << std::endl;
  std::cout << "result: " << output_path << std::endl;
  return 0;
}
