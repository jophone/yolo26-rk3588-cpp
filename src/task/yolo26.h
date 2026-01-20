#ifndef RK3588_DEMO_YOLO26_CUSTOM_H
#define RK3588_DEMO_YOLO26_CUSTOM_H

#include "engine/engine.h"

#include <memory>

#include <opencv2/opencv.hpp>
#include "process/preprocess.h"
#include "types/yolo_datatype.h"

class Yolo26
{
public:
    Yolo26();
    ~Yolo26();

    nn_error_e LoadModel(const char *model_path);

    nn_error_e Run(const cv::Mat &img, std::vector<Detection> &objects);
    nn_error_e RunWithTiming(const cv::Mat &img, std::vector<Detection> &objects, struct YoloTiming &timing);

private:
    nn_error_e Preprocess(const cv::Mat &img, cv::Mat &image_letterbox);
    nn_error_e Inference();
    nn_error_e Postprocess(const cv::Mat &img, std::vector<Detection> &objects);

    bool ready_;
    LetterBoxInfo letterbox_info_;
    tensor_data_s input_tensor_;
    std::vector<tensor_data_s> output_tensors_;
    bool want_float_;
    std::vector<int32_t> out_zps_;
    std::vector<float> out_scales_;
    std::shared_ptr<NNEngine> engine_;
    int output_head_num_ = 6;
};

struct YoloTiming
{
    double preprocess_ms{0.0};
    double inference_ms{0.0};
    double postprocess_ms{0.0};
};

#endif // RK3588_DEMO_YOLO26_CUSTOM_H
