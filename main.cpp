#include "inference.hpp"

void Detector(YOLO*& p) {

}

int main(){

    YOLO* yoloDetector = new YOLO;
    DL_INIT_PARAM params;
    params.rectConfidenceThreshold = 0.1;
    params.iouThreshold = 0.5;
    // params.modelPath = "/home/haoshuai/code/onnx_runtime_deo/ALL_facedet.onnx";
    params.modelPath = "/home/haoshuai/code/onnx_runtime_deo/ALL_facedet_cut.onnx";
    params.imgSize = { 640, 640 };
    params.cudaEnable = false;
    yoloDetector->CreateSession(params);
    std::vector<DL_RESULT> res;
    cv::Mat img = cv::imread("/home/haoshuai/code/onnx_runtime_deo/output.jpg");
    yoloDetector->RunSession(img, res);

    float x_factor = img.cols / static_cast<float>(640);
    float y_factor = img.rows / static_cast<float>(640);
    printf("out result %ld", res.size());
    for (size_t i = 0; i < res.size(); i++)
    {
        auto item = res[i];
        // cv::Rect box;
        // box.x = item.box.x * x_factor;
        // box.y = item.box.y * y_factor;
        // box.width = item.box.width * x_factor;
        // box.height = item.box.height * y_factor;
        cv::rectangle(img,item.box,{0,255,0}, 2);

        for (size_t j = 0; j < item.keyPoints.size(); j++)
        {
            cv::circle(img, item.keyPoints[j], 4, {0,255,0},cv::LINE_4, 1);
        }
        

    }
    cv::imwrite("text_onnxruntime.jpg", img);

    return 0;
} 