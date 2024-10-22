#include <string>
#include <vector>
#include <cstdio>
#include <opencv2/opencv.hpp>
#include "onnxruntime_cxx_api.h"

using namespace cv;
using namespace std;

int main(int argc, char **argv)
{
    std::vector<std::string> labels = {"person",
                                       "bicycle",
                                       "car",
                                       "motorcycle",
                                       "airplane",
                                       "bus",
                                       "train",
                                       "truck",
                                       "boat",
                                       "traffic light",
                                       "fire hydrant",
                                       "stop sign",
                                       "parking meter",
                                       "bench",
                                       "bird",
                                       "cat",
                                       "dog",
                                       "horse",
                                       "sheep",
                                       "cow",
                                       "elephant",
                                       "bear",
                                       "zebra",
                                       "giraffe",
                                       "backpack",
                                       "umbrella",
                                       "handbag",
                                       "tie",
                                       "suitcase",
                                       "frisbee",
                                       "skis",
                                       "snowboard",
                                       "sports ball",
                                       "kite",
                                       "baseball bat",
                                       "baseball glove",
                                       "skateboard",
                                       "surfboard",
                                       "tennis racket",
                                       "bottle",
                                       "wine glass",
                                       "cup",
                                       "fork",
                                       "knife",
                                       "spoon",
                                       "bowl",
                                       "banana",
                                       "apple",
                                       "sandwich",
                                       "orange",
                                       "broccoli",
                                       "carrot",
                                       "hot dog",
                                       "pizza",
                                       "donut",
                                       "cake",
                                       "chair",
                                       "couch",
                                       "potted plant",
                                       "bed",
                                       "dining table",
                                       "toilet",
                                       "tv",
                                       "laptop",
                                       "mouse",
                                       "remote",
                                       "keyboard",
                                       "cell phone",
                                       "microwave",
                                       "oven",
                                       "toaster",
                                       "sink",
                                       "refrigerator",
                                       "book",
                                       "clock",
                                       "vase",
                                       "scissors",
                                       "teddy bear",
                                       "hair drier",
                                       "toothbrush"};
    cv::Mat frame = cv::imread("/home/haoshuai/code/onnx_runtime_deo/output.jpg");
    int ih = frame.rows;
    int iw = frame.cols;

    // 创建InferSession, 查询支持硬件设备
    // GPU Mode, 0 - gpu device id
    std::string onnxpath = "/home/haoshuai/code/onnx_runtime_deo/yolov8s.onnx";
    // std::string modelPath = std::wstring(onnxpath.begin(), onnxpath.end());
    Ort::SessionOptions session_options;
    Ort::Env env = Ort::Env(ORT_LOGGING_LEVEL_ERROR, "yolov8-onnx");

    session_options.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
    // std::cout << "onnxruntime inference try to use GPU Device" << std::endl;
    // OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 0);
    Ort::Session session_(env, onnxpath.c_str(), session_options);

    std::vector<const char *> input_node_names;
    std::vector<const char *> output_node_names;

    size_t numInputNodes = session_.GetInputCount();
    size_t numOutputNodes = session_.GetOutputCount();
    Ort::AllocatorWithDefaultOptions allocator;
    input_node_names.reserve(numInputNodes);

    // 获取输入信息
    int input_w = 0;
    int input_h = 0;
    for (int i = 0; i < numInputNodes; i++)
    {
        auto input_name = session_.GetInputNameAllocated(i, allocator);
        char *temp_buf = new char[50];
        strcpy(temp_buf, input_name.get());
        input_node_names.push_back(temp_buf);

        Ort::TypeInfo input_type_info = session_.GetInputTypeInfo(i);
        auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
        auto input_dims = input_tensor_info.GetShape();
        input_w = input_dims[3];
        input_h = input_dims[2];
        std::cout << "input format: NxCxHxW = " << input_dims[0] << "x" << input_dims[1] << "x" << input_dims[2] << "x" << input_dims[3] << std::endl;
    }

    // 获取输出信息
    int output_h = 0;
    int output_w = 0;
    Ort::TypeInfo output_type_info = session_.GetOutputTypeInfo(0);
    auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
    auto output_dims = output_tensor_info.GetShape();
    output_h = output_dims[1]; // 84
    output_w = output_dims[2]; // 8400
    std::cout << "output format : HxW = " << output_dims[1] << "x" << output_dims[2] << std::endl;
    for (int i = 0; i < numOutputNodes; i++)
    {
        auto out_name = session_.GetOutputNameAllocated(i, allocator);
        char *temp_buf = new char[10];
        strcpy(temp_buf, out_name.get());
        output_node_names.push_back(temp_buf);
    }
    // std::cout << "input: " << input_node_names[0] << " output: " << output_node_names[0] << std::endl;
    printf("input: %s, outpit %s \n", input_node_names[0], output_node_names[0]);
    // format frame
    int64 start = cv::getTickCount();
    int w = frame.cols;
    int h = frame.rows;
    int _max = std::max(h, w);
    cv::Mat image = cv::Mat::zeros(cv::Size(_max, _max), CV_8UC3);
    cv::Rect roi(0, 0, w, h);
    frame.copyTo(image(roi));

    // fix bug, boxes consistence!
    float x_factor = image.cols / static_cast<float>(input_w);
    float y_factor = image.rows / static_cast<float>(input_h);

    cv::Mat blob = cv::dnn::blobFromImage(image, 1 / 255.0, cv::Size(input_w, input_h), cv::Scalar(0, 0, 0), true, false);
    size_t tpixels = input_h * input_w * 3;
    std::array<int64_t, 4> input_shape_info{1, 3, input_h, input_w};

    // set input data and inference
    auto allocator_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    Ort::Value input_tensor_ = Ort::Value::CreateTensor<float>(allocator_info, blob.ptr<float>(), tpixels, input_shape_info.data(), input_shape_info.size());

    std::vector<Ort::Value> ort_outputs;
    try
    {
        ort_outputs = session_.Run(Ort::RunOptions{nullptr}, input_node_names.data(), &input_tensor_, 1, output_node_names.data(), output_node_names.size());
    }
    catch (std::exception e)
    {
        std::cout << e.what() << std::endl;
    }

    // output data
    Ort::TypeInfo typeInfo = ort_outputs.front().GetTypeInfo();
    auto tensor_info = typeInfo.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> outputNodeDims = tensor_info.GetShape();
    
    printf("tensor_info.GetShape() %d %d %d\n", outputNodeDims[0],outputNodeDims[1],outputNodeDims[2]);

    auto output = ort_outputs.front().GetTensorMutableData<typename std::remove_pointer<float>::type>();
    
    cv::Mat dout(output_h, output_w, CV_32F, (float *)output);
    cv::Mat det_output = dout.t(); // 8400x84

    // post-process
    std::vector<cv::Rect> boxes;
    std::vector<int> classIds;
    std::vector<float> confidences;
    
    printf("out shared (%d,%d)", det_output.rows, det_output.cols);

    for (int i = 0; i < det_output.rows; i++)
    {
        cv::Mat classes_scores = det_output.row(i).colRange(4, 84);
        cv::Point classIdPoint;
        double score;
        minMaxLoc(classes_scores, 0, &score, 0, &classIdPoint);

        // 置信度 0～1之间
        if (score > 0.25)
        {
            float cx = det_output.at<float>(i, 0);
            float cy = det_output.at<float>(i, 1);
            float ow = det_output.at<float>(i, 2);
            float oh = det_output.at<float>(i, 3);
            int x = static_cast<int>((cx - 0.5 * ow) * x_factor);
            int y = static_cast<int>((cy - 0.5 * oh) * y_factor);
            int width = static_cast<int>(ow * x_factor);
            int height = static_cast<int>(oh * y_factor);
            cv::Rect box;
            box.x = x;
            box.y = y;
            box.width = width;
            box.height = height;

            boxes.push_back(box);
            classIds.push_back(classIdPoint.x);
            confidences.push_back(score);
        }
    }

    // NMS
    std::vector<int> indexes;
    cv::dnn::NMSBoxes(boxes, confidences, 0.25, 0.45, indexes);
    for (size_t i = 0; i < indexes.size(); i++)
    {
        int index = indexes[i];
        int idx = classIds[index];
        cv::rectangle(frame, boxes[index], cv::Scalar(0, 0, 255), 2, 8);
        cv::rectangle(frame, cv::Point(boxes[index].tl().x, boxes[index].tl().y - 20),
                      cv::Point(boxes[index].br().x, boxes[index].tl().y), cv::Scalar(0, 255, 255), -1);
        putText(frame, labels[idx], cv::Point(boxes[index].tl().x, boxes[index].tl().y), cv::FONT_HERSHEY_PLAIN, 2.0, cv::Scalar(255, 0, 0), 2, 8);
        cv::imshow("YOLOv8+ONNXRUNTIME 对象检测演示", frame);
    }

    // 计算FPS render it
    float t = (cv::getTickCount() - start) / static_cast<float>(cv::getTickFrequency());
    putText(frame, cv::format("FPS: %.2f", 1.0 / t), cv::Point(20, 40), cv::FONT_HERSHEY_PLAIN, 2.0, cv::Scalar(255, 0, 0), 2, 8);
    cv::imshow("YOLOv8+ONNXRUNTIME 对象检测演示", frame);
    cv::waitKey(0);

    session_options.release();
    session_.release();
    return 0;
}