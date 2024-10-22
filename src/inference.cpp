#include "inference.hpp"
#include <regex>
#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include "detection.hpp"

// void generate_bboxes_kps(const YOLO5FaceScaleParams &scale_params,
//                                     std::vector<types::BoxfWithLandmarks> &bbox_kps_collection,
//                                     float *output_ptr, float score_threshold,
//                                     float img_height, float img_width)
// {
// //   Ort::Value &output = output_tensors.at(0); // (1,n,16=4+1+10+1)
// //   auto output_dims = output_node_dims.at(0); // (1,n,16)
// //   const unsigned int num_anchors = output_dims.at(1); // n = ?
// //   const float *output_ptr = output.GetTensorMutableData<float>();

//   float r_ = scale_params.ratio;
//   int dw_ = scale_params.dw;
//   int dh_ = scale_params.dh;

//   bbox_kps_collection.clear();
//   unsigned int count = 0;
//   for (unsigned int i = 0; i < 25200; ++i)
//   {
//     const float *row_ptr = output_ptr + i * 16;
//     float obj_conf = row_ptr[4];
//     if (obj_conf < score_threshold) continue; // filter first.
//     float cls_conf = row_ptr[15];
//     if (cls_conf < score_threshold) continue; // face score.

//     // bounding box
//     const float *offsets = row_ptr;
//     float cx = offsets[0];
//     float cy = offsets[1];
//     float w = offsets[2];
//     float h = offsets[3];

//     types::BoxfWithLandmarks box_kps;
//     float x1 = ((cx - w / 2.f) - (float) dw_) / r_;
//     float y1 = ((cy - h / 2.f) - (float) dh_) / r_;
//     float x2 = ((cx + w / 2.f) - (float) dw_) / r_;
//     float y2 = ((cy + h / 2.f) - (float) dh_) / r_;
//     box_kps.box.x1 = std::max(0.f, x1);
//     box_kps.box.y1 = std::max(0.f, y1);
//     box_kps.box.x2 = std::min(img_width - 1.f, x2);
//     box_kps.box.y2 = std::min(img_height - 1.f, y2);
//     box_kps.box.score = cls_conf;
//     box_kps.box.label = 1;
//     box_kps.box.label_text = "face";
//     box_kps.box.flag = true;

//     // landmarks
//     const float *kps_offsets = row_ptr + 5;
//     for (unsigned int j = 0; j < 10; j += 2)
//     {
//       cv::Point2f kps;
//       float kps_x = (kps_offsets[j] - (float) dw_) / r_;
//       float kps_y = (kps_offsets[j + 1] - (float) dh_) / r_;
//       kps.x = std::min(std::max(0.f, kps_x), img_width - 1.f);
//       kps.y = std::min(std::max(0.f, kps_y), img_height - 1.f);
//       box_kps.landmarks.points.push_back(kps);
//     }
//     box_kps.landmarks.flag = true;
//     box_kps.flag = true;

//     bbox_kps_collection.push_back(box_kps);

//     count += 1; // limit boxes for nms.
//     if (count > max_nms)
//       break;
//   }

// #if LITEORT_DEBUG
//   std::cout << "generate_bboxes_kps num: " << bbox_kps_collection.size() << "\n";
// #endif
// }

// void YOLO5Face::nms_bboxes_kps(std::vector<types::BoxfWithLandmarks> &input,
//                                std::vector<types::BoxfWithLandmarks> &output,
//                                float iou_threshold, unsigned int topk)
// {
//   if (input.empty()) return;
//   std::sort(
//       input.begin(), input.end(),
//       [](const types::BoxfWithLandmarks &a, const types::BoxfWithLandmarks &b)
//       { return a.box.score > b.box.score; }
//   );
//   const unsigned int box_num = input.size();
//   std::vector<int> merged(box_num, 0);

//   unsigned int count = 0;
//   for (unsigned int i = 0; i < box_num; ++i)
//   {
//     if (merged[i]) continue;
//     std::vector<types::BoxfWithLandmarks> buf;

//     buf.push_back(input[i]);
//     merged[i] = 1;

//     for (unsigned int j = i + 1; j < box_num; ++j)
//     {
//       if (merged[j]) continue;

//       float iou = static_cast<float>(input[i].box.iou_of(input[j].box));

//       if (iou > iou_threshold)
//       {
//         merged[j] = 1;
//         buf.push_back(input[j]);
//       }

//     }
//     output.push_back(buf[0]);

//     // keep top k
//     count += 1;
//     if (count >= topk)
//       break;
//   }
// }

static inline float sigmoid_x(float x)
{
    return static_cast<float>(1.f / (1.f + exp(-x)));
}

// #define benchmark
#define min(a, b) (((a) < (b)) ? (a) : (b))
YOLO::YOLO()
{
}

YOLO::~YOLO()
{
    delete session;
}

#ifdef USE_CUDA
namespace Ort
{
    template <>
    struct TypeToTensorType<half>
    {
        static constexpr ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    };
}
#endif

template <typename T>
char *BlobFromImage(cv::Mat &iImg, T &iBlob)
{
    int channels = iImg.channels();
    int imgHeight = iImg.rows;
    int imgWidth = iImg.cols;

    for (int c = 0; c < channels; c++)
    {
        for (int h = 0; h < imgHeight; h++)
        {
            for (int w = 0; w < imgWidth; w++)
            {
                iBlob[c * imgWidth * imgHeight + h * imgWidth + w] = typename std::remove_pointer<T>::type(
                    (iImg.at<cv::Vec3b>(h, w)[c]) / 255.0f);
            }
        }
    }
    return RET_OK;
}
static int o_index = 0;
char *YOLO::PreProcess(cv::Mat &iImg, std::vector<int> iImgSize, cv::Mat &oImg)
{
    if (iImg.channels() == 3)
    {
        oImg = iImg.clone();
        cv::cvtColor(oImg, oImg, cv::COLOR_BGR2RGB);
    }
    else
    {
        cv::cvtColor(iImg, oImg, cv::COLOR_GRAY2RGB);
    }

    if (iImg.cols >= iImg.rows)
    {
        resizeScales = iImg.cols / (float)iImgSize.at(0);
        cv::resize(oImg, oImg, cv::Size(iImgSize.at(0), int(iImg.rows / resizeScales)));
    }
    else
    {
        resizeScales = iImg.rows / (float)iImgSize.at(0);
        cv::resize(oImg, oImg, cv::Size(int(iImg.cols / resizeScales), iImgSize.at(1)));
    }
    cv::Mat tempImg = cv::Mat::zeros(iImgSize.at(0), iImgSize.at(1), CV_8UC3);
    oImg.copyTo(tempImg(cv::Rect(0, 0, oImg.cols, oImg.rows)));
    oImg = tempImg;
    // printf("oImage %dx%d \n", oImg.cols, oImg.rows);
    // char filename[64];
    // sprintf(filename, "oImage_%d_%dx%d.jpg", o_index, oImg.cols, oImg.rows);
    // cv::imwrite(filename, oImg);
    // o_index++;
    return RET_OK;
}

char *YOLO::CreateSession(DL_INIT_PARAM &iParams)
{
    char *Ret = RET_OK;
    std::regex pattern("[\u4e00-\u9fa5]");
    bool result = std::regex_search(iParams.modelPath, pattern);
    if (result)
    {
        Ret = "[YOLO]:Your model path is error.Change your model path without chinese characters.";
        std::cout << Ret << std::endl;
        return Ret;
    }
    try
    {
        rectConfidenceThreshold = iParams.rectConfidenceThreshold;
        iouThreshold = iParams.iouThreshold;
        imgSize = iParams.imgSize;
        modelType = iParams.modelType;
        env = Ort::Env(ORT_LOGGING_LEVEL_INFO, "Yolo");
        Ort::SessionOptions sessionOption;
        sessionOption.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        sessionOption.SetIntraOpNumThreads(iParams.intraOpNumThreads);
        sessionOption.SetLogSeverityLevel(iParams.logSeverityLevel);

        const char *modelPath = iParams.modelPath.c_str();

        session = new Ort::Session(env, modelPath, sessionOption);
        Ort::AllocatorWithDefaultOptions allocator;
        size_t inputNodesNum = session->GetInputCount();
        printf("inputNodesNum %ld\n", inputNodesNum);
        for (size_t i = 0; i < inputNodesNum; i++)
        {
            Ort::AllocatedStringPtr input_node_name = session->GetInputNameAllocated(i, allocator);
            char *temp_buf = new char[50];
            strcpy(temp_buf, input_node_name.get());
            inputNodeNames.push_back(temp_buf);
        }
        size_t OutputNodesNum = session->GetOutputCount();
        printf("OutputNodesNum %ld\n", OutputNodesNum);
        for (size_t i = 0; i < OutputNodesNum; i++)
        {
            Ort::AllocatedStringPtr output_node_name = session->GetOutputNameAllocated(i, allocator);
            char *temp_buf = new char[10];
            strcpy(temp_buf, output_node_name.get());
            outputNodeNames.push_back(temp_buf);
        }
        options = Ort::RunOptions{nullptr};
        WarmUpSession();
        return RET_OK;
    }
    catch (const std::exception &e)
    {
        const char *str1 = "[YOLO]:";
        const char *str2 = e.what();
        std::string result = std::string(str1) + std::string(str2);
        char *merged = new char[result.length() + 1];
        std::strcpy(merged, result.c_str());
        std::cout << merged << std::endl;
        delete[] merged;
        return "[YOLO]:Create session failed.";
    }
}

char *YOLO::RunSession(cv::Mat &iImg, std::vector<DL_RESULT> &oResult)
{
#ifdef benchmark
    clock_t starttime_1 = clock();
#endif // benchmark

    char *Ret = RET_OK;
    cv::Mat processedImg;
    PreProcess(iImg, imgSize, processedImg);

    float *blob = new float[processedImg.total() * 3];
    BlobFromImage(processedImg, blob);
    std::vector<int64_t> inputNodeDims = {1, 3, imgSize.at(0), imgSize.at(1)};

    TensorProcess(iImg, blob, inputNodeDims, oResult);

    return Ret;
}

template <typename N>
char *YOLO::TensorProcess(cv::Mat &iImg, N &blob, std::vector<int64_t> &inputNodeDims,
                          std::vector<DL_RESULT> &oResult)
{
    Ort::Value inputTensor = Ort::Value::CreateTensor<typename std::remove_pointer<N>::type>(
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU),
        blob,
        3 * imgSize.at(0) * imgSize.at(1),
        inputNodeDims.data(), inputNodeDims.size());
#ifdef benchmark
    clock_t starttime_2 = clock();
#endif // benchmark
    auto outputTensor = session->Run(options,
                                     inputNodeNames.data(),
                                     &inputTensor,
                                     1,
                                     outputNodeNames.data(),
                                     outputNodeNames.size());
#ifdef benchmark
    clock_t starttime_3 = clock();
#endif // benchmark

    // if (0) // one out
#ifdef benchmark
    {
        Ort::TypeInfo typeInfo = outputTensor.front().GetTypeInfo();
        auto tensor_info = typeInfo.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> outputNodeDims = tensor_info.GetShape();
        auto output = outputTensor.front().GetTensorMutableData<typename std::remove_pointer<N>::type>();

        // delete[] blob;

        int signalResultNum = outputNodeDims[1]; // 25200
        int strideNum = outputNodeDims[2];       // 16

        printf("out sharep %dx%d\n", signalResultNum, strideNum);

        // cv::Mat rawData = cv::Mat(signalResultNum, strideNum, CV_32F, output);
        // rawData = rawData.t();

        float *out_data = (float *)output;

        //--------------------------------------------------------------

        float x_factor = iImg.cols / static_cast<float>(640);
        float y_factor = iImg.rows / static_cast<float>(640);

        std::vector<float> confidences;
        std::vector<cv::Rect> boxes;
        // cv::Point2f landmarks[5];
        std::vector<std::vector<cv::Point2f>> landmarks;

        // int row_index = 0;
        for (size_t i = 0; i < signalResultNum; i++)
        {

            // printf("index %ld \n", i);
            float *pdata = (float *)out_data + i * strideNum;

            float box_score = pdata[4];

            float face_score = pdata[15];

            if (box_score > 0.25)
            {
                confidences.push_back(box_score);

                float cx = pdata[0];
                float cy = pdata[1];
                float ow = pdata[2];
                float oh = pdata[3];
                int x = static_cast<int>((cx - 0.5 * ow) * resizeScales);
                int y = static_cast<int>((cy - 0.5 * oh) * resizeScales);
                int width = static_cast<int>(ow * resizeScales);
                int height = static_cast<int>(oh * resizeScales);
                cv::Rect box;
                box.x = x;
                box.y = y;
                box.width = width;
                box.height = height;

                boxes.push_back(box);
            }
            else
            {
                continue;
            }

            // std::vector<float> landmark(10);
            // cv::Point2f landmark[5];
            std::vector<cv::Point2f> landmark;
            for (int k = 5; k < 15; k += 2)
            {
                const int ind = k - 5;
                float x = pdata[k] * resizeScales;
                float y = pdata[k + 1] * resizeScales;
                landmark.push_back({x, y});
                // landmark[ind] = cv::Point2f(x,y);
                // landmarks[]
                // landmark[ind] = (pdata[k]) * x_factor;
                // landmark[ind + 1] = (pdata[k + 1]) * y_factor;
            }

            landmarks.push_back(landmark);
        }

        // printf("face0: %ld\n", confidences.size());

        std::vector<int> indices;

        cv::dnn::NMSBoxes(boxes, confidences, 0.25, 0.45, indices);
        // std::cout << "amount of NMS indices: " << indices.size() << std::endl;

        printf("face1: %ld %ld\n", indices.size(), landmarks[indices[0]].size());

        for (size_t i = 0; i < indices.size(); ++i)
        {

            int index = indices[i];
            cv::Rect box = boxes[index];
            DL_RESULT item;

            item.classId = 0;
            item.confidence = confidences[index];

            printf("probix %f\n", item.confidence);

            item.box.x = box.x;
            item.box.y = box.y;
            item.box.width = box.width;
            item.box.height = box.height;

            for (size_t j = 0; j < landmarks[index].size(); j++)
            {
                printf("point %ld: %fx%f\n", j, landmarks[index][j].x, landmarks[index][j].y);
                item.keyPoints.push_back(landmarks[index][j]);
            }

            oResult.push_back(item);
        }
    }
#else // 3 out
    {

        std::vector<detection::Object> proposals;
        std::vector<detection::Object> objects;

        std::vector<int> stride = {8, 16, 32};
        int anchor_group;
        std::vector<float> anchor = {10, 13, 16, 30, 33, 23,
                                     30, 61, 62, 45, 59, 119,
                                     116, 90, 156, 198, 373, 326};

        float prob_threshold_u_sigmoid = -1.0f * (float)std::log((1.0f / 0.25) - 1.0f);

        for (size_t i = 0; i < 3; i++)
        {
            Ort::TypeInfo typeInfo = outputTensor[i].GetTypeInfo();
            auto tensor_info = typeInfo.GetTensorTypeAndShapeInfo();
            std::vector<int64_t> outputNodeDims = tensor_info.GetShape();
            auto output = outputTensor[i].GetTensorMutableData<typename std::remove_pointer<N>::type>();

            printf("out shape: (");
            for (size_t i = 0; i < outputNodeDims.size(); i++)
            {
                printf("%ldx", outputNodeDims[i]);
            }
            printf(")\n");

            anchor_group = i + 1;
            float *out_data = (float *)output;  
            // {8, 16, 32};
            detection::generate_proposals_yolov5_face(stride[i], anchor_group,
                                                      out_data,
                                                      0.25,
                                                      proposals,
                                                      640,
                                                      640,
                                                      anchor.data(),
                                                      3,
                                                      prob_threshold_u_sigmoid);
        }

        detection::get_out_bbox(proposals, objects, 0.45,
                                640, 640,
                                iImg.rows, iImg.cols);

        for (size_t i = 0; i < objects.size(); i++)
        {
            
            auto objc = objects[i];
            printf("obx：%f---------------------------\n", objc.prob);
            DL_RESULT item;
            item.box = objc.rect;
            item.confidence = objc.prob;
            // item.keyPoints
            for (size_t j = 0; j < 5; j++)
            {
                auto lk = objc.landmark[i];
                printf("landmark: %fx%f\n", lk.x, lk.y);
                item.keyPoints.push_back(lk);
            }
            oResult.push_back(item);
        }
        }
#endif
    return RET_OK;
}

char *YOLO::WarmUpSession()
{
    clock_t starttime_1 = clock();
    cv::Mat iImg = cv::Mat(cv::Size(imgSize.at(0), imgSize.at(1)), CV_8UC3);
    cv::Mat processedImg;
    PreProcess(iImg, imgSize, processedImg);
    float *blob = new float[iImg.total() * 3];
    BlobFromImage(processedImg, blob);
    std::vector<int64_t> YOLO_input_node_dims = {1, 3, imgSize.at(0), imgSize.at(1)};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU), blob, 3 * imgSize.at(0) * imgSize.at(1),
        YOLO_input_node_dims.data(), YOLO_input_node_dims.size());
    auto output_tensors = session->Run(options, inputNodeNames.data(), &input_tensor, 1, outputNodeNames.data(),
                                       outputNodeNames.size());
    delete[] blob;
    clock_t starttime_4 = clock();
    double post_process_time = (double)(starttime_4 - starttime_1) / CLOCKS_PER_SEC * 1000;
    if (cudaEnable)
    {
        std::cout << "[YOLO(CUDA)]: " << "Cuda warm-up cost " << post_process_time << " ms. " << std::endl;
    }

    return RET_OK;
}
