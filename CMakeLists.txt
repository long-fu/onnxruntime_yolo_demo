cmake_minimum_required(VERSION 3.5.0)
project(main VERSION 0.1.0 LANGUAGES C CXX)

include_directories(
    3rdparty/onnxruntime-linux-x64-1.15.1/include
    /usr/local/include/opencv4
    src/
)

link_directories(
    3rdparty/onnxruntime-linux-x64-1.15.1/lib
    /usr/local/lib
)

add_executable(main main.cpp src/inference.cpp src/detection.cpp)
set(OpenCV_LIBRARIES opencv_imgcodecs opencv_core opencv_imgproc opencv_video opencv_videoio opencv_highgui opencv_dnn)

target_link_libraries(
    main PRIVATE onnxruntime
    ${OpenCV_LIBRARIES}
)

add_executable(v8_main v8_main.cpp )

target_link_libraries(
    v8_main PRIVATE onnxruntime
    ${OpenCV_LIBRARIES}
)
