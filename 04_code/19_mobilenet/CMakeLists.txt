# 设置最低版本号
cmake_minimum_required(VERSION 3.11 FATAL_ERROR)

# 设置项目名称
project(rk3588-mobilenet-v2 VERSION 0.0.1 LANGUAGES CXX C) 

# 输出系统信息
message(STATUS "System: ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_VERSION}")

# 设置编译器标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置库架构
set(LIB_ARCH "aarch64")
set(DEVICE_NAME "RK3588")

# rknn_api 文件夹路径
set(RKNN_API_PATH ${CMAKE_CURRENT_SOURCE_DIR}/librknn_api)
# rknn_api include 路径
set(RKNN_API_INCLUDE_PATH ${RKNN_API_PATH}/include)
# rknn_api lib 路径
set(RKNN_API_LIB_PATH ${RKNN_API_PATH}/${LIB_ARCH}/librknnrt.so)

# 寻找OpenCV库，使用自定义的OpenCV_DIR
set(3RDPARTY_PATH ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty)
set(OpenCV_DIR ${3RDPARTY_PATH}/opencv/opencv-linux-${LIB_ARCH}/share/OpenCV)
find_package(OpenCV REQUIRED)
# 输出OpenCV信息
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")

# 用来搜索头文件的目录
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_API_INCLUDE_PATH}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# 构建目标

# 1. 构建预处理和后处理库
add_library(nn_process SHARED
            src/process/preprocess.cpp
            src/process/postprocess.cpp
)
target_link_libraries(nn_process ${OpenCV_LIBS})

# 2. 构建自定义封装API库
add_library(rknn_engine SHARED src/engine/rknn_engine.cpp) 
# 注意：这里链接了 rknn_api 和 nn_process (如果 engine 里用到了 process 的话，建议加上)
target_link_libraries(rknn_engine
    ${RKNN_API_LIB_PATH}
    nn_process 
)

# 3. 测试自定义封装API (可执行文件)
add_executable(rknn_engine_test src/rknn_engine_test.cpp)

# 链接库
target_link_libraries(rknn_engine_test
        rknn_engine
        nn_process
)

# 安装配置 
# 1. 设置安装前缀：指向 install/项目名
# 例如：.../18_mobilenet/install/rk3588-demo
set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/install/${PROJECT_NAME})

# 2. 设置 RPATH
# 可执行文件在根目录，库在 lib 目录，所以是 $ORIGIN/lib
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
set(CMAKE_INSTALL_RPATH "$ORIGIN/lib")

# 3. 安装规则

# 安装可执行文件 -> 到根目录 (.)
install(TARGETS rknn_engine_test DESTINATION .)

# 安装自定义生成的库 (nn_process, rknn_engine) -> 到 lib 目录
install(TARGETS nn_process rknn_engine DESTINATION lib)

# 安装第三方库 (rknn_api) -> 到 lib 目录
install(FILES ${RKNN_API_LIB_PATH} DESTINATION lib)

# 安装模型/图片资源 -> 到 model 目录
# 注意：请确保你的工程里有 weights 和 images 文件夹，否则会报错
# 如果没有，可以注释掉下面两行，或者改成你实际的模型路径
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/weights/)
    install(DIRECTORY weights/ DESTINATION model)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/images/)
    install(DIRECTORY images/ DESTINATION model)
endif()