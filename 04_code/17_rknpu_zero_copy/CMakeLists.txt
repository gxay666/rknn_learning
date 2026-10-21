cmake_minimum_required(VERSION 3.6)

# 1. 修改工程名称
project(rknn_zero_copy_test)

# 设置 C++ 编译选项，开启 C++11 标准
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")

# ================== 配置 RKNN API 路径 ==================
# 直接使用同级的 librknn_api 目录
set(RKNN_API_PATH ${CMAKE_SOURCE_DIR}/librknn_api)

# 根据交叉编译工具链自动判断目标架构 (aarch64 或 armhf)
if (CMAKE_C_COMPILER MATCHES "aarch64")
  set(LIB_ARCH aarch64)
else()
  set(LIB_ARCH armhf)
endif()

# 指定 RKNN 运行时库的具体路径
set(RKNN_RT_LIB ${RKNN_API_PATH}/${LIB_ARCH}/librknnrt.so)

# 添加 RKNN 的头文件路径
include_directories(${RKNN_API_PATH}/include)


# ================== 配置 OpenCV 路径 ==================
# 根据上面判断出的架构，指向同级 3rdparty 目录下对应的 OpenCV cmake 配置文件
if(LIB_ARCH STREQUAL "armhf")
  set(OpenCV_DIR ${CMAKE_SOURCE_DIR}/3rdparty/opencv/opencv-linux-armhf/share/OpenCV)
else()
  set(OpenCV_DIR ${CMAKE_SOURCE_DIR}/3rdparty/opencv/opencv-linux-aarch64/share/OpenCV)
endif()
# 查找并加载 OpenCV 库
find_package(OpenCV REQUIRED)

# ==================================================
# 添加 stb_image 头文件搜索路径
# 因为代码里 #include "stb/stb_image.h"，所以要包含到 3rdparty 目录
include_directories(${CMAKE_SOURCE_DIR}/3rdparty)
# ==================================================


# ================== 生成可执行程序 ==================
# 设置运行时库的加载路径
set(CMAKE_INSTALL_RPATH "lib")

# 2. 修改生成的可执行程序名称
add_executable(rknn_zero_copy_test
        src/main.cc
)

# 链接 RKNN 库和 OpenCV 库
target_link_libraries(rknn_zero_copy_test
	${RKNN_RT_LIB}
	${OpenCV_LIBS}
)


# ================== 安装配置 ==================
# 设置安装目录的前缀（这里也会自动变成 rknn_zero_copy_test_Linux）
set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/install/rknn_zero_copy_test_${CMAKE_SYSTEM_NAME})

# 安装编译好的可执行程序
install(TARGETS rknn_zero_copy_test DESTINATION ./)
# 安装模型文件
install(DIRECTORY model/${TARGET_SOC} DESTINATION ./model)
# 安装目录下的所有 jpg 测试图片
file(GLOB IMAGE_FILES "model/*.jpg")
install(FILES ${IMAGE_FILES} DESTINATION ./model/)
# 安装 RKNN 的运行时动态库 (.so)
install(PROGRAMS ${RKNN_RT_LIB} DESTINATION lib)