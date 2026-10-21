#include "opencv2/core/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "rknn_api.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

using namespace std;
using namespace cv;

/*-------------------------------------------
                  Functions
-------------------------------------------*/
// 获取当前系统时间，返回微秒级时间戳，用于后续计算推理耗时
static inline int64_t getCurrentTimeUs()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000000 + tv.tv_usec;
}

// 从模型输出的概率数组中提取 TopN 个最高概率及其对应的类别索引
// pfProb: 模型输出的原始概率数组
// pfMaxProb: 用于存储找出的前N个最大概率值
// pMaxClass: 用于存储前N个最大概率对应的类别ID
// outputCount: 输出的总类别数
// topNum: 需要提取的Top数量
static int rknn_GetTopN(float* pfProb, float* pfMaxProb, uint32_t* pMaxClass, uint32_t outputCount, uint32_t topNum)
{
    uint32_t i, j;
    uint32_t top_count = outputCount > topNum ? topNum : outputCount;

    // 初始化最大概率数组为极小值，类别索引为-1
    for (i = 0; i < topNum; ++i) {
        pfMaxProb[i] = -FLT_MAX;
        pMaxClass[i] = -1;
    }

    // 双重循环遍历寻找TopN
    for (j = 0; j < top_count; j++) {
        for (i = 0; i < outputCount; i++) {
            // 如果当前类别已经在已找到的TopN中，则跳过
            if ((i == *(pMaxClass + 0)) || (i == *(pMaxClass + 1)) || (i == *(pMaxClass + 2)) || (i == *(pMaxClass + 3)) ||
                (i == *(pMaxClass + 4))) {
                continue;
            }

            // 如果当前概率大于已记录的第j个最大概率，则更新
            if (pfProb[i] > *(pfMaxProb + j)) {
                *(pfMaxProb + j) = pfProb[i];
                *(pMaxClass + j) = i;
            }
        }
    }

    return 1;
}

// 打印张量（Tensor）的属性信息，用于调试和查看模型输入输出规格
static void dump_tensor_attr(rknn_tensor_attr* attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

/*-------------------------------------------
                  Main Functions
-------------------------------------------*/
int main(int argc, char* argv[])
{
    // 检查命令行参数是否合法，至少需要传入模型路径和输入图片路径
    if (argc < 3) {
        printf("Usage:%s model_path input_path [loop_count]\n", argv[0]);
        return -1;
    }

    char* model_path = argv[1]; // 获取模型文件路径
    char* input_path = argv[2]; // 获取输入图片路径

    // 获取循环测试次数，默认为1次
    int loop_count = 1;
    if (argc > 3) {
        loop_count = atoi(argv[3]);
    }

    rknn_context ctx = 0; // 定义RKNN上下文句柄，后续所有NPU操作都依赖它

    // 初始化 RKNN 模型，加载模型文件并分配 NPU 资源
    int ret = rknn_init(&ctx, model_path, 0, 0, NULL);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    // 查询并打印 SDK 和底层驱动的当前版本信息(非必须)
    rknn_sdk_version sdk_ver;
    ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    printf("rknn_api/rknnrt version: %s, driver version: %s\n", sdk_ver.api_version, sdk_ver.drv_version);

    // 查询模型的输入和输出张量数量
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // 遍历并打印所有输入张量的属性信息
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, io_num.n_input * sizeof(rknn_tensor_attr));
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0) {
            printf("rknn_init error! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&input_attrs[i]);
    }

    // 遍历并打印所有输出张量的属性信息
    printf("output tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, io_num.n_output * sizeof(rknn_tensor_attr));
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&output_attrs[i]);
    }

    // 查询并打印模型附带的自定义字符串信息
    rknn_custom_string custom_string;
    ret = rknn_query(ctx, RKNN_QUERY_CUSTOM_STRING, &custom_string, sizeof(custom_string));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    printf("custom string: %s\n", custom_string.string);

    // 定义输入数据的默认类型和内存布局
    unsigned char*     input_data   = NULL;
    rknn_tensor_type   input_type   = RKNN_TENSOR_UINT8;
    rknn_tensor_format input_layout = RKNN_TENSOR_NHWC;

    // 根据模型要求的输入格式，获取目标宽高和通道数
    int req_height  = 0;
    int req_width   = 0;
    int req_channel = 0;

    switch (input_attrs[0].fmt) {
    case RKNN_TENSOR_NHWC:
        req_height  = input_attrs[0].dims[1];
        req_width   = input_attrs[0].dims[2];
        req_channel = input_attrs[0].dims[3];
        break;
    case RKNN_TENSOR_NCHW:
        req_height  = input_attrs[0].dims[2];
        req_width   = input_attrs[0].dims[3];
        req_channel = input_attrs[0].dims[1];
        break;
    default:
        printf("meet unsupported layout\n");
        return -1;
    }

    // 使用 OpenCV 读取原始图片
    int height  = 0;
    int width   = 0;
    int channel = 0;

    cv::Mat orig_img = imread(input_path, cv::IMREAD_COLOR);
    if (!orig_img.data) {
        printf("cv::imread %s fail!\n", input_path);
        return -1;
    }

    // 将 BGR 格式转换为 RGB 格式（Caffe模型可能不需要此步骤）
    cv::Mat orig_img_rgb;
    cv::cvtColor(orig_img, orig_img_rgb, cv::COLOR_BGR2RGB);

    // 如果图片尺寸与模型要求不符，则进行缩放（Resize）
    cv::Mat img = orig_img_rgb.clone();
    if (orig_img.cols != req_width || orig_img.rows != req_height) {
        printf("resize %d %d to %d %d\n", orig_img.cols, orig_img.rows, req_width, req_height);
        cv::resize(orig_img_rgb, img, cv::Size(req_width, req_height), 0, 0, cv::INTER_LINEAR);
    }
    input_data = img.data;
    if (!input_data) {
        return -1;
    }

    // 准备输入数据对象
    // 在通用API中，直接指向CPU内存即可，SDK内部会处理对齐和拷贝
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type  = input_type;
    inputs[0].size  = req_width * req_height * req_channel;
    inputs[0].fmt   = input_layout;
    inputs[0].buf   = input_data;

    // 开始性能测试循环
    printf("Begin perf ...\n");
    for (int i = 0; i < loop_count; ++i) {
        int64_t start_us = getCurrentTimeUs(); // 记录推理开始时间

        // 通用API通过 rknn_inputs_set 将 CPU 内存数据拷贝到 NPU 内部
        ret = rknn_inputs_set(ctx, io_num.n_input, inputs);
        if (ret < 0) {
            printf("rknn_inputs_set fail! ret=%d\n", ret);
            return -1;
        }

        // 触发 NPU 执行推理
        ret = rknn_run(ctx, NULL);
        if (ret < 0) {
            printf("rknn run error %d\n", ret);
            return -1;
        }

        // 通用API通过 rknn_outputs_get 自动申请内存并将结果从 NPU 拷贝回 CPU
        rknn_output outputs[io_num.n_output];
        memset(outputs, 0, sizeof(outputs));
        // 这里设置为1表示希望SDK自动帮我们转换数据类型（如转为FLOAT32方便计算）
        for (uint32_t j = 0; j < io_num.n_output; ++j) {
            outputs[j].want_float = 1;
        }
        
        ret = rknn_outputs_get(ctx, io_num.n_output, outputs, NULL);
        if (ret < 0) {
            printf("rknn_outputs_get fail! ret=%d\n", ret);
            return -1;
        }

        int64_t elapse_us = getCurrentTimeUs() - start_us; // 计算耗时

        // 解析输出结果，提取 Top5 类别
        uint32_t topNum = 5;
        for (uint32_t j = 0; j < io_num.n_output; j++) {
            uint32_t MaxClass[topNum];
            float    fMaxProb[topNum];
            float*   buffer    = (float*)outputs[j].buf;
            uint32_t sz        = output_attrs[j].n_elems;
            int      top_count = sz > topNum ? topNum : sz;

            // 调用 TopN 提取函数
            rknn_GetTopN(buffer, fMaxProb, MaxClass, sz, topNum);

            // 打印 TopN 结果
            printf("---- Top%d ----\n", top_count);
            for (int k = 0; k < top_count; k++) {
                printf("%8.6f - %d\n", fMaxProb[k], MaxClass[k]);
            }
        }

        // 通用API中，必须手动释放 rknn_outputs_get 分配的内存
        rknn_outputs_release(ctx, io_num.n_output, outputs);

        // 打印单次推理的耗时（毫秒）和帧率（FPS）
        printf("%4d: Elapse Time = %.2fms, FPS = %.2f\n", i, elapse_us / 1000.f, 1000.f * 1000.f / elapse_us);
    }

    // 销毁 RKNN 上下文，释放 NPU 资源
    rknn_destroy(ctx);
    return 0;
}