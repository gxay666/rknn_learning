/*-------------------------------------------
                Includes
-------------------------------------------*/
#include "opencv2/core/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "rknn_api.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#include <fstream>
#include <iostream>

using namespace std;
using namespace cv;

/*-------------------------------------------
                  Functions
-------------------------------------------*/

/**
 * @brief 打印张量属性信息
 * 用于调试，查看模型的输入/输出维度、数据类型、量化参数等详细信息
 */
static void dump_tensor_attr(rknn_tensor_attr* attr)
{
  printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
         "zp=%d, scale=%f\n",
         attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
         attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
         get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

/**
 * @brief 从磁盘加载 RKNN 模型文件到内存
 * @param filename 模型文件路径
 * @param model_size 输出参数，返回模型文件大小
 * @return 指向模型数据的指针，失败返回 NULL
 */
static unsigned char* load_model(const char* filename, int* model_size)
{
  FILE* fp = fopen(filename, "rb");
  if (fp == nullptr) {
    printf("fopen %s fail!\n", filename);
    return NULL;
  }
  fseek(fp, 0, SEEK_END);
  int            model_len = ftell(fp);
  // 分配内存以容纳整个模型文件
  unsigned char* model     = (unsigned char*)malloc(model_len);
  fseek(fp, 0, SEEK_SET);
  if (model_len != fread(model, 1, model_len, fp)) {
    printf("fread %s fail!\n", filename);
    free(model);
    return NULL;
  }
  *model_size = model_len;
  if (fp) {
    fclose(fp);
  }
  return model;
}

/**
 * @brief 简单的 TopN 算法实现
 * 从概率数组中找出概率最大的前 topNum 个类别的索引和概率值
 * @param pfProb 原始概率数组
 * @param pfMaxProb 输出：前N个最大概率值
 * @param pMaxClass 输出：前N个最大概率对应的类别ID
 * @param outputCount 类别总数
 * @param topNum 需要获取的前N个数量
 */
static int rknn_GetTop(float* pfProb, float* pfMaxProb, uint32_t* pMaxClass, uint32_t outputCount, uint32_t topNum)
{
  uint32_t i, j;

#define MAX_TOP_NUM 20
  if (topNum > MAX_TOP_NUM)
    return 0;

  memset(pfMaxProb, 0, sizeof(float) * topNum);
  memset(pMaxClass, 0xff, sizeof(float) * topNum);

  for (j = 0; j < topNum; j++) {
    for (i = 0; i < outputCount; i++) {
      // 跳过已经被选为更高排名的类别索引
      if ((i == *(pMaxClass + 0)) || (i == *(pMaxClass + 1)) || (i == *(pMaxClass + 2)) || (i == *(pMaxClass + 3)) ||
          (i == *(pMaxClass + 4))) {
        continue;
      }

      // 如果当前概率大于第 j 大的概率，则更新
      if (pfProb[i] > *(pfMaxProb + j)) {
        *(pfMaxProb + j) = pfProb[i];
        *(pMaxClass + j) = i;
      }
    }
  }

  return 1;
}

/*-------------------------------------------
                  Main Function
-------------------------------------------*/
int main(int argc, char** argv)
{
  // 定义模型期望的输入尺寸 (MobileNetV1 通常为 224x224x3)
  const int MODEL_IN_WIDTH    = 224;
  const int MODEL_IN_HEIGHT   = 224;
  const int MODEL_IN_CHANNELS = 3;

  rknn_context ctx = 0; // RKNN 上下文句柄
  int            ret;
  int            model_len = 0;
  unsigned char* model;

  // 解析命令行参数
  const char* model_path = argv[1];
  const char* img_path   = argv[2];

  if (argc != 3) {
    printf("Usage: %s <rknn model> <image_path> \n", argv[0]);
    return -1;
  }

  // -------------------------
  // 1. 初始化 RKNN 模型
  // -------------------------

  // 加载模型文件到内存
  model = load_model(model_path, &model_len);
  // 初始化 RKNN 上下文
  // 参数3 (0) 表示不使用特定的 flag，例如 RKNN_FLAG_COLLECT_PERF_MASK 等
  ret   = rknn_init(&ctx, model, model_len, 0, NULL);
  if (ret < 0) {
    printf("rknn_init fail! ret=%d\n", ret);
    return -1;
  }


  // -------------------------
  // 2. 查询模型输入输出信息
  // -------------------------

  rknn_input_output_num io_num;
  // 获取输入输出的数量
  ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN_SUCC) {
    printf("rknn_query fail! ret=%d\n", ret);
    return -1;
  }
  printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

  // 获取并打印每个输入节点的属性 (维度、类型等)
  printf("input tensors:\n");
  rknn_tensor_attr input_attrs[io_num.n_input];
  memset(input_attrs, 0, sizeof(input_attrs));
  for (int i = 0; i < io_num.n_input; i++) {
    input_attrs[i].index = i;
    ret                  = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
    if (ret != RKNN_SUCC) {
      printf("rknn_query fail! ret=%d\n", ret);
      return -1;
    }
    dump_tensor_attr(&(input_attrs[i]));
  }

  // 获取并打印每个输出节点的属性
  printf("output tensors:\n");
  rknn_tensor_attr output_attrs[io_num.n_output];
  memset(output_attrs, 0, sizeof(output_attrs));
  for (int i = 0; i < io_num.n_output; i++) {
    output_attrs[i].index = i;
    ret                   = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
    if (ret != RKNN_SUCC) {
      printf("rknn_query fail! ret=%d\n", ret);
      return -1;
    }
    dump_tensor_attr(&(output_attrs[i]));
  }


  // -------------------------
  // 3. 图像预处理 (OpenCV)
  // -------------------------

  // 读取图片 (默认为 BGR 格式)
  cv::Mat orig_img = imread(img_path, cv::IMREAD_COLOR);
  if (!orig_img.data) {
    printf("cv::imread %s fail!\n", img_path);
    return -1;
  }

  cv::Mat orig_img_rgb;
  // 颜色空间转换：BGR -> RGB
  // 注意：RKNN 模型通常要求 RGB 输入，具体取决于训练时的配置
  cv::cvtColor(orig_img, orig_img_rgb, cv::COLOR_BGR2RGB);

  cv::Mat img = orig_img_rgb.clone();
  // 尺寸调整：如果原图尺寸与模型输入不一致，进行 Resize
  if (orig_img.cols != MODEL_IN_WIDTH || orig_img.rows != MODEL_IN_HEIGHT) {
    printf("resize %d %d to %d %d\n", orig_img.cols, orig_img.rows, MODEL_IN_WIDTH, MODEL_IN_HEIGHT);
    cv::resize(orig_img_rgb, img, cv::Size(MODEL_IN_WIDTH, MODEL_IN_HEIGHT), 0, 0, cv::INTER_LINEAR);
  }


  // -------------------------
  // 4. 设置输入数据
  // -------------------------

  rknn_input inputs[1];
  memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  // 设置输入数据类型为 UINT8 (对应 OpenCV Mat 的数据类型)
  inputs[0].type  = RKNN_TENSOR_UINT8;
  // 计算输入 buffer 的大小
  inputs[0].size  = img.cols * img.rows * img.channels() * sizeof(uint8_t);
  // 设置输入格式为 NHWC (Height, Width, Channel)，这是 OpenCV Mat 的默认内存布局
  inputs[0].fmt   = RKNN_TENSOR_NHWC;
  // 指向图像数据的指针
  inputs[0].buf   = img.data;

  // 将输入数据设置到 RKNN 上下文中
  ret = rknn_inputs_set(ctx, io_num.n_input, inputs);
  if (ret < 0) {
    printf("rknn_input_set fail! ret=%d\n", ret);
    return -1;
  }

  // -------------------------
  // 5. 执行推理
  // -------------------------
  printf("rknn_run\n");
  // 运行模型推理，第二个参数为保留参数，设为 nullptr
  ret = rknn_run(ctx, nullptr);
  if (ret < 0) {
    printf("rknn_run fail! ret=%d\n", ret);
    return -1;
  }

  // -------------------------
  // 6. 获取输出结果
  // -------------------------
  rknn_output outputs[1];
  memset(outputs, 0, sizeof(outputs));
  // 设置为 1，表示希望 SDK 将输出自动反量化并转换为 float 类型，方便后续处理
  outputs[0].want_float = 1;

  // 获取推理结果
  ret                   = rknn_outputs_get(ctx, 1, outputs, NULL);
  if (ret < 0) {
    printf("rknn_outputs_get fail! ret=%d\n", ret);
    return -1;
  }

  // -------------------------
  // 7. 后处理 (Post Process)
  // -------------------------
  for (int i = 0; i < io_num.n_output; i++) {
    uint32_t MaxClass[5]; // 存储 Top5 的类别 ID
    float    fMaxProb[5]; // 存储 Top5 的概率值
    // 获取输出 Buffer 指针 (因为 want_float=1，所以强转为 float*)
    float*   buffer = (float*)outputs[i].buf;
    // 计算元素个数 (总字节数 / 单个 float 字节数)
    uint32_t sz     = outputs[i].size / 4;

    // 计算 Top5
    rknn_GetTop(buffer, fMaxProb, MaxClass, sz, 5);

    printf(" --- Top5 ---\n");
    for (int i = 0; i < 5; i++) {
      printf("%3d: %8.6f\n", MaxClass[i], fMaxProb[i]);
    }
  }

  // 释放输出 buffer 占用的内存
  rknn_outputs_release(ctx, 1, outputs);

  // -------------------------
  // 8. 资源释放
  // -------------------------
  if (ctx > 0)
  {
    rknn_destroy(ctx); // 销毁 RKNN 上下文
  }
  if (model) {
    free(model); // 释放加载的模型文件内存
  }
  return 0;
}