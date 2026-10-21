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
static int rknn_GetTopN(float* pfProb, float* pfMaxProb, uint32_t* pMaxClass, uint32_t outputCount, uint32_t topNum)
{
  uint32_t i, j;
  uint32_t top_count = outputCount > topNum ? topNum : outputCount;

  for (i = 0; i < topNum; ++i) {
    pfMaxProb[i] = -FLT_MAX;
    pMaxClass[i] = -1;
  }

  for (j = 0; j < top_count; j++) {
    for (i = 0; i < outputCount; i++) {
      if ((i == *(pMaxClass + 0)) || (i == *(pMaxClass + 1)) || (i == *(pMaxClass + 2)) || (i == *(pMaxClass + 3)) ||
          (i == *(pMaxClass + 4))) {
        continue;
      }

      if (pfProb[i] > *(pfMaxProb + j)) {
        *(pfMaxProb + j) = pfProb[i];
        *(pMaxClass + j) = i;
      }
    }
  }

  return 1;
}

// 打印张量属性信息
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
  if (argc < 3) {
    printf("Usage:%s model_path input_path [loop_count]\n", argv[0]);
    return -1;
  }

  char* model_path = argv[1];
  char* input_path = argv[2];

  int loop_count = 1;
  if (argc > 3) {
    loop_count = atoi(argv[3]);
  }

  rknn_context ctx = 0;

  // 【零拷贝差异】初始化方式与通用API一致，但后续内存管理完全不同
  int ret = rknn_init(&ctx, model_path, 0, 0, NULL);
  if (ret < 0) {
    printf("rknn_init fail! ret=%d\n", ret);
    return -1;
  }

  // 查询 SDK 版本
  rknn_sdk_version sdk_ver;
  ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver));
  if (ret != RKNN_SUCC) {
    printf("rknn_query fail! ret=%d\n", ret);
    return -1;
  }
  printf("rknn_api/rknnrt version: %s, driver version: %s\n", sdk_ver.api_version, sdk_ver.drv_version);

  // 查询输入输出数量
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

  // 查询自定义字符串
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

  // BGR 转 RGB
  cv::Mat orig_img_rgb;
  cv::cvtColor(orig_img, orig_img_rgb, cv::COLOR_BGR2RGB);

  // 尺寸缩放
  cv::Mat img = orig_img_rgb.clone();
  if (orig_img.cols != req_width || orig_img.rows != req_height) {
    printf("resize %d %d to %d %d\n", orig_img.cols, orig_img.rows, req_width, req_height);
    cv::resize(orig_img_rgb, img, cv::Size(req_width, req_height), 0, 0, cv::INTER_LINEAR);
  }
  input_data = img.data;
  if (!input_data) {
    return -1;
  }

  // 【零拷贝差异 1：手动创建 NPU 物理内存】
  // 通用 API 中不需要这一步，数据由 rknn_run 内部自动搬运。
  // 零拷贝模式下，必须显式调用 rknn_create_mem 在 DDR 保留区申请 NPU 可访问的物理连续内存。
  rknn_tensor_mem* input_mems[1];
  
  // 【零拷贝差异 2：强制指定 NHWC 格式与 UINT8 类型】
  // 零拷贝模式下，NPU 仅支持 NHWC 格式的 uint8 输入。
  // NPU 硬件会自动融合归一化和量化操作，因此输入必须是 uint8。
  input_attrs[0].type = input_type;
  input_attrs[0].fmt = input_layout;

  // 【零拷贝差异 3：按带步长的尺寸分配内存】
  // 注意这里使用的是 size_with_stride 而不是普通 size。
  // NPU 对内存对齐有严格要求，每一行像素末尾可能存在 Padding。
  input_mems[0] = rknn_create_mem(ctx, input_attrs[0].size_with_stride);

  // 【零拷贝差异 4：手动处理步长对齐拷贝】
  // 这是最容易踩坑的地方！如果图像宽度小于步长，必须逐行拷贝，跳过填充区域。
  // 通用 API 会在底层自动处理这个对齐，但零拷贝必须由开发者手动完成。
  width      = input_attrs[0].dims[2];
  int stride = input_attrs[0].w_stride;

  if (width == stride) {
    memcpy(input_mems[0]->virt_addr, input_data, width * input_attrs[0].dims[1] * input_attrs[0].dims[3]);
  } else {
    int height  = input_attrs[0].dims[1];
    int channel = input_attrs[0].dims[3];
    uint8_t* src_ptr = input_data;
    uint8_t* dst_ptr = (uint8_t*)input_mems[0]->virt_addr;
    int src_wc_elems = width * channel;
    int dst_wc_elems = stride * channel;
    for (int h = 0; h < height; ++h) {
      memcpy(dst_ptr, src_ptr, src_wc_elems);
      src_ptr += src_wc_elems;
      dst_ptr += dst_wc_elems;
    }
  }

  // 【零拷贝差异 5：为输出也手动分配内存】
  // 通用 API 的输出由框架自动管理，零拷贝需手动分配。
  // 这里分配 float32 是为了方便 CPU 直接读取结果进行 Top5 计算。
  rknn_tensor_mem* output_mems[io_num.n_output];
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    int output_size = output_attrs[i].n_elems * sizeof(float);
    output_mems[i]  = rknn_create_mem(ctx, output_size);
  }

  // 【零拷贝差异 6：绑定 IO 内存到上下文】
  // 通用 API 使用 rknn_inputs_set / rknn_outputs_get 传递数据指针。
  // 零拷贝模式使用 rknn_set_io_mem 将刚才手动分配的物理内存句柄绑定给 NPU。
  ret = rknn_set_io_mem(ctx, input_mems[0], &input_attrs[0]);
  if (ret < 0) {
    printf("rknn_set_io_mem fail! ret=%d\n", ret);
    return -1;
  }

  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    output_attrs[i].type = RKNN_TENSOR_FLOAT32;
    ret = rknn_set_io_mem(ctx, output_mems[i], &output_attrs[i]);
    if (ret < 0) {
      printf("rknn_set_io_mem fail! ret=%d\n", ret);
      return -1;
    }
  }

  // 开始性能测试循环
  printf("Begin perf ...\n");
  for (int i = 0; i < loop_count; ++i) {
    int64_t start_us  = getCurrentTimeUs();
    
    // 【零拷贝差异 7：rknn_run 无数据传输开销】
    // 此时数据已经在 NPU 物理内存中，run 只触发计算，没有 memcpy 延迟。
    ret               = rknn_run(ctx, NULL);
    
    int64_t elapse_us = getCurrentTimeUs() - start_us;
    if (ret < 0) {
      printf("rknn run error %d\n", ret);
      return -1;
    }
    printf("%4d: Elapse Time = %.2fms, FPS = %.2f\n", i, elapse_us / 1000.f, 1000.f * 1000.f / elapse_us);
  }

  // 解析输出结果
  uint32_t topNum = 5;
  for (uint32_t i = 0; i < io_num.n_output; i++) {
    uint32_t MaxClass[topNum];
    float    fMaxProb[topNum];
    
    // 【零拷贝差异 8：直接从绑定的输出内存读取结果】
    // 无需调用 rknn_outputs_get，结果已经在我们手动分配的 output_mems 中。
    float*   buffer    = (float*)output_mems[i]->virt_addr;
    uint32_t sz        = output_attrs[i].n_elems;
    int      top_count = sz > topNum ? topNum : sz;

    rknn_GetTopN(buffer, fMaxProb, MaxClass, sz, topNum);

    printf("---- Top%d ----\n", top_count);
    for (int j = 0; j < top_count; j++) {
      printf("%8.6f - %d\n", fMaxProb[j], MaxClass[j]);
    }
  }

  // 【零拷贝差异 9：手动销毁内存】
  // 通用 API 无需手动释放 IO 内存。零拷贝模式下，谁申请谁释放，防止 DDR 内存泄漏。
  rknn_destroy_mem(ctx, input_mems[0]);
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    rknn_destroy_mem(ctx, output_mems[i]);
  }

  // 销毁 RKNN 上下文
  rknn_destroy(ctx);
  return 0;
}