# RKNN 学习笔记与示例代码

本仓库记录 RKNN（Rockchip NPU）模型转换、量化、推理与端侧部署的学习代码，基于 **RKNN-Toolkit2 2.3.2** 与 **rknpu2**。

## 目录结构

```text
04_code/
├── 01_convert_rknn_model    # RKNN 模型转换入门（ResNet18）
├── 02_resnet18_convert      # 基于配置文件完成 ResNet18 转换
├── 03_rknn_inference        # RKNN-Toolkit2 推理
├── 04_accuracy_analysis     # 精度分析（逐层比对）
├── 05_hybrid_quantization   # 混合量化
├── 06_eval_perf             # 性能评估
├── 07_eval_memory           # 内存评估
├── 08_model_pruning         # 模型剪枝（MobileNet）
├── 09_rknn_encrypted        # 加密 RKNN 模型
├── 10_multi_batch           # 多 Batch 推理
├── 11_multi_input           # 多输入模型
├── 12_dynamic_shape         # 动态 Shape
├── 13_onnx_edit             # ONNX 模型编辑
├── 14_codegen               # rknn.codegen 生成 C++ 推理 Demo
├── 15_rknn-toolkit-lite2-test  # RKNN-Toolkit-Lite2 板端推理测试
├── 16_rknpu2_common_test    # rknpu2 通用 C API 测试
├── 17_rknpu_zero_copy       # 零拷贝推理示例
├── 18_mobilenet             # MobileNet C++ 部署示例
├── 19_mobilenet             # MobileNet 引擎封装测试
├── 20_yolov5                # YOLOv5 C++ 图片/视频推理
├── 21_yolo26                # YOLOv26 转换与推理
└── 22_yolov8                # YOLOv8 转换与部署
```

各目录相互独立，建议按编号顺序学习。Python 示例通常在 PC（x86 Linux）上运行，C++ 示例需在板端或交叉编译后运行。

## 环境准备

1. **PC 端模型转换/推理**
   - Ubuntu x86_64，Python 3.8 ~ 3.12
   - 安装 RKNN-Toolkit2：

     ```bash
     pip install rknn_toolkit2-2.3.2-cp3x-cp3x-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
     ```

   - Toolkit 与 rknpu2 下载：<https://github.com/airockchip/rknn-toolkit2>

2. **板端 C++ 示例**
   - 需要 rknpu2 SDK、OpenCV 及交叉编译工具链
   - 各目录提供 `build-linux.sh`（板端编译）或 `build-rk3588.sh`（PC 交叉编译）脚本
   - 板端运行时库（`librknnrt.so`）需从 rknpu2 SDK 获取：<https://github.com/airockchip/rknpu2>

## 模型与数据文件说明

为保证仓库轻量，以下内容**未纳入版本管理**（已在 `.gitignore` 中忽略）：

- 模型权重与转换产物：`*.pt`、`*.onnx`、`*.rknn`、`*.model`、`*.caffemodel`、`*.pb`
- 精度分析快照目录：`snapshot*/`
- 模型转换输出目录：`output_path*/`
- 编译产物：`build/`
- 测试视频：`*.mp4`
- 官方 SDK 与安装包：`01_miniconda/`、`02_rknn-toolkit2/`、`03_gcc/`

运行示例前，请按脚本中写明的路径自行准备模型，例如：

| 示例 | 需要的模型文件 |
| --- | --- |
| `01_convert_rknn_model` ~ `09_rknn_encrypted` | `resnet18.pt` |
| `10_multi_batch`、`12_dynamic_shape`、`14_codegen` | `mobilenet_v2.caffemodel` + `mobilenet_v2.prototxt` |
| `20_yolov5` | `yolov5s.onnx` / `yolov5s.rknn` |
| `21_yolo26` | `yolo26n-float.onnx` |
| `22_yolov8` | `yolov8s.onnx` / `yolov8s.rknn` |

数据集列表（`dataset.txt`、`labels.txt`）与测试图片已保留，可按需替换为本地路径。

## 官方资源

- RKNN-Toolkit2：<https://github.com/airockchip/rknn-toolkit2>
- rknpu2：<https://github.com/airockchip/rknpu2>
- RKNN Model Zoo：<https://github.com/airockchip/rknn_model_zoo>
