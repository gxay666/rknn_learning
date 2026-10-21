import os
import urllib
import traceback
import time
import sys
import numpy as np
import cv2
from rknn.api import RKNN
from math import exp

# ==================== 模型文件配置 ====================
ONNX_MODEL = './yolo26n-float.onnx'      # 输入的ONNX模型路径（YOLOv26导出的原始模型）
RKNN_MODEL = './yolo26n-int.rknn'        # 输出的RKNN模型路径（INT8量化版本）
DATASET = './datasets.txt'               # 量化校准数据集（用于INT8量化时统计激活值范围）

QUANTIZE_ON = True                        # 是否开启INT8量化（True=INT8量化减小模型体积，False=FP16推理保持精度）

# ==================== 类别配置 ====================
CLASSES = ['helmet', 'no_helmet']         # 检测类别：安全帽/无安全帽（2类检测）

# ==================== 全局变量初始化 ====================
meshgrid = []                             # 存储所有网格中心坐标的列表（预先生成，避免重复计算）

# ==================== 模型参数配置（YOLOv26架构参数）====================
class_num = len(CLASSES)                  # 类别数量 = 2
headNum = 3                               # 检测头数量（3个不同尺度的特征图）
strides = [8, 16, 32]                     # 每个检测头的步长（下采样倍数）：8对应小目标，16对应中目标，32对应大目标
mapSize = [[80, 80], [40, 40], [20, 20]] # 每个检测头的特征图尺寸（640/8=80, 640/16=40, 640/32=20）
nmsThresh = 0.5                           # NMS阈值（注：YOLOv26原生不需要NMS，此变量未使用）
objectThresh = 0.25                        # 目标置信度阈值（低于此分数的检测框会被过滤）

input_imgH = 640                          # 模型输入图像高度
input_imgW = 640                          # 模型输入图像宽度


# ==================== 检测框数据结构 ====================
class DetectBox:
    """检测结果框的存储类"""
    def __init__(self, classId, score, xmin, ymin, xmax, ymax):
        self.classId = classId    # 类别ID（0=helmet, 1=no_helmet）
        self.score = score        # 置信度分数（经过sigmoid后的概率值）
        self.xmin = xmin          # 边界框左上角x坐标（原始图像坐标系）
        self.ymin = ymin          # 边界框左上角y坐标（原始图像坐标系）
        self.xmax = xmax          # 边界框右下角x坐标（原始图像坐标系）
        self.ymax = ymax          # 边界框右下角y坐标（原始图像坐标系）


# ==================== 生成网格坐标 ====================
def GenerateMeshgrid():
    """
    预先生成所有检测头的网格中心坐标
    YOLO使用"网格中心点 + 偏移量"的方式预测边界框
    格式：[x0,y0, x1,y1, x2,y2, ...] 按行优先顺序存储
    """
    for index in range(headNum):                    # 遍历3个检测头
        for i in range(mapSize[index][0]):          # 遍历特征图高度方向
            for j in range(mapSize[index][1]):      # 遍历特征图宽度方向
                meshgrid.append(j + 0.5)            # 网格中心x坐标（偏移0.5到格子中心）
                meshgrid.append(i + 0.5)            # 网格中心y坐标（偏移0.5到格子中心）


# ==================== IOU计算函数 ====================
def IOU(xmin1, ymin1, xmax1, ymax1, xmin2, ymin2, xmax2, ymax2):
    """
    计算两个矩形框的交并比(Intersection over Union)
    注意：此函数已定义但未被使用，因为YOLOv26原生不需要NMS后处理
    保留仅为兼容性考虑
    """
    # 计算交集区域坐标
    xmin = max(xmin1, xmin2)
    ymin = max(ymin1, ymin2)
    xmax = min(xmax1, xmax2)
    ymax = min(ymax1, ymax2)

    # 计算交集宽高
    innerWidth = xmax - xmin
    innerHeight = ymax - ymin

    # 确保宽高为正数（无交集时为0）
    innerWidth = innerWidth if innerWidth > 0 else 0
    innerHeight = innerHeight if innerHeight > 0 else 0

    # 交集面积
    innerArea = innerWidth * innerHeight

    # 两个框各自的面积
    area1 = (xmax1 - xmin1) * (ymax1 - ymin1)
    area2 = (xmax2 - xmin2) * (ymax2 - ymin2)

    # 并集面积
    total = area1 + area2 - innerArea

    # 返回IOU值
    return innerArea / total


# ==================== 结果处理（排序 + 可选NMS）====================
def handleResult(detectResult):
    """
    对检测结果进行后处理（YOLOv26简化版）
    当前实现：仅按置信度降序排序，不执行真正的NMS
    注：YOLOv26采用端到端设计，模型已学习输出不重叠的检测框，因此NMS不是必需的
    """
    predBoxs = []

    # 按置信度分数从高到低排序（便于可视化取top结果）
    sort_detectboxs = sorted(detectResult, key=lambda x: x.score, reverse=True)
    
    # 保留所有检测框（不进行IOU过滤，因为YOLOv26不需要NMS）
    for i in range(len(sort_detectboxs)):
        xmin1 = sort_detectboxs[i].xmin
        ymin1 = sort_detectboxs[i].ymin
        xmax1 = sort_detectboxs[i].xmax
        ymax1 = sort_detectboxs[i].ymax
        classId = sort_detectboxs[i].classId
        predBoxs.append(sort_detectboxs[i])  # 全部保留，无重复框过滤
    
    return predBoxs


# ==================== Sigmoid激活函数 ====================
def sigmoid(x):
    """
    Sigmoid激活函数，将任意实数映射到(0,1)区间
    用于将模型输出的原始分数转换为概率值
    """
    return 1 / (1 + exp(-x))


# ==================== 后处理解码（核心）====================
def postprocess(out, img_h, img_w):
    """
    YOLOv26模型输出的后处理函数
    将模型输出的特征图解码为边界框坐标，并进行置信度过滤
    
    参数：
        out: 模型输出的6个特征图 [reg1, cls1, reg2, cls2, reg3, cls3]
        img_h: 原始图像高度
        img_w: 原始图像宽度
    
    返回：
        过滤后的检测框列表
    """
    print('postprocess ... ')

    detectResult = []      # 存储所有候选检测框
    output = []            # 存储展平后的输出（方便索引）
    
    # 将每个输出展平为一维数组
    for i in range(len(out)):
        print(out[i].shape)  # 打印每个输出的shape：reg: [1,4,80,80], cls: [1,80,80,80] 等
        output.append(out[i].reshape((-1)))  # 展平为1D数组

    # 计算缩放比例：原始图像尺寸 / 模型输入尺寸
    scale_h = img_h / input_imgH
    scale_w = img_w / input_imgW

    gridIndex = -2          # 网格坐标索引（每次循环+2，因为meshgrid中x,y成对存储）
    cls_index = 0           # 当前最大分数对应的类别索引
    cls_max = 0             # 当前最大类别分数

    # 遍历3个检测头
    for index in range(headNum):
        # 获取当前检测头的回归输出（边界框偏移）和分类输出
        reg = output[index * 2 + 0]    # reg1(80x80), reg2(40x40), reg3(20x20)
        cls = output[index * 2 + 1]    # cls1(80x80), cls2(40x40), cls3(20x20)

        # 遍历当前特征图的所有网格点
        for h in range(mapSize[index][0]):          # 遍历高度方向
            for w in range(mapSize[index][1]):      # 遍历宽度方向
                gridIndex += 2  # 移动到下一对网格坐标(x,y)

                # ===== 步骤1：获取分类分数 =====
                if 1 == class_num:
                    # 单类别情况（直接取唯一值）
                    cls_max = sigmoid(cls[0 * mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w])
                    cls_index = 0
                else:
                    # 多类别情况：遍历所有类别，找到分数最高的类别
                    for cl in range(class_num):
                        # 计算当前类别在当前网格的分数
                        # 索引计算：类别偏移 + 行偏移 + 列偏移
                        cls_val = cls[cl * mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]
                        if 0 == cl:
                            cls_max = cls_val          # 初始化第一个类别为最大值
                            cls_index = cl
                        else:
                            if cls_val > cls_max:
                                cls_max = cls_val      # 更新最大值
                                cls_index = cl
                    # 应用sigmoid得到最终概率
                    cls_max = sigmoid(cls_max)

                # ===== 步骤2：置信度过滤 =====
                if cls_max > objectThresh:
                    # ===== 步骤3：解码边界框坐标 =====
                    # YOLOv6/v26的特殊解码方式：网格中心 ± 回归值
                    # 左上角x坐标 = (网格中心x - 回归值x) × 步长
                    x1 = (meshgrid[gridIndex + 0] - reg[0*mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]) * strides[index]
                    # 左上角y坐标 = (网格中心y - 回归值y) × 步长
                    y1 = (meshgrid[gridIndex + 1] - reg[1*mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]) * strides[index]
                    # 右下角x坐标 = (网格中心x + 回归值x) × 步长
                    x2 = (meshgrid[gridIndex + 0] + reg[2*mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]) * strides[index]
                    # 右下角y坐标 = (网格中心y + 回归值y) × 步长
                    y2 = (meshgrid[gridIndex + 1] + reg[3*mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]) * strides[index]

                    # 打印调试信息
                    print(index)                      # 当前检测头索引（0:小目标, 1:中目标, 2:大目标）
                    print('x1,y1,x2,y2:', x1, y1, x2, y2)  # 特征图坐标系下的框坐标
                    
                    # ===== 步骤4：缩放到原始图像尺寸 =====
                    xmin = x1 * scale_w
                    ymin = y1 * scale_h
                    xmax = x2 * scale_w
                    ymax = y2 * scale_h

                    # 边界裁剪，确保在图像范围内
                    xmin = xmin if xmin > 0 else 0
                    ymin = ymin if ymin > 0 else 0
                    xmax = xmax if xmax < img_w else img_w
                    ymax = ymax if ymax < img_h else img_h

                    # 创建检测框对象并添加到结果列表
                    box = DetectBox(cls_index, cls_max, xmin, ymin, xmax, ymax)
                    detectResult.append(box)
    
    # ===== 步骤5：后处理（排序）=====
    print('detectResult:', len(detectResult))  # 打印过滤前的候选框数量
    predBox = handleResult(detectResult)       # 排序处理（无NMS）
    
    return predBox


# ==================== RKNN模型导出和推理 ====================
def export_rknn_inference(img):
    # 创建RKNN对象
    rknn = RKNN(verbose=False)  # verbose=False减少日志输出

    # ===== 1. 配置模型预处理参数 =====
    print('--> Config model')
    rknn.config(
        mean_values=[[0,0,0]],              # 均值归一化（不做减均值处理）
        std_values=[[255,255,255]],         # 标准差归一化（除以255，将像素值映射到[0,1]）
        quantized_algorithm='normal',       # 量化算法：normal（普通量化）
        quantized_method='channel',         # 量化方法：channel（通道量化，每通道独立量化）
        target_platform='rk3588'            # 目标NPU平台：RK3588（适用于瑞芯微RK3588芯片）
    )
    print('done')

    # ===== 2. 加载ONNX模型 =====
    print('--> Loading model')
    # 也可以指定输出节点名称（手动指定更可靠）
    # ret = rknn.load_onnx(model=ONNX_MODEL, outputs=[ 'reg1','cls1', 'reg2', 'cls2', 'reg3', 'cls3'])
    ret = rknn.load_onnx(model=ONNX_MODEL)  # 自动识别输入输出节点
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # ===== 3. 构建RKNN模型（转换）=====
    print('--> Building model')
    ret = rknn.build(
        do_quantization=QUANTIZE_ON,    # 是否进行INT8量化（True减小模型体积，False保持FP16精度）
        dataset=DATASET,                # 量化校准数据集（INT8量化时需要，用于统计激活值范围）
        rknn_batch_size=1               # 推理批次大小（固定为1）
    )
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # ===== 4. 导出RKNN模型文件 =====
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)  # 保存RKNN模型到文件
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # ===== 5. 初始化推理运行时环境 =====
    print('--> Init runtime environment')
    ret = rknn.init_runtime()           # 初始化NPU运行时（默认使用RK3588）
    # ret = rknn.init_runtime(target='rk3566')  # 可选：指定其他RKNN平台
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')

    # ===== 6. 执行推理 =====
    print('--> Running model')
    outputs = rknn.inference(inputs=[img])  # 输入图像，返回6个输出特征图
    rknn.release()                           # 释放RKNN资源
    print('done')

    return outputs


# ==================== 主程序入口 ====================
if __name__ == '__main__':
    print('This is main ...')
    
    # ===== 1. 初始化：生成网格坐标表 =====
    GenerateMeshgrid()  # 预先生成所有网格中心坐标，避免推理时重复计算

    # ===== 2. 加载测试图像 =====
    img_path = '11.jpg'                    # 测试图像路径
    orig_img = cv2.imread(img_path)        # 使用OpenCV读取图像（BGR格式）
    img_h, img_w = orig_img.shape[:2]      # 获取原始图像尺寸（高度, 宽度）
    
    # ===== 3. 图像预处理 =====
    # 调整尺寸到模型输入大小（640×640）
    origimg = cv2.resize(orig_img, (input_imgW, input_imgH), interpolation=cv2.INTER_LINEAR)
    # BGR转RGB（模型训练时使用RGB格式）
    origimg = cv2.cvtColor(origimg, cv2.COLOR_BGR2RGB)
    # 添加batch维度：[H, W, C] -> [1, H, W, C]
    img = np.expand_dims(origimg, 0)

    # ===== 4. RKNN推理 =====
    outputs = export_rknn_inference(img)   # 调用RKNN推理函数，得到6个输出特征图

    # ===== 5. 组织输出 =====
    out = []                               # 存储输出结果列表
    for i in range(len(outputs)):
        out.append(outputs[i])             # outputs是包含6个numpy数组的列表

    # ===== 6. 后处理解码 =====
    predbox = postprocess(out, img_h, img_w)  # 解码特征图，得到检测框列表

    # ===== 7. 打印检测结果统计 =====
    print(len(predbox))                    # 打印最终检测到的目标数量

    # ===== 8. 绘制检测结果 =====
    for i in range(len(predbox)):
        # 获取检测框坐标（转换为整数）
        xmin = int(predbox[i].xmin)
        ymin = int(predbox[i].ymin)
        xmax = int(predbox[i].xmax)
        ymax = int(predbox[i].ymax)
        classId = predbox[i].classId
        score = predbox[i].score

        # 绘制绿色矩形框（BGR格式，绿色=(0,255,0)）
        cv2.rectangle(orig_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        
        # 准备标签文本（类别名:置信度）
        ptext = (xmin, ymin)               # 文字起始位置（框的左上角）
        title = CLASSES[classId] + ":%.2f" % (score)  # 如 "helmet:0.85"
        
        # 绘制红色文字标签（BGR格式，红色=(0,0,255)）
        cv2.putText(orig_img, title, ptext, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    # ===== 9. 保存结果图像 =====
    cv2.imwrite('./result.jpg', orig_img)  # 保存带有检测框的结果图像
    print('结果已保存到 result.jpg')