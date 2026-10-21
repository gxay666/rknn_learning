import numpy as np
import cv2
from rknn.api import RKNN
import os


def export_pytorch_model():
    # 导入 PyTorch 相关库（按需导入）
    import torch
    import torchvision.models as models
    
    # 加载官方预训练的 ResNet18 模型
    net = models.resnet18(pretrained=True)
    
    # 将模型切换至评估模式（关闭 Dropout 等训练时的随机行为）
    net.eval()
    
    # 使用追踪（Trace）方式将动态图模型转换为静态的 TorchScript 模型
    # 提供一个符合输入形状的示例张量：[批次大小, 通道数, 高度, 宽度]
    trace_model = torch.jit.trace(net, torch.Tensor(1, 3, 224, 224))
    
    # 保存转换后的 .pt 模型文件到当前目录
    trace_model.save('./resnet18.pt')


def show_outputs(output):
    # 根据输出概率值从高到低进行排序，获取索引列表
    index = sorted(range(len(output)), key=lambda k : output[k], reverse=True)
    
    # 读取 ImageNet 分类标签文件
    fp = open('./labels.txt', 'r')
    labels = fp.readlines()
    
    # 初始化结果展示字符串
    top5_str = 'resnet18\n-----TOP 5-----\n'
    
    # 遍历前 5 个最高概率的分类结果
    for i in range(5):
        value = output[index[i]]
        if value > 0:
            # 提取并格式化分类名称、索引及置信度分数
            topi = '[{:>3d}] score:{:.6f} class:"{}"\n'.format(index[i], value, labels[index[i]].strip().split(':')[-1])
        else:
            topi = '[ -1]: 0.0\n'
        top5_str += topi
    
    # 去除末尾多余换行符并打印最终结果
    print(top5_str.strip())


def show_perfs(perfs):
    # 打印模型性能指标（如推理耗时等）
    perfs = 'perfs: {}\n'.format(perfs)
    print(perfs)


def softmax(x):
    # Softmax 激活函数：将原始输出转化为概率分布
    return np.exp(x)/sum(np.exp(x))


if __name__ == '__main__':
    # 目标 PyTorch 模型路径
    model = './resnet18.pt'         
    
    # 如果本地不存在已导出的 pt 模型，则先调用函数生成
    if not os.path.exists(model):   
        export_pytorch_model()

    # 定义模型输入形状列表: [批次大小, 通道数, 高度, 宽度]
    input_size_list = [[1, 3, 224, 224]] 

    # 创建 RKNN 对象实例（开启 verbose 以打印详细日志）
    rknn = RKNN(verbose=True)

    # ---------------------- 配置模型预处理参数 ----------------------
    print('--> Config model')
    # 设置均值和标准差（对应 PyTorch 预训练模型的归一化参数），指定目标硬件平台为 RK3588
    rknn.config(mean_values=[123.675, 116.28, 103.53], std_values=[58.395, 58.395, 58.395], target_platform='rk3566')
    print('done')

    # ---------------------- 加载模型 ----------------------
    print('--> Loading model')
    ret = rknn.load_pytorch(model=model, input_size_list=input_size_list)
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # ---------------------- 编译模型 ----------------------
    print('--> Building model')
    # 执行量化编译（do_quantization=True 表示开启量化），需提前准备 dataset.txt 校准数据集
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt')
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # ---------------------- 导出 RKNN 模型 ----------------------
    print('--> Export rknn model')
    ret = rknn.export_rknn('./resnet_18.rknn')
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # ---------------------- 准备测试图片输入 ----------------------
    # 读取测试图片（OpenCV 默认读取为 BGR 格式）
    img = cv2.imread('./space_shuttle_224.jpg')
    # 将颜色空间从 BGR 转换为 RGB，以匹配模型训练时的输入格式
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # 增加一个维度，使其变为四维张量 (1, H, W, C)，满足批量输入的格式要求
    img = np.expand_dims(img, 0)

    # ---------------------- 初始化运行时环境 ----------------------
    print('--> Init runtime environment')
    # 在连接的目标硬件设备上初始化 RKNN 运行环境
    ret = rknn.init_runtime()
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')

    # ---------------------- 执行推理 ----------------------
    print('--> Running model')
    # 传入处理好的图片数据进行推理，指定输入数据的布局格式为 NHWC
    outputs = rknn.inference(inputs=[img], data_format=['nhwc'])
    
    # 将推理结果保存为 numpy 文件以便后续分析
    np.save('./pytorch_resnet18_0.npy', outputs[0])
    
    # 对第一个批次的输出结果进行 Softmax 归一化，并打印 Top 5 分类结果
    show_outputs(softmax(np.array(outputs[0][0])))
    print('done')

    # 释放 RKNN 资源，断开与硬件的连接
    rknn.release()