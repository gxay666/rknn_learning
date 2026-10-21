import numpy as np
import cv2
from rknn.api import RKNN

def show_outputs(outputs):
    # 将输出结果展平成一维数组
    output = outputs[0].reshape(-1)
    # 对输出结果的索引进行排序，按对应值从大到小排列（获取置信度最高的预测）
    index = sorted(range(len(output)), key=lambda k : output[k], reverse=True)
    # 打开标签文件，读取类别名称
    fp = open('./labels.txt', 'r')
    labels = fp.readlines()
    # 初始化打印字符串，显示模型名称和TOP 5标题
    top5_str = 'mobilenet\n-----TOP 5-----\n'
    for i in range(5):
        value = output[index[i]]
        if value > 0:
            # 格式化输出：索引、得分、类别名称
            # 假设labels.txt中每行格式为 "index:className"，故用split(':')[-1]获取类名
            topi = '[{:>3d}] score:{:.6f} class:"{}"\n'.format(index[i], value, labels[index[i]].strip().split(':')[-1])
        else:
            # 如果得分不大于0，显示无效结果
            topi = '[ -1]: 0.0\n'
        top5_str += topi
    # 打印最终的TOP 5预测结果
    print(top5_str.strip())

if __name__ == '__main__':

    # 创建RKNN对象，verbose=True表示开启详细日志输出
    rknn = RKNN(verbose=True)

    # 配置模型的预处理参数
    print('--> Config model')
    rknn.config(mean_values=[103.94, 116.78, 123.68],  
                std_values=[58.82, 58.82, 58.82],    
                quant_img_RGB2BGR=True,               # 量化时将图像从RGB转换为BGR
                target_platform='rk3566',             # 指定目标平台为RK3588
                model_pruning=True)                   # 开启模型剪枝优化
    print('done')

    # 加载Caffe模型
    # 来源参考: https://github.com/shicai/MobileNet-Caffe
    print('--> Loading model')
    ret = rknn.load_caffe(model='./mobilenet_deploy.prototxt', # 网络结构文件
                          blobs='./mobilenum.caffemodel')      # 模型权重文件
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # 构建模型（进行量化和转换）
    print('--> Building model')
    # do_quantization=True 表示进行量化（将浮点数转换为整数以加速推理）
    # dataset.txt 包含用于量化的校准数据集路径列表
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt')
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # 导出RKNN模型文件
    print('--> Export rknn model')  
    ret = rknn.export_rknn('./mobilenet.rknn')
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # 释放RKNN对象占用的资源
    rknn.release()