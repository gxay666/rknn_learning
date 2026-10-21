import numpy as np
import cv2
from rknn.api import RKNN # 导入RKNN API，用于模型转换和推理

# 定义展示输出结果的函数
def show_outputs(outputs):
    output_ = outputs[0].reshape((-1, 1000))
    fp = open('./labels.txt', 'r')
    labels = fp.readlines()
    # 遍历每个输出（处理批量推理的情况）
    for output in output_:
        # 对输出值进行排序，获取索引，reverse=True表示降序排列
        index = sorted(range(len(output)), key=lambda k : output[k], reverse=True)
        top5_str = '-----TOP 5-----\n' # 初始化TOP 5结果字符串
        # 遍历前5个最高分的类别
        for i in range(5):
            value = output[index[i]]
            if value > 0: # 如果分数大于0
                # 格式化输出：索引、分数、类别名称
                # 假设labels.txt中每行格式为 "index:label"，使用split(':')[-1]获取label部分
                topi = '[{:>3d}] score:{:.6f} class:"{}"\n'.format(index[i], value, labels[index[i]].strip().split(':')[-1])
            else:
                topi = '[ -1]: 0.0\n' # 分数不大于0时的默认输出
            top5_str += topi
        print(top5_str.strip()) # 打印最终的TOP 5结果

# 定义展示性能信息的函数
def show_perfs(perfs):
    # 格式化性能信息字符串
    # 注意：这里原代码存在一个潜在错误，应该使用传入的perfs参数而不是全局的outputs
    perfs = 'perfs: {}\n'.format(perfs)
    print(perfs)

# 主程序入口
if __name__ == '__main__':

    # 创建RKNN对象，verbose=True表示开启详细日志输出
    rknn = RKNN(verbose=False)

    # 配置动态输入，模拟动态输入功能
    # dynamic_input 是一个列表，包含多组输入形状配置
    # 这里配置了三组不同的输入尺寸，用于测试模型的动态输入能力
    dynamic_input = [
        [[1,3,256,256]],    # 第一组：batch=1, channel=3, height=256, width=256
        [[1,3,160,160]],    # 第二组：batch=1, channel=3, height=160, width=160
        [[1,3,224,224]],    # 第三组：batch=1, channel=3, height=224, width=224
    ]

    # 配置模型参数
    print('--> Config model')
    rknn.config(mean_values=[103.94, 116.78, 123.68], # 设置均值，用于图像预处理
                std_values=[58.82, 58.82, 58.82],     # 设置标准差，用于图像预处理
                quant_img_RGB2BGR=True,               # 设置量化时图像从RGB转为BGR
                target_platform='rk3566',             # 设置目标平台为RK3588
                dynamic_input=dynamic_input)          # 应用动态输入配置
    print('done')

    # 加载Caffe模型
    print('--> Loading model')
    ret = rknn.load_caffe(model='./mobilenet_v2_deploy.prototxt', # 网络结构文件
                          blobs='./mobilenet_v2.caffemodel')      # 模型权重文件
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # 构建模型
    # do_quantization=True 表示进行量化
    # dataset='./dataset.txt' 指定量化数据集列表文件
    print('--> Building model')
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt')
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # 导出RKNN模型文件
    print('--> Export rknn model')
    ret = rknn.export_rknn('./mobilenet_v2.rknn')
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # 初始化运行时环境
    print('--> Init runtime environment')
    ret = rknn.init_runtime()
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')

    # 设置输入图像
    img = cv2.imread('./dog_224x224.jpg') # 读取测试图像

    # 推理部分
    # 运行不同输入尺寸的推理测试
    img2 = cv2.resize(img, (224,224)) # 调整图像尺寸
    img2 = np.expand_dims(img2, 0)    # 增加batch维度
    outputs = rknn.inference(inputs=[img2], data_format=['nhwc']) # 执行推理
    show_outputs(outputs) # 展示推理结果

    img3 = cv2.resize(img, (160,160))
    img3 = np.expand_dims(img3, 0)
    outputs = rknn.inference(inputs=[img3], data_format=['nhwc'])
    show_outputs(outputs)

    img4 = cv2.resize(img, (256,256))
    img4 = np.expand_dims(img4, 0)
    outputs = rknn.inference(inputs=[img4], data_format=['nhwc'])
    show_outputs(outputs)

    print('done')

    # 释放RKNN对象资源
    rknn.release()