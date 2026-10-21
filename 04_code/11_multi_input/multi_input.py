import numpy as np
import cv2
from rknn.api import RKNN

if __name__ == '__main__':

    # Create RKNN object
    rknn = RKNN(verbose=True)

    # Pre-process config (配置模型预处理参数：设置均值和方差，并指定目标硬件平台为RK3588)
    print('--> Config model')
    rknn.config(mean_values=[[127.5, 127.5, 127.5], [0, 0, 0], [0, 0, 0], [127.5]],
                std_values=[[128, 128, 128], [1, 1, 1], [1, 1, 1], [128]],
                target_platform='rk3588')
    print('done')

    # Load model (加载TensorFlow模型：指定输入输出节点名称以及四个输入张量的具体形状)
    print('--> Loading model')
    ret = rknn.load_tensorflow(tf_pb='./conv_128.pb',
                               inputs=['input1', 'input2', 'input3', 'input4'],
                               outputs=['output'],
                               input_size_list=[[1, 128, 128, 3], [1, 128, 128, 3], [1, 128, 128, 3], [1, 128, 128, 1]])
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model (构建模型：开启INT8量化，并使用dataset.txt中的数据进行校准)
    print('--> Building model')
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt')
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export rknn model (导出编译好的RKNN模型文件)
    print('--> Export rknn model')
    ret = rknn.export_rknn('./conv_128.rknn')
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # Init runtime environment (初始化运行时环境，准备执行推理)
    print('--> Init runtime environment')
    ret = rknn.init_runtime()
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')

    # Set inputs (准备多路输入数据：读取图片、转换颜色空间、调整维度以匹配模型输入要求)
    img = cv2.imread('./dog_128x128.jpg')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # nhwc
    img = np.expand_dims(img, 0)

    img_gray = cv2.imread('./dog_128x128_gray.png', cv2.IMREAD_GRAYSCALE)
    img_gray = np.expand_dims(img_gray, -1)   
    img_gray = np.expand_dims(img_gray, 0)          # nhwc

    input2 = np.load('input2.npy').astype('float32')    # nchw

    input3 = np.load('input3.npy').astype('float32')    # nchw

    # Inference (执行模型推理：传入四路不同格式的数据，并分别指定其排布方式nhwc或nchw)
    print('--> Running model')
    outputs = rknn.inference(inputs=[img, input2, input3, img_gray], data_format=['nhwc', 'nchw', 'nchw', 'nhwc'])
    print('done')
    outputs[0] = outputs[0].reshape((1, -1))
    print('inference result: ', outputs)


    print('--> 开始将输出结果转换为可视化的热力图...')
    
    # 1. 取出输出结果，并还原成 128x128 的图片形状
    feature_map = outputs[0].reshape(128, 128)
    
    # 2. 归一化处理：把一堆杂乱的数字（比如 -15 到 -3）拉伸到 0~255 的像素范围
    # 找出最大值和最小值
    f_min = feature_map.min()
    f_max = feature_map.max()
    
    # 映射到 0-255 区间，并转为 uint8 格式（OpenCV 图片的标准格式）
    if f_max > f_min:
        heatmap = (feature_map - f_min) / (f_max - f_min) * 255
    else:
        heatmap = np.zeros_like(feature_map)
    heatmap = heatmap.astype(np.uint8)
    
    # 3. 为了看得更清楚，给它上个颜色（应用 COLORMAP_JET 颜色映射，越亮的地方越红）
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # 4. 保存并展示这张“特征热力图”
    cv2.imwrite('output_heatmap.jpg', heatmap_color)
    print('done! 请在当前目录下查看 output_heatmap.jpg')
    # ===============================================

    rknn.release()