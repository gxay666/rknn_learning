from rknn.api import RKNN
import cv2
import numpy as np


def show_outputs(output):
    output_sorted = sorted(output, reverse=True)
    top5_str = '\n-----TOP 5-----\n'
    for i in range(5):
        value = output_sorted[i]
        index = np.where(output == value)
        for j in range(len(index)):
            if (i + j) >= 5:
                break
            if value > 0:
                topi = '{}: {}\n'.format(index[j], value)
            else:
                topi = '-1: 0.0\n'
            top5_str += topi
    print(top5_str)



def softmax(x):
    return np.exp(x)/sum(np.exp(x))


if __name__ == '__main__':
    rknn = RKNN(verbose=True)

    # 调用lode_rknn接口直接加载RKNN模型
    rknn.load_rknn(path="./resnet18_encrypt.rknn")

    # 调用init_runtime接口初始化运行时环境
    rknn.init_runtime(
        target="rk3588",  # target 表示RKNN模型运行平台
        device_id=None,
        perf_debug=True,  # perf_debug 设置为True，可以打开性能评估的debug模式
        eval_mem=False,  # eval_mem设置为True，表示使能内存评估模式
        async_mode=False,  # 表示是否使能异步模式
        core_mask=RKNN.NPU_CORE_AUTO,  # 可以设置运行时NPU的核心
    )

    # 使用eval_perf接口进行性能评估
    rknn.eval_perf(
        is_print=True, # is_print 表示使能打印性能信息
        fix_freq=True  # 是否固定频率
    )


    # 使用opencv获取要推理的图片数据
    img = cv2.imread(
        filename="./space_shuttle_224.jpg", # 表示要读取的图片路径
        flags=None
    )

    # 扩展为4维度
    img = np.expand_dims(img, axis=0)

    # cvtColor 继续宁数据格式转化
    cv2.cvtColor(
        src=img,  # 表示要转换的数据
        code=cv2.COLOR_BGR2RGB,  # code表示转换码
    )

    # 调用inference接口进行推理测试
    outputs = rknn.inference(
        inputs=[img],  # inputs表示要推理的数据
        data_format="nhwc", #data_format表示要推理的数据模式
    )

    # 对outputs进行后处理
    show_outputs(softmax(np.array(outputs[0][0])))

    rknn.release()