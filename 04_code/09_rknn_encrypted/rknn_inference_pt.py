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
    rknn = RKNN(verbose=False)

    rknn.config(
        mean_values=[[123.675,116.28,103.53]],
        std_values=[[58.395, 58.395, 58.395]],
        target_platform="rk3576"
    )

    rknn.load_pytorch(model="./resnet18.pt", input_size_list=[[1, 3, 224, 224]])

    rknn.build(
        do_quantization=True,
        dataset="./dataset.txt",
    )

    rknn.export_rknn(export_path="resnet18.rknn")
    
    rknn.release()