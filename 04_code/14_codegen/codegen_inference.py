import numpy as np
import cv2
from rknn.api import RKNN


def show_outputs(outputs):
    output = outputs[0].reshape(-1)
    index = sorted(range(len(output)), key=lambda k : output[k], reverse=True)
    fp = open('./labels.txt', 'r')
    labels = fp.readlines()
    top5_str = 'mobilenet_v2\n-----TOP 5-----\n'
    for i in range(5):
        value = output[index[i]]
        if value > 0:
            topi = '[{:>3d}] score:{:.6f} class:"{}"\n'.format(index[i], value, labels[index[i]].strip().split(':')[-1])
        else:
            topi = '[ -1]: 0.0\n'
        top5_str += topi
    print(top5_str.strip())

def load_and_preprocess_image(image_path, target_size=(224, 224)):
    """
    加载并预处理图片
    Args:
        image_path: 图片路径
        target_size: 目标尺寸 (width, height)
    Returns:
        numpy array: 预处理后的图片,shape=(1, H, W, 3)
    """
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # BGR转RGB（模型期望RGB输入）
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize到目标尺寸
    img = cv2.resize(img, target_size)
    
    # 转换为NHWC格式 (1, H, W, 3)
    img = np.expand_dims(img, axis=0).astype(np.float32)
    
    return img

if __name__ == '__main__':

    # Create RKNN object
    rknn = RKNN(verbose=False)

    # Pre-process config
    print('--> Config model')
    rknn.config(mean_values=[103.94, 116.78, 123.68], std_values=[58.82, 58.82, 58.82], quant_img_RGB2BGR=True, target_platform='rk3566')
    print('done')

    # Load model
    print('--> Loading model')
    ret = rknn.load_caffe(model='./mobilenet_v2_deploy.prototxt',
                          blobs='./mobilenet_v2.caffemodel')
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt')
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export rknn model
    print('--> Export rknn model')
    ret = rknn.export_rknn('./mobilenet_v2.rknn')
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # print('--> Generate cpp demo')
    # ret = rknn.codegen(output_path='./rknn_app_demo', inputs=['./dog_224x224.jpg'], overwrite=True)
    # if ret != 0:
    #     print('Generate cpp demo failed!')
    #     exit(ret)
    # print('done')

   # ========== 推理测试部分 ==========
    print('--> Init runtime environment')
    ret = rknn.init_runtime(target="rk3588")
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')
    
    # 加载并预处理图片
    print('--> Loading and preprocessing image')
    img = load_and_preprocess_image('./dog_224x224.jpg', target_size=(224, 224))
    print(f'Image shape: {img.shape}')
    
    # 推理
    print('--> Running model')
    outputs = rknn.inference(inputs=[img], data_format="nhwc")
    print('Inference completed')
    
    # 显示结果
    show_outputs(outputs)


    print('--> Generate cpp demo')
    ret = rknn.codegen(output_path='./rknn_app_demo', inputs=['./dog_224x224.jpg'], overwrite=True)
    if ret != 0:
        print('Generate cpp demo failed!')
        exit(ret)
    print('done')

    rknn.release()
