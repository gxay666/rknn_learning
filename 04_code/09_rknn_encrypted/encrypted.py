from rknn.api import RKNN

if __name__ == '__main__':
   
    # 待加密的RKNN模型路径
    # orig_rknn = './resnet18.pt'
    orig_rknn = './resnet18.rknn'
    # 加密后的RKNN模型路径
    encrypt_rknn = './resnet18_encrypt.rknn'
    # 加密等级，有三个等级，分别为1、2和3，数值越大，加密等级越高，加密等级越高，安全性越高，解密越耗时
    encrypt_level = 1

    # 创建RKNN对象
    rknn = RKNN(verbose=True)

    # 导出加密的RKNN模型
    print('--> export encrypted RKNN model')
    ret = rknn.export_encrypted_rknn_model(orig_rknn, encrypt_rknn, encrypt_level)
    if ret != 0:
        print('encrypt RKNN model failed!')
        rknn.release()
        exit(ret)
    print('done')

    # 释放RKNN对象
    rknn.release()
