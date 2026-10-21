from rknn.api import RKNN       # 导包

if __name__ == '__main__':
    # 1.创建rknn对象
    rknn = RKNN(verbose=True, verbose_file="log.txt")
    # rknn = RKNN()

    # 2.调用config接口配置要生成的RKNN模型
    rknn.config(
        mean_values=[[123.675, 116.28, 103.53]],  # mean_values表示预处理要减去的均值化参数
        std_values=[[58.395, 58.395, 58.395]],  # std_values 表示预处理要除的标准化参数
        # quantized_algorithm='normal',  # quantized_algorithm表示量化的算法
        target_platform="rk3566", # target_platform表示RKNN模型的运行平台
    )
    # 3.添加load_xxx接口进行常用深度学习模型的导入
    rknn.load_pytorch(
        model="./resnet18.pt",  # model表示加载模型的地址
        input_size_list=[[1, 3, 224, 224]],  # input_size_list表示模型输入节点对应图片的尺寸和通道数
    )

    # 4.使用build接口来构建RKNN模型
    rknn.build(
        do_quantization=True,  # do_quantization 表示是否对RKNN模型进行量化操作，
        dataset="dataset.txt",  # dataset 表示要量化的图片
    )

    # 5.调用export_rknn接口导出RKNN模型
    rknn.export_rknn(
        export_path="resnet18.rknn" # export_path表示到处的RKNN模型路径
    )

    # 6.释放rknn对象
    rknn.release()