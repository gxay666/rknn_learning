from rknn.api import RKNN

if __name__ == '__main__':
    rknn = RKNN()

    # 使用load_rknn接口导入rknn模型
    rknn.load_rknn(path="./resnet18.rknn")

    # 使用init_runtime接口初始化运行时环境
    rknn.init_runtime(
        target="rk3566",
        eval_mem=True,  #  eval_mem表示是否使能内存评估
    )

    # 使用eval_memory接口进行内存评估
    rknn.eval_memory(
        is_print=True,  # 表示使能打印内存评估信息
    )
    rknn.release()