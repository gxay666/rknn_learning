from rknn.api import RKNN

if __name__ == '__main__':
    rknn = RKNN()

    # 使用load_rknn接口导入rknn模型
    rknn.load_rknn(path="./resnet18.rknn")

    # 使用init_runtime接口初始化运行时环境
    rknn.init_runtime(
        target="rk3566",
        perf_debug=True, # perf_debug表示是否开启性能评估的debug模式
    )

    # 使用eval_perf接口进行性能评估
    rknn.eval_perf(
        is_print=True, # is_print 表示使能打印性能信息
        fix_freq=True  # 是否固定频率
    )

    rknn.release()