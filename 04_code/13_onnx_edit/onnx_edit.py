from rknn.api import RKNN

# ================= 第一部分：测试原始的 ONNX 模型 =================
# 创建一个 RKNN 对象，verbose=True 会打印详细的日志信息
rknn = RKNN(verbose=False)
rknn.config(target_platform='rk3566')
rknn.load_onnx("./concat_block.onnx") # 加载当前目录下名为 concat_block.onnx 的原始模型
rknn.build(do_quantization=True, dataset='./dataset.txt') # 构建 RKNN 模型：
rknn.export_rknn('./concat_block.rknn')



# ================= 第二部分：使用 rknn.utils.onnx_edit 修改 ONNX 模型 =================
# 导入 RKNN 提供的 ONNX 模型编辑工具
from rknn.utils import onnx_edit
# 调用 onnx_edit 函数对原始模型进行维度变换（通常用于解决维度不匹配或优化内存布局）
ret = onnx_edit(model = './concat_block.onnx', # 指定要修改的原始模型路径
                export_path = './concat_block_edited.onnx', # 指定修改后新模型的保存路径
                 # 修改输入节点 'k_cache.1' 的维度。'a,b,c,d->1,ad,b,c' 表示将原始的4维张量进行重塑（Reshape）
                inputs_transform = { 'k_cache.1': 'a,b,c,d->1,ad,b,c'},
                 # 修改输出节点 'k_cache' 的维度。'a,b,c,d->1,ab,c,d' 表示将输出的维度进行合并/变换
                outputs_transform = {'k_cache': 'a,b,c,d->1,ab,c,d'},
                dataset = './dataset.txt'
                )

                
# ================= 第三部分：测试修改（Edited）后的 ONNX 模型 =================
# 重新创建一个新的 RKNN 对象，准备转换修改后的模型
rknn = RKNN(verbose=False)
rknn.config(target_platform='rk3566')
rknn.load_onnx("./concat_block_edited.onnx") # 加载刚才通过 onnx_edit 生成的、修改过维度的新模型
# 再次构建 RKNN 模型（开启量化），注意这里使用了专门为新模型准备的数据集文件
rknn.build(do_quantization=True, dataset='./dataset_for_concat_block_edited.txt')
rknn.export_rknn('./concat_block_edited.rknn')


# ================= 第四部分：对比两者的推理速度和内存占用 =================
print("========== 4. 开始对比评估两个 RKNN 模型 ==========")

def evaluate_model(model_path, model_name):
    rknn = RKNN()
    print(f"--> 正在加载并评估模型: {model_name}")
    
    # 1. 加载 RKNN 模型
    ret = rknn.load_rknn(path=model_path)
    if ret != 0:
        print(f'加载 {model_name} 失败!')
        return

    # 2. 初始化运行时环境
    # target=None 表示在 PC 上模拟评估。如果你有 RK3588 开发板，可以改成 target='rk3588' 并插上板子
    ret = rknn.init_runtime(target='rk3566', perf_debug=True, eval_mem=True)
    if ret != 0:
        print('初始化运行时环境失败!')
        rknn.release()
        return

    # 3. 评估推理性能 (eval_perf)
    print(f"\n--- {model_name} 性能评估 (Perf) ---")
    rknn.eval_perf(is_print=True)

    # 4. 评估内存占用 (eval_memory)
    print(f"\n--- {model_name} 内存评估 (Memory) ---")
    rknn.eval_memory(is_print=True)

    rknn.release()
    print(f"--- {model_name} 评估结束 ---\n")

# 分别评估两个模型
evaluate_model('./concat_block.rknn', '【原始模型 Original】')
evaluate_model('./concat_block_edited.rknn', '【修改后模型 Edited】')

print("========== 所有评估完成 ==========")