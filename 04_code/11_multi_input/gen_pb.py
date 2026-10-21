#encoding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import tensorflow as tf
import numpy as np
from numpy import random as nr
import cv2
from tensorflow.python.framework import graph_util

tf.logging.set_verbosity(tf.logging.INFO) # 设置TensorFlow日志输出级别为INFO，打印详细的运行信息

outputShape={1:[8,8,3]} # 定义模型输出的形状字典（当前第1层输出维度为：高8、宽8、通道数3）

def newtork(x1, x2, x3, x4): # 定义多输入网络结构函数（注：原代码拼写应为network）
    #weights = tf.get_variable("w1",shape=[3,3,3,1],initializer=tf.truncated_normal_initializer(stddev=1.0))
    weights1 = tf.Variable(tf.ones([3, 3, 3, 1])) # 创建第一个卷积核变量，初始化为全1矩阵（用于处理x1的3通道输入）
    conv1 = tf.nn.conv2d(x1,weights1,strides=[1, 1, 1, 1],padding='SAME') # 对输入x1执行步长为1、SAME填充的二维卷积运算

    weights2 = tf.Variable(tf.ones([3, 3, 3, 1])) # 创建第二个卷积核变量，初始化为全1矩阵（用于处理x2的3通道输入）
    conv2 = tf.nn.conv2d(x2, weights2, strides=[1, 1, 1, 1], padding='SAME') # 对输入x2执行二维卷积运算

    weights3 = tf.Variable(tf.ones([3, 3, 3, 1])) # 创建第三个卷积核变量，初始化为全1矩阵（用于处理x3的3通道输入）
    conv3 = tf.nn.conv2d(x3, weights3, strides=[1, 1, 1, 1], padding='SAME') # 对输入x3执行二维卷积运算

    weights4 = tf.Variable(tf.ones([3, 3, 1, 1])) # 创建第四个卷积核变量，初始化为全1矩阵（用于处理x4的单通道输入）
    conv4 = tf.nn.conv2d(x4, weights4, strides=[1, 1, 1, 1], padding='SAME') # 对输入x4执行二维卷积运算

    add2 = tf.add(conv1, conv2) # 将前两个卷积结果相加
    add3 = tf.add(add2, conv3) # 累加第三个卷积结果
    add4 = tf.add(add3, conv4, name="output") # 累加第四个卷积结果，并指定该张量在图中的节点名称为"output"
    return add4 # 返回最终的融合特征图
    
def train(): # 定义训练与模型导出主逻辑
    inWidth = 128 # 定义输入图片的宽度
    inHeight = 128 # 定义输入图片的高度
    inChannel = 3 # 定义输入图片的通道数（RGB彩色图）
    
    img = cv2.imread('./dog_128x128.jpg') # 读取本地测试用的彩色狗的图片
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # 将OpenCV默认的BGR格式转换为模型所需的RGB格式

    img = img.astype(np.float32) # 将图片像素数据类型转换为float32，便于后续浮点运算
    img[:,:,:] -= [127.5, 127.5, 127.5] # 图像归一化第一步：减去均值127.5
    img[:,:,:] /= 128.0 # 图像归一化第二步：除以标准差128.0（将像素值映射到[-1, 1]区间）
    img = img.reshape((1,128,128,3)) # 增加一个批次(Batch)维度，调整为[1, 128, 128, 3]的形状以匹配模型输入

    img_gray = cv2.imread('./dog_128x128_gray.png', cv2.IMREAD_GRAYSCALE) # 读取本地测试用的灰度图片
    img_gray = img_gray.astype(np.float32) # 将灰度图数据类型转换为float32
    img_gray[:, :] -= [127.5] # 灰度图归一化第一步：减去均值127.5
    img_gray[:, :] /= 128.0 # 灰度图归一化第二步：除以标准差128.0
    img_gray = img_gray.reshape((1, 128, 128, 1)) # 增加批次和通道维度，调整为[1, 128, 128, 1]的形状
    
    x1 = tf.placeholder(tf.float32,[1,inHeight,inWidth,inChannel],name="input1") # 定义第一个占位符input1，接收归一化后的彩色图
    my_input1 = img # 将预处理好的彩色图数据赋值给my_input1

    x2 = tf.placeholder(tf.float32, [1, inHeight, inWidth, 3], name="input2") # 定义第二个占位符input2
    #my_input2 = np.ones([1, inHeight, inWidth, 5],dtype=np.float)
    #my_input2 = np.zeros([1, inHeight, inWidth, 5], dtype=np.float)
    my_input2 = nr.rand(1, inHeight, inWidth, 3)  # 生成随机噪声数据作为input2的测试输入
    my_input2 = (my_input2 - 0.5) * 2 # 将[0, 1]区间的随机数线性变换到[-1, 1]区间，保持与图片归一化一致
    np.save('input2.npy', my_input2) # 将生成的随机数组保存为npy文件，供后续RKNN推理时直接加载使用

    x3 = tf.placeholder(tf.float32, [1, inHeight, inWidth, 3], name="input3") # 定义第三个占位符input3
    #my_input3 = np.ones([1, inHeight, inWidth, 4], dtype=np.float)
    #my_input3 = np.zeros([1, inHeight, inWidth, 4], dtype=np.float)
    my_input3 = nr.rand(1, inHeight, inWidth, 3) # 同样生成随机噪声数据作为input3的测试输入
    my_input3 = (my_input3 - 0.5) * 2 # 将随机数线性变换到[-1, 1]区间
    np.save('input3.npy', my_input3) # 保存为npy文件供后续使用
    
    x4 = tf.placeholder(tf.float32,[1,inHeight,inWidth,1],name="input4") # 定义第四个占位符input4，接收单通道灰度图
    my_input4 = img_gray # 将预处理好的灰度图数据赋值给my_input4

    layerNum = 1 # 选择当前要验证的网络层索引
    outShape=outputShape[layerNum] # 从字典中获取对应层的输出形状参数
    y = tf.placeholder(tf.float32,[1,outShape[2],outShape[1],outShape[0]]) # 定义标签占位符y（本示例仅作占位，未实际参与损失计算）
    my_label = np.ones([1,outShape[2],outShape[1],outShape[0]],dtype=np.float) # 生成全1的虚拟标签数据
    

    predict_res = newtork(x1, x2, x3, x4) # 调用网络函数，构建包含四个输入的前向传播计算图

    #set loss func
    # loss = tf.reduce_mean(predict_res-y)
    # train_step = tf.train.AdamOptimizer(0.0005).minimize(loss)

    #iterate for 10
    pb_name='conv_128.pb' # 设定最终导出的冻结模型文件名
    with tf.Session() as sess: # 创建TensorFlow会话上下文
        sess.run(tf.global_variables_initializer()) # 初始化图中所有的变量（即把权重全部初始化为1）
        print(sess.run(predict_res,feed_dict={x1:my_input1, x2:my_input2, x3:my_input3, x4:my_input4, y:my_label})) # 执行一次前向推理，打印输出结果以验证模型连通性

        print(predict_res) # 打印输出张量的对象信息
        print([n.name for n in tf.get_default_graph().as_graph_def().node]) # 遍历并打印当前计算图中所有节点的名称，方便排查节点名
        
        constant_graph = graph_util.convert_variables_to_constants(sess, sess.graph_def, output_node_names=['output']) # 【核心步骤】将图中的可变权重转化为常量，冻结模型并锁定名为"output"的输出节点
        with tf.gfile.GFile(pb_name, mode='wb') as f: # 以二进制写入模式打开pb文件
            f.write(constant_graph.SerializeToString()) # 将冻结后的计算图序列化并写入文件，生成最终的conv_128.pb
            
        tf.train.Saver().save(sess,"model.ckpt") # 额外保存一份原始的checkpoint权重文件（可选）

def main(): # 程序主入口函数
    train() # 调用训练与导出函数

if __name__=="__main__": # 判断是否为主模块直接运行
    main() # 启动主流程