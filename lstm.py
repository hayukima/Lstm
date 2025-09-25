# -*- coding: utf-8 -*-
# 导入库pip install openpyxl -i https://pypi.tuna.tsinghua.edu.cn/simple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import mean_squared_error  # 评价指标
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM, GRU
from keras import optimizers
import keras
import tensorflow as tf
#  mse rmse mae rmape
#  adam sgd
import pandas as pd
import numpy as np
from torch.optim import Adam
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
import warnings

warnings.filterwarnings("ignore")  # 忽略一些警告 不影响运行
from data_read import data_process

train_x, train_y = data_process()
# 序列长度
int_sequence_len = train_x.shape[1]
# 每个序列的长度
int_a = train_x.shape[2]
print('-----')
print(int_sequence_len)
print(int_a)
# 划分验证集和测试集
x_train, x_test, y_train, y_test = train_test_split(np.array(train_x), np.array(train_y), test_size=0.2, random_state=1)
x_test, x_val, y_test, y_val = train_test_split(x_test, y_test, test_size=0.5, random_state=1)  # 0.25 x 0.8 = 0.2
print(len(x_train), len(x_test))

x_train = x_train.reshape(len(x_train), int_sequence_len, int_a)  # 三维度数据 全部数据长度 序列长度 每个序列维度
y_train = y_train.reshape(len(x_train), 1)
print(x_train.shape)
print(y_train.shape)

x_test = x_test.reshape(len(x_test), int_sequence_len, int_a)
y_test = y_test.reshape(len(x_test), 1)
print(x_test.shape)
print(y_test.shape)

x_val = x_val.reshape(len(x_val), int_sequence_len, int_a)
y_val = y_val.reshape(len(x_val), 1)

# print(x_val.shape)
# print(y_val.shape)

from keras import regularizers

def create_model_1():
    model = keras.models.Sequential([
        keras.layers.LSTM(100, activation='relu', input_shape=(int_sequence_len, int_a),
                          kernel_regularizer=regularizers.l2(0.01)),  # L2 正则化
        keras.layers.Dropout(0.2),  # 添加 Dropout 防止过拟合
        keras.layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        keras.layers.Dropout(0.2),  # 添加 Dropout 防止过拟合
        keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        keras.layers.Dropout(0.2),  # 添加 Dropout 防止过拟合
        keras.layers.Dense(1, activation='sigmoid')  # 输出层
    ])
    op = optimizers.Adam(learning_rate=0.001)
    model.compile(loss='binary_crossentropy', optimizer=op, metrics=['accuracy'])
    return model

model1 = create_model_1()
model1.summary()
history = model1.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=150, batch_size=16, shuffle=True)
#                                                                训练世代      batch
model1.save_weights('lstmmoxing.weights.h5')  # 模型保存

import matplotlib.pyplot as plt

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(150)

plt.figure(figsize=(14, 4))
plt.subplot(1, 2, 1)

plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.show()

from sklearn.metrics import mean_squared_error  # 均方误差
from sklearn.metrics import mean_absolute_error  # 平方绝对误差
from sklearn.metrics import r2_score  # R square

# 调用
# 引用上边的模型实例
y1_pred_lstm = model1.predict(x_test)

y_true = []
y_pred = []

for i in range(len(y1_pred_lstm)):
    y_true.extend(y_test[i])
    y_pred_prob = y1_pred_lstm[i][0]  # 获取预测概率
    y_pred.append(1 if y_pred_prob > 0.5 else 0)

from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, precision_score, recall_score

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='macro')
recall = recall_score(y_true, y_pred, average='macro')
f1 = f1_score(y_true, y_pred, average='macro')
print(f'Accuracy: {accuracy}')
print(f'precision: {precision}')
print(f'Recall: {recall}')
print(f'F1 Score: {f1}')


# 绘制混淆矩阵
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
import seaborn as sn  # 画图模块
from sklearn.metrics import confusion_matrix


def plot_matrix(y_true, y_pred, title_name):
    cm = confusion_matrix(y_true, y_pred)  # 混淆矩阵
    # annot = True 格上显示数字 ，fmt：显示数字的格式控制
    ax = sn.heatmap(cm, annot=True, fmt='g', xticklabels=['0', '1'], yticklabels=['0', '1'])
    # xticklabels、yticklabels指定横纵轴标签
    ax.set_title(title_name)  # 标题
    ax.set_xlabel('predict')  # x轴
    ax.set_ylabel('true')  # y轴
    plt.show()

# 调用函数画图
plot = plot_matrix(list(y_pred), list(y_true), 'example-confusion matrix')


# ------------------------ROC曲线部分----------------------

from sklearn.metrics import roc_curve, auc  # 导入roc_curve和auc函数

# 取预测概率中正类的概率
y1_pred_prob = y1_pred_lstm[:, 0]

# 计算ROC曲线和AUC值

fpr, tpr, thresholds = roc_curve(y_true, y1_pred_prob)
roc_auc = auc(fpr, tpr)

# 绘制ROC曲线
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.3f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()
