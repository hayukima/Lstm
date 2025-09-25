import pandas as pd
import numpy as np


def data_process():
    data = pd.read_csv("OSAdata1.csv")  # 1 3 7 是 预测列
    data = data.fillna(0)
    # 选择需要转换为唯一数字ID的列
    print(data.columns)
    # 使用 Pandas 的 factorize 函数将列转换为唯一的数字ID
    #data['Sex'] = pd.factorize(data['Sex'])[0]
    print(data.dtypes)
    #print(data.head())
    #print(data.values.shape)


    train_x = data[['Mouth breathing','Tonsil grade','Age','SNA','SNB','H-MP','H-C','ASP','BMI']].values
    train_y = data[['OSA']].values
    train_x = np.array(train_x)
    train_x = train_x.reshape(train_x.shape[0], train_x.shape[1], 1)
    train_y = np.array(train_y)
    print(train_x.shape)
    print(train_y.shape)
    return train_x, train_y


data_process()