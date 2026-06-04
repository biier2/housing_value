import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

#1.加载数据
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target,name='MedHouseVal')

#2.打印基本信息
print("样本数据：",X.shape[0])
print("特征数据：",X.shape[1])
print("\n前5行数据:")
print(X.head())
print("\n目标变量前5个值:")
print(y.head())

#3.统计摘要
print("\n统计摘要:")
print(X.describe())
print("\n目标变量统计:")
print(y.describe())




