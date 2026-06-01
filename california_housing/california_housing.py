import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

#看房价分布，横坐标是中位数房价，单位是100,000美金，纵坐标是于数据集中出现的频率
plt.figure(figsize=(8,5))
plt.hist(y,bins=50,edgecolor='black',alpha=0.7)
plt.axvline(x=5.0, color='red', linestyle='--', label='cap at 5.0')#截断线的风格是红色，在x=5.0的地方画出，风格是--.
plt.xlabel('MedHouseVal(unit:$100,000)')
plt.ylabel('frequency')
plt.title('房价中位数分布')
plt.legend()
plt.show()

# 创建 2行×4列 的子图，每个子图画一个特征 vs 房价的散点图
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
axes = axes.flatten()  # 把 2×4 的数组展平成一维，方便用索引循环

for i, col in enumerate(X.columns):
    axes[i].scatter(X[col], y, alpha=0.3, s=5)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('MedHouseVal')
    axes[i].set_title(f'{col} vs MedHouseVal')

plt.tight_layout()
plt.show()

#合并特征和目标变量
df_all = X.copy()
df_all['MedHouseVal'] = y

plt.figure(figsize=(10,8))
sns.heatmap(df_all.corr(),annot=True,fmt='.2f',cmap='coolwarm')
plt.title('特征相关性热力图')
plt.show()


