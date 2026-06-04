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

# 创建 2行×4列 的子图，每个子图画一个特征 vs 房价的散点图
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
axes = axes.flatten()  # 把 2×4 的数组展平成一维，方便用索引循环

for i, col in enumerate(X.columns):
    axes[i].scatter(X[col], y, alpha=0.3, s=5)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('MedHouseVal')
    axes[i].set_title(f'{col} vs MedHouseVal')

plt.tight_layout()
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.show()




