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

#合并特征和目标变量
df_all = X.copy()
df_all['MedHouseVal'] = y

plt.figure(figsize=(10,8))
sns.heatmap(df_all.corr(),annot=True,fmt='.2f',cmap='coolwarm')
plt.title('特征相关性热力图')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.show()




