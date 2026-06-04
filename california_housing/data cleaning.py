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

#第三步，数据预处理+特征工程
#1.处理缺失值
print("缺失值统计:")
print(X.isnull().sum())
print(y.isnull().sum())

#2.检查目标变量截断 - 统计等于5.0的样本数量
capped = (y == 5.0).sum()
print(f"截断样本数量(MedHouseVal == 5.0): {capped}")
print(f"占总样本比例: {capped / len(y)*100:.2%}")

#3.特征工程 - 创建新特征
X_new = X.copy()
X_new['Rooms_Per_Household'] = X['AveRooms'] / X['AveOccup']
X_new['Bedrooms_Per_Room'] = X['AveBedrms'] / X['AveRooms']
X_new['Population_Per_Household'] = X['Population'] / X['AveOccup']

print("\n新特征预览:")
print(X_new[['Rooms_Per_Household', 'Bedrooms_Per_Room', 'Population_Per_Household']].head())

#4.特征缩放 - 标准化
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_new_scaled = scaler.fit_transform(X_new)
X_new_scaled = pd.DataFrame(X_new_scaled, columns=X_new.columns)

print("\n标准化后特征预览(均值≈0, 标准差≈1):")
print(X_new_scaled.describe().round(2).loc[['mean', 'std']])









