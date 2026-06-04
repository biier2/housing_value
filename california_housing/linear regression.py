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

#数据预处理+特征工程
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

#划分数据集，训练第一个模型(线性回归)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

#划分训练集和测试集，比例为80%训练，20%测试
X_train, X_test, y_train, y_test = train_test_split(X_new_scaled, y, test_size=0.2, random_state=42)
print(f"训练集样本数: {X_train.shape[0]}, 测试集样本数: {X_test.shape[0]}")

#2.训练线性回归模型
lr = LinearRegression()
lr.fit(X_train, y_train)

#3.模型预测
y_pred = lr.predict(X_test)

#4.模型评估
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"线性回归模型评估:")
print(f"RMSE(均方根误差): ${rmse*100000:,.0f}  — 预测误差约这么多")
print(f"MAE(平均绝对误差): ${mae*100000:,.0f}  — 预测误差约这么多")
print(f"R² 决定系数: {r2:.4f} - 解释了 {r2*100:.2f}% 的方差")

#5.输出回归方程
print(f"回归方程:")
print(f"截距: {lr.intercept_:.4f}")
for name, coef in zip(X_new_scaled.columns, lr.coef_):
    sign = '+' if coef >= 0 else '-'
    print(f"{sign} {abs(coef):.4f} * {name}")







