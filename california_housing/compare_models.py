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
capped = (y == 5.0).sum()

X_new = X.copy()
X_new['Rooms_Per_Household'] = X['AveRooms'] / X['AveOccup']
X_new['Bedrooms_Per_Room'] = X['AveBedrms'] / X['AveRooms']
X_new['Population_Per_Household'] = X['Population'] / X['AveOccup']

#特征缩放 - 标准化
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_new_scaled = scaler.fit_transform(X_new)
X_new_scaled = pd.DataFrame(X_new_scaled, columns=X_new.columns)

#划分训练集和测试集，比例为80%训练，20%测试
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(X_new_scaled, y, test_size=0.2, random_state=42)
print(f"训练集样本数: {X_train.shape[0]}, 测试集样本数: {X_test.shape[0]}")

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

#定义模型列表
models = {
    '线性回归': LinearRegression(),
    '决策树回归': DecisionTreeRegressor(random_state=42),
    '随机森林回归': RandomForestRegressor(n_estimators=100, random_state=42),
    'K近邻回归': KNeighborsRegressor(n_neighbors=5)
}

#训练和评估每个模型
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
    print(f"{name}评估:RMSE: ${rmse*100000:,.0f}, MAE: ${mae*100000:,.0f}, R²: {r2:.4f}")

#汇总对比表
results_df = pd.DataFrame(results).T
results_df['RMSE($)'] = results_df['RMSE'] * 100000
results_df['MAE($)'] = results_df['MAE'] * 100000
print("\n模型性能对比:")
print(results_df[['R2', 'RMSE($)', 'MAE($)']].round(4).to_string())











