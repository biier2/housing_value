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

#第二步，数据可视化
#看房价分布，横坐标是中位数房价，单位是100,000美金，纵坐标是于数据集中出现的频率
plt.figure(figsize=(8,5))
plt.hist(y,bins=50,edgecolor='black',alpha=0.7)
plt.axvline(x=5.0, color='red', linestyle='--', label='cap at 5.0')#截断线的风格是红色，在x=5.0的地方画出，风格是--.
plt.xlabel('MedHouseVal(unit:$100,000)')
plt.ylabel('frequency')
plt.title('房价中位数分布')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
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

#调参优化随机森林
from sklearn.model_selection import GridSearchCV    

#定义要搜索的候选参数
param_grid = {
    'n_estimators': [100, 200,300],  #树的数量
    'max_depth': [None, 10, 20],  #每棵树的最大深度
    'min_samples_split': [2, 5],    #内部节点再划分所需的最小样本数
    'min_samples_leaf': [1, 2]      #叶子节点最少样本数
}

print("\n正在进行随机森林的网格搜索调参...")
rf = RandomForestRegressor(random_state=42)

#使用GridSearchCV进行参数搜索，使用5折交叉验证,找到最优参数组合
grid_search = GridSearchCV(
    rf,param_grid,
    cv=5,
    scoring='r2',  #以R²作为评估指标
    n_jobs=-1,     #使用所有CPU核心加速计算
    verbose=1     #显示进度
)
grid_search.fit(X_train, y_train)

print(f"最佳参数组合: {grid_search.best_params_}")
print(f"最佳交叉验证R²: {grid_search.best_score_:.4f}")

#使用最佳参数训练最终模型
best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(X_test)

rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
r2_best = r2_score(y_test, y_pred_best)

print(f"调参前随机森林评估:")
print(f"RMSE: ${rmse_best*100000:,.0f}")
print(f"R²: {r2_best:.4f}")

print("\n调参后随机森林评估:")
print(f"  R² = {r2_best:.4f}, RMSE = ${rmse_best*100000:,.0f}")
print(f"\n提升: R² +{r2_best - r2:.4f}")




