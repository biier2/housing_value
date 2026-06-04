"""
随机森林网格搜索调参（独立子项目）
- 自包含：加载数据 → 特征工程 → 基线模型 → 网格搜索 → 对比
- 可直接运行，不依赖其他文件
"""
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Windows UTF-8 输出
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# 1. 加载数据 + 特征工程（与主流程一致）
# ============================================================
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name='MedHouseVal')

X_new = X.copy()
X_new['Rooms_Per_Household']    = X['AveRooms'] / X['AveOccup']
X_new['Bedrooms_Per_Room']      = X['AveBedrms'] / X['AveRooms']
X_new['Population_Per_Household'] = X['Population'] / X['AveOccup']

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_new)
X_scaled = pd.DataFrame(X_scaled, columns=X_new.columns)

# 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")

# ============================================================
# 2. 基线随机森林（调参前）
# ============================================================
rf_baseline = RandomForestRegressor(n_estimators=100, random_state=42)
rf_baseline.fit(X_train, y_train)

y_pred_before = rf_baseline.predict(X_test)
r2_before = r2_score(y_test, y_pred_before)
rmse_before = np.sqrt(mean_squared_error(y_test, y_pred_before))

print(f"\n调参前（默认参数）:")
print(f"  R^2 = {r2_before:.4f},  RMSE = ${rmse_before*100000:,.0f}")

# ============================================================
# 3. 网格搜索
# ============================================================
param_grid = {
    'n_estimators':      [100, 200, 300],   # 树的数量
    'max_depth':         [None, 10, 20],    # 每棵树最大深度
    'min_samples_split': [2, 5],            # 内部节点最少样本数
    'min_samples_leaf':  [1, 2],            # 叶节点最少样本数
}

print(f"\n搜索空间: {3}×{3}×{2}×{2} = {3*3*2*2} 种组合 × 5折 = {3*3*2*2*5} 次训练")
print("正在搜索最优参数（可能需要 1-2 分钟）...\n")

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=5,               # 5折交叉验证
    scoring='r2',       # 以 R^2 为评分标准
    n_jobs=-1,          # 使用全部 CPU 核心
    verbose=1,          # 显示进度
)
grid_search.fit(X_train, y_train)

# ============================================================
# 4. 调参后评估
# ============================================================
print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证 R^2: {grid_search.best_score_:.4f}")

best_rf = grid_search.best_estimator_
y_pred_after = best_rf.predict(X_test)

r2_after = r2_score(y_test, y_pred_after)
rmse_after = np.sqrt(mean_squared_error(y_test, y_pred_after))

print(f"\n调参后（最优参数）:")
print(f"  R^2 = {r2_after:.4f},  RMSE = ${rmse_after*100000:,.0f}")

# ============================================================
# 5. 对比
# ============================================================
print(f"\n{'='*50}")
print(f"提升总结")
print(f"{'='*50}")
print(f"  R^2:   {r2_before:.4f}  →  {r2_after:.4f}  (+{r2_after - r2_before:.4f})")
print(f"  RMSE: ${rmse_before*100000:,.0f}  →  ${rmse_after*100000:,.0f}  (-${(rmse_before - rmse_after)*100000:,.0f})")
