"""
特征重要性分析（独立子项目）
- 随机森林内置重要性 vs 排列重要性（更可靠）
- 可视化 + 结论
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# 1. 数据准备（与之前一致）
# ============================================================
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name='MedHouseVal')

X_new = X.copy()
X_new['Rooms_Per_Household']    = X['AveRooms'] / X['AveOccup']
X_new['Bedrooms_Per_Room']      = X['AveBedrms'] / X['AveRooms']
X_new['Population_Per_Household'] = X['Population'] / X['AveOccup']

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_new), columns=X_new.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 用最优参数训练
rf = RandomForestRegressor(
    n_estimators=300, max_depth=None,
    min_samples_split=2, min_samples_leaf=2,
    random_state=42
)
rf.fit(X_train, y_train)

# ============================================================
# 2. 随机森林内置特征重要性
# ============================================================
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]  # 从大到小排序


print("特征重要性排名（随机森林内置）:")
print(f"{'排名':<5} {'特征':<30} {'重要性':>10}")
print("-" * 50)
for rank, i in enumerate(indices, 1):
    print(f"{rank:<5} {X_scaled.columns[i]:<30} {importances[i]:>10.4f}")

# ============================================================
# 3. 排列重要性（更可靠的方法）
# ============================================================
# 原理：随机打乱某一列，看预测误差上升多少。上升越多越重要
perm_result = permutation_importance(
    rf, X_test, y_test,
    n_repeats=10,        # 重复10次取平均
    random_state=42,
    scoring='r2'         # 看R^2下降多少
)

perm_idx = np.argsort(perm_result.importances_mean)[::-1]

print(f"\n{'='*70}")
print("排列重要性排名（打乱该列后 R^2 下降幅度）:")
print(f"{'排名':<5} {'特征':<30} {'重要性':>10} {'+/-':>10}")
print("-" * 50)
for rank, i in enumerate(perm_idx, 1):
    mean_val = perm_result.importances_mean[i]
    std_val = perm_result.importances_std[i]
    print(f"{rank:<5} {X_scaled.columns[i]:<30} {mean_val:>10.4f} {std_val:>10.4f}")

# ============================================================
# 4. 可视化对比
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：内置重要性
axes[0].barh([X_scaled.columns[i] for i in indices[::-1]],
             [importances[i] for i in indices[::-1]])
axes[0].set_title('随机森林内置重要性')
axes[0].set_xlabel('重要性')

# 右图：排列重要性
axes[1].barh([X_scaled.columns[i] for i in perm_idx[::-1]],
             [perm_result.importances_mean[i] for i in perm_idx[::-1]],
             xerr=[perm_result.importances_std[i] for i in perm_idx[::-1]])
axes[1].set_title('排列重要性（打乱后 R^2 下降）')
axes[1].set_xlabel('R^2 下降幅度')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.tight_layout()
plt.show()

# ============================================================
# 5. 最终总结
# ============================================================
y_pred = rf.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n{'='*70}")
print("最终总结")
print(f"{'='*70}")
print(f"最佳模型: 随机森林 (n_estimators=300, max_depth=None)")
print(f"最终 R^2:  {r2:.4f}  (解释了 {r2*100:.1f}% 的房价方差)")
print(f"最终 RMSE: ${rmse*100000:,.0f}")

print(f"\n最重要的 3 个预测因子:")
top3 = [X_scaled.columns[i] for i in perm_idx[:3]]
for i, name in enumerate(top3, 1):
    print(f"  {i}. {name}")

print(f"\n模型局限性:")
print(f"  1. 数据来自1990年加州普查，已过时30+年")
print(f"  2. 目标变量在$50万处截断（13%的样本）")
print(f"  3. 特征仅含人口普查数据，缺少学区、交通等关键房价因素")
print(f"  4. 预测误差约±${rmse*100000:,.0f}，高房价区误差更大")








