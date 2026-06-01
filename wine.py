"""
葡萄酒数据集机器学习分析
=======================================
- 使用 sklearn 内置的 load_wine 数据集
- 多元线性回归：预测脯氨酸 (proline)
- 简单线性回归：用颜色强度预测酒精度
- 逻辑回归：分类葡萄酒品种

数据集：178 个样本，13 个特征，3 个类别（葡萄酒品种）
"""

import sys
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')

# 在 Windows 上强制使用 UTF-8 编码输出
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# 特征名称中英文映射
# ============================================================
FEATURE_NAMES_CN = {
    'alcohol':                          '酒精度',
    'malic_acid':                       '苹果酸',
    'ash':                              '灰分',
    'alcalinity_of_ash':                '灰分碱度',
    'magnesium':                        '镁',
    'total_phenols':                    '总酚',
    'flavanoids':                       '黄酮类化合物',
    'nonflavanoid_phenols':             '非黄酮类酚',
    'proanthocyanins':                  '原花青素',
    'color_intensity':                  '颜色强度',
    'hue':                              '色调',
    'od280/od315_of_diluted_wines':    '稀释葡萄酒OD280/OD315',
    'proline':                          '脯氨酸',
}

CLASS_NAMES_CN = {
    'class_0': '品种0',
    'class_1': '品种1',
    'class_2': '品种2',
}

def cn(name):
    """将英文特征名转为中文，如果没有映射则返回原名"""
    return FEATURE_NAMES_CN.get(name, name)

# ============================================================
# 1. 加载葡萄酒数据集
# ============================================================
print("=" * 70)
print("第一部分：葡萄酒数据集概览")
print("=" * 70)

wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = pd.Series(wine.target, name='class')

print(f"\n样本数量：{X.shape[0]}")
print(f"特征数量：{X.shape[1]}")
print(f"类别数量：{wine.target_names.shape[0]}")
cn_features = [cn(f) for f in wine.feature_names]
cn_targets = [CLASS_NAMES_CN.get(t, t) for t in wine.target_names]
print(f"\n特征名称：{cn_features}")
print(f"类别名称：{cn_targets}")

print("\n" + "-" * 50)
print("前 5 行数据：")
print("-" * 50)
X_cn = X.copy()
X_cn.columns = [cn(c) for c in X.columns]
print(X_cn.head().to_string())

print(f"\n类别分布：\n{y.value_counts().to_string()}")

print("\n" + "-" * 50)
print("数据统计描述：")
print("-" * 50)
print(X_cn.describe().round(2).to_string())

# ============================================================
# 2. 多元线性回归：预测脯氨酸 (proline)
# ============================================================
print("\n\n" + "=" * 70)
print("第二部分：多元线性回归 - 预测脯氨酸 (Proline)")
print("=" * 70)

target_feature = 'proline'
feature_cols = [col for col in wine.feature_names if col != target_feature]

X_reg = X[feature_cols].values
y_reg = wine.data[:, wine.feature_names.index(target_feature)]

print(f"\n目标变量：{cn(target_feature)}")
cn_feature_cols = [cn(c) for c in feature_cols]
print(f"预测变量（{len(feature_cols)} 个）：{cn_feature_cols}")

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42 
    #test_size测试集比例为20%，random_state为固定随机种子
)

# 标准化处理
scaler = StandardScaler() 
X_train_scaled = scaler.fit_transform(X_train) #在训练集上fit，获取均值和标准值
X_test_scaled = scaler.transform(X_test) #将相同的参数应用到测试集上

# 训练线性回归模型
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

# 进行预测
y_pred = lr.predict(X_test_scaled)

# 模型评估
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n模型性能：")
print(f"  R² 决定系数：   {r2:.4f}")
print(f"  均方误差 MSE：   {mse:.4f}")
print(f"  均方根误差 RMSE： {rmse:.4f}")
print(f"  平均绝对误差 MAE： {mae:.4f}")

# 输出回归方程（基于标准化变量）
print(f"\n回归方程（标准化变量）：")
intercept = lr.intercept_
coef = lr.coef_

terms = []
for name, c in zip(feature_cols, coef):
    sign = "+" if c >= 0 else "-"
    terms.append(f"{sign} {abs(c):.4f} * {cn(name)}_标准化")

equation = "脯氨酸_标准化 = " + " ".join(terms).lstrip("+ ") + f" + {intercept:.4f}"
print(f"  {equation}")

# 特征重要性（按系数绝对值排序）
print(f"\n特征重要性（按 |系数| 降序排列）：")
coef_df = pd.DataFrame({
    '特征': [cn(f) for f in feature_cols],
    '系数': coef,
    '绝对值': np.abs(coef)
}).sort_values('绝对值', ascending=False)

max_coef = coef_df['绝对值'].max()
for _, row in coef_df.iterrows():
    bar_len = int(row['绝对值'] / max_coef * 40)
    bar = "|" + "=" * bar_len
    print(f"  {row['特征']:>20s}  {row['系数']:>10.4f}  {bar}")

# 实际值 vs 预测值
print(f"\n测试集实际值 vs 预测值（前 10 个样本）：")
print(f"{'实际值':>10s}  {'预测值':>10s}  {'误差':>10s}  {'误差率':>10s}")
print("-" * 50)
for actual, pred in zip(y_test[:10], y_pred[:10]):
    error = actual - pred
    error_rate = abs(error) / actual * 100 if actual != 0 else 0
    print(f"{actual:>10.2f}  {pred:>10.2f}  {error:>10.2f}  {error_rate:>9.2f}%")

# 原始单位下的回归方程（未经标准化）
print(f"\n回归方程（原始单位，基于未标准化数据拟合）：")
lr_raw = LinearRegression()
lr_raw.fit(X_train, y_train)
raw_terms = []
for name, c in zip(feature_cols, lr_raw.coef_):
    sign = "+" if c >= 0 else "-"
    raw_terms.append(f"{sign} {abs(c):.4f} * {cn(name)}")
raw_eq = "脯氨酸 = " + " ".join(raw_terms).lstrip("+ ") + f" + {lr_raw.intercept_:.4f}"
print(f"  {raw_eq}")

# ============================================================
# 3. 简单线性回归：用颜色强度预测酒精度
# ============================================================
print("\n\n" + "=" * 70)
print("第三部分：简单线性回归 - 用颜色强度预测酒精度")
print("=" * 70)

X_simple = X[['color_intensity']].values
y_simple = wine.data[:, wine.feature_names.index('alcohol')]

X_s_train, X_s_test, y_s_train, y_s_test = train_test_split(
    X_simple, y_simple, test_size=0.2, random_state=42
)

lr_simple = LinearRegression()
lr_simple.fit(X_s_train, y_s_train)
y_s_pred = lr_simple.predict(X_s_test)

slope = lr_simple.coef_[0]
intercept_s = lr_simple.intercept_
r2_s = r2_score(y_s_test, y_s_pred)
rmse_s = np.sqrt(mean_squared_error(y_s_test, y_s_pred))

print(f"\n一元回归方程：")
print(f"  酒精度 = {intercept_s:.4f} + ({slope:.4f}) * 颜色强度")
if slope >= 0:
    print(f"  即：     酒精度 = {intercept_s:.4f} + {abs(slope):.4f} * 颜色强度")
else:
    print(f"  即：     酒精度 = {intercept_s:.4f} - {abs(slope):.4f} * 颜色强度")

print(f"\n模型性能：")
print(f"  R² 决定系数：  {r2_s:.4f}")
print(f"  均方根误差 RMSE：{rmse_s:.4f}")

print(f"\n方程解读：")
print(f"  截距 {intercept_s:.4f}：当 颜色强度 = 0 时 酒精度 的理论值")
print(f"  斜率 {slope:.4f}：颜色强度 每增加 1，酒精度 变化 {slope:.4f}")

# ============================================================
# 4. 逻辑回归分类：预测葡萄酒品种
# ============================================================
print("\n\n" + "=" * 70)
print("第四部分：逻辑回归分类 - 预测葡萄酒品种")
print("=" * 70)

X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
    X.values, y.values, test_size=0.2, random_state=42, stratify=y.values
)

scaler_cls = StandardScaler()
X_cls_train_scaled = scaler_cls.fit_transform(X_cls_train)
X_cls_test_scaled = scaler_cls.transform(X_cls_test)

# 多项逻辑回归（softmax 多分类）
logreg = LogisticRegression(max_iter=5000, random_state=42)
logreg.fit(X_cls_train_scaled, y_cls_train)

y_cls_pred = logreg.predict(X_cls_test_scaled)
accuracy = accuracy_score(y_cls_test, y_cls_pred)

print(f"\n分类结果：")
print(f"  准确率：{accuracy:.4f}（{accuracy*100:.2f}%）")

print(f"\n分类报告：")
print(classification_report(
    y_cls_test, y_cls_pred,
    target_names=cn_targets
))

print(f"混淆矩阵：")
cm = confusion_matrix(y_cls_test, y_cls_pred)
cm_df = pd.DataFrame(cm, index=cn_targets, columns=cn_targets)
print(cm_df.to_string())

# 每个类别的逻辑回归决策函数
print(f"\nSoftmax 决策函数（每个类别 {X.shape[1]} 个特征系数）：")
for i, class_name in enumerate(wine.target_names):
    cn_class = CLASS_NAMES_CN.get(class_name, class_name)
    print(f"\n  类别：{cn_class}")
    terms = []
    for j, feat_name in enumerate(wine.feature_names):
        c = logreg.coef_[i][j]
        terms.append(f"{c:+.4f}*{cn(feat_name)}")
    print(f"    z_{i} = {logreg.intercept_[i]:.4f} " + " ".join(terms))

print(f"\nSoftmax 概率公式：")
print(f"  P(类别_k | x) = exp(z_k) / (exp(z_0) + exp(z_1) + exp(z_2))")

# ============================================================
# 5. 总结
# ============================================================
print("\n\n" + "=" * 70)
print("第五部分：总结")
print("=" * 70)
print(f"""
  1. 多元线性回归（预测 脯氨酸）：
     - R² = {r2:.4f}（12 个特征解释了 {r2*100:.1f}% 的方差）
     - 方程：脯氨酸 = b0 + b1*酒精度 + b2*苹果酸 + ... + b12*稀释葡萄酒OD280/OD315

  2. 简单线性回归（颜色强度 → 酒精度）：
     - R² = {r2_s:.4f}
     - 方程：酒精度 = {intercept_s:.4f} + {slope:.4f} * 颜色强度
     - 含义：每增加 1 单位颜色强度，酒精度增加约 {slope:.4f}

  3. 逻辑回归分类（预测葡萄酒品种）：
     - 准确率：{accuracy:.4f}（{accuracy*100:.1f}%）
     - 方法：Softmax 多项逻辑回归
     - 3 个类别各有独立的线性决策边界

  核心结论：
  葡萄酒数据集中像脯氨酸这样的连续特征可以用线性回归较好地建模
  （R² 约 {r2:.2f}，使用了全部 12 个特征）。对于分类任务，逻辑回归
  能够以超过 {accuracy*100:.1f}% 的准确率区分 3 个葡萄酒品种。
""")
