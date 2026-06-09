"""
步骤六：最终预测与提交文件生成（最终版）
使用训练好的模型预测12月19日的用户购买行为
基于窗口8的特征数据进行预测
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("步骤六：最终预测与提交文件生成（最终版）")
print("=" * 60)

# ==================== 1. 加载模型和参数 ====================
print("\n[1] 加载模型和参数...")

# 加载模型
model = joblib.load('models/final_xgb_model.pkl')
print("  [OK] 模型已加载: models/final_xgb_model.pkl")

# 获取模型实际的特征名
model_feature_names = model.feature_names
print(f"  [OK] 模型特征数量: {len(model_feature_names)}")
print(f"  模型特征: {model_feature_names}")

# ==================== 2. 加载窗口8特征数据 ====================
print("\n[2] 加载窗口8特征数据...")

# 加载窗口8的特征数据
window8_df = pd.read_csv('windows/window8_features.csv')
print(f"  [OK] 窗口8特征数据: {len(window8_df)} 行")

# 获取窗口8的特征列
exclude_cols = ['user_id', 'item_id', 'label', 'candidate_date']
window8_feature_cols = [col for col in window8_df.columns if col not in exclude_cols]
print(f"  窗口8特征数量: {len(window8_feature_cols)}")
print(f"  窗口8特征: {window8_feature_cols}")

# ==================== 3. 特征对齐 ====================
print("\n[3] 特征对齐...")

# 检查缺失的特征
missing_cols = set(model_feature_names) - set(window8_feature_cols)
extra_cols = set(window8_feature_cols) - set(model_feature_names)

print(f"  缺失的特征: {missing_cols}")
print(f"  额外的特征: {extra_cols}")

# 添加缺失的特征（用0填充）
for col in missing_cols:
    window8_df[col] = 0
    print(f"    添加缺失特征 {col} = 0")

# 只保留模型需要的特征，按模型期望的顺序
X = window8_df[model_feature_names]
user_item_pairs = window8_df[['user_id', 'item_id']]

print(f"  [OK] 特征矩阵形状: {X.shape}")

# ==================== 4. 预测 ====================
print("\n[4] 预测...")

# XGBoost预测
dtest = xgb.DMatrix(X)
y_pred_proba = model.predict(dtest)

print(f"  预测完成，共 {len(y_pred_proba)} 条预测")
print(f"  预测概率范围: [{y_pred_proba.min():.6f}, {y_pred_proba.max():.6f}]")
print(f"  预测概率均值: {y_pred_proba.mean():.6f}")

# 添加到结果
results = user_item_pairs.copy()
results['predict_proba'] = y_pred_proba

# ==================== 5. 生成提交文件 ====================
print("\n[5] 生成提交文件...")

# 使用阈值筛选正样本
threshold = 0.5
positive_preds = results[results['predict_proba'] >= threshold]

if len(positive_preds) == 0:
    positive_preds = results.nlargest(100, 'predict_proba')
    print(f"  无超过阈值{threshold}的预测，取Top 100")
else:
    print(f"  预测正样本数: {len(positive_preds)}")

# 生成提交文件
submission = positive_preds[['user_id', 'item_id']].copy()
submission = submission.drop_duplicates()

# 保存为CSV
output_file = 'tianchi_mobile_recommendation_predict.csv'
submission.to_csv(output_file, index=False)

print(f"  [OK] 提交文件已生成: {output_file}")
print(f"  共 {len(submission)} 条预测结果")

# 显示部分结果
print("\n  预测结果样例（Top 10）:")
top_results = results.nlargest(10, 'predict_proba')[['user_id', 'item_id', 'predict_proba']]
for _, row in top_results.iterrows():
    print(f"    user_id={row['user_id']}, item_id={row['item_id']}, prob={row['predict_proba']:.6f}")

print("\n" + "=" * 60)
print("[DONE] 预测完成！")
print("=" * 60)
print(f"\n提交文件: tianchi_mobile_recommendation_predict.csv")
print(f"预测购买对数: {len(submission)}")
