"""
检查模型特征名
"""
import joblib
import xgboost as xgb

# 加载模型
model = joblib.load('models/final_xgb_model.pkl')

# 获取模型特征名
print("模型特征名:")
print(model.feature_names)
print(f"\n特征数量: {len(model.feature_names)}")

# 加载feature_cols.txt
with open('models/feature_cols.txt', 'r') as f:
    feature_cols = [line.strip() for line in f.readlines()]

print("\nfeature_cols.txt中的特征名:")
print(feature_cols)
print(f"\n特征数量: {len(feature_cols)}")

# 比较差异
model_features = set(model.feature_names)
file_features = set(feature_cols)

print("\n模型中有但文件中没有的特征:")
print(model_features - file_features)

print("\n文件中有但模型中没有的特征:")
print(file_features - model_features)
