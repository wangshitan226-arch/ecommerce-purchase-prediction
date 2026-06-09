"""
阿里云天池竞赛 - 商品购买预测
使用PyTorch实现推荐系统

作者：AI Assistant
日期：2026-03-23
"""

import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子，保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

print("=" * 60)
print("🎉 阿里云天池竞赛 - 商品购买预测")
print("=" * 60)

# ============================================
# 1. 加载数据
# ============================================
print("\n【1】加载数据...")

user_data = pd.read_csv('fresh_comp_offline/tianchi_fresh_comp_train_user.csv')
item_data = pd.read_csv('fresh_comp_offline/tianchi_fresh_comp_train_item.csv')

print(f"用户行为数据: {user_data.shape}")
print(f"商品子集数据: {item_data.shape}")

# 转换时间格式
user_data['datetime'] = pd.to_datetime(user_data['time'], format='%Y-%m-%d %H')

# ============================================
# 2. 构建训练集
# ============================================
print("\n【2】构建训练集...")

# 预测目标日期
predict_date = pd.to_datetime('2014-12-19')
candidate_date = pd.to_datetime('2014-12-18')

# 获取12月19日的购买记录作为标签
purchases_on_predict_date = user_data[
    (user_data['datetime'] == predict_date) & 
    (user_data['behavior_type'] == 4)
][['user_id', 'item_id']].drop_duplicates()

# 使用12月18日的用户-商品对作为候选
candidates = user_data[
    user_data['datetime'] == candidate_date
][['user_id', 'item_id']].drop_duplicates()

# 添加标签
candidates['label'] = candidates.apply(
    lambda row: 1 if ((purchases_on_predict_date['user_id'] == row['user_id']) & 
                      (purchases_on_predict_date['item_id'] == row['item_id'])).any() 
                else 0, 
    axis=1
)

print(f"候选集大小: {len(candidates)}")
print(f"正样本数: {candidates['label'].sum()}")
print(f"正样本比例: {candidates['label'].mean()*100:.2f}%")

# ============================================
# 3. 特征工程
# ============================================
print("\n【3】特征工程...")

def extract_features(user_data, candidates, end_date):
    """提取特征函数"""
    historical_data = user_data[user_data['datetime'] < end_date].copy()
    features = candidates.copy()
    
    # 1. 用户特征
    user_stats = historical_data.groupby('user_id').agg({
        'item_id': 'count',
        'behavior_type': lambda x: (x == 4).sum()
    }).reset_index()
    user_stats.columns = ['user_id', 'user_total_actions', 'user_total_purchases']
    user_stats['user_purchase_rate'] = user_stats['user_total_purchases'] / (user_stats['user_total_actions'] + 1e-8)
    features = features.merge(user_stats, on='user_id', how='left')
    
    # 2. 商品特征
    item_stats = historical_data.groupby('item_id').agg({
        'user_id': 'count',
        'behavior_type': lambda x: (x == 4).sum()
    }).reset_index()
    item_stats.columns = ['item_id', 'item_total_views', 'item_total_purchases']
    item_stats['item_conversion_rate'] = item_stats['item_total_purchases'] / (item_stats['item_total_views'] + 1e-8)
    features = features.merge(item_stats, on='item_id', how='left')
    
    # 3. 用户-商品交互特征
    user_item_stats = historical_data.groupby(['user_id', 'item_id']).agg({
        'behavior_type': [
            'count',
            lambda x: (x == 1).sum(),
            lambda x: (x == 2).sum(),
            lambda x: (x == 3).sum(),
            lambda x: (x == 4).sum()
        ]
    }).reset_index()
    user_item_stats.columns = ['user_id', 'item_id', 'ui_total_actions', 
                                'ui_view_count', 'ui_fav_count', 'ui_cart_count', 'ui_purchase_count']
    features = features.merge(user_item_stats, on=['user_id', 'item_id'], how='left')
    
    action_cols = ['ui_total_actions', 'ui_view_count', 'ui_fav_count', 'ui_cart_count', 'ui_purchase_count']
    for col in action_cols:
        features[col] = features[col].fillna(0)
    
    # 4. 时间特征
    last_action_time = historical_data.groupby(['user_id', 'item_id'])['datetime'].max().reset_index()
    last_action_time.columns = ['user_id', 'item_id', 'last_action_time']
    features = features.merge(last_action_time, on=['user_id', 'item_id'], how='left')
    features['days_since_last_action'] = (end_date - features['last_action_time']).dt.total_seconds() / (24 * 3600)
    features['days_since_last_action'] = features['days_since_last_action'].fillna(30)
    
    # 5. 类别特征
    item_category_map = historical_data[['item_id', 'item_category']].drop_duplicates()
    features = features.merge(item_category_map, on='item_id', how='left')
    
    return features.fillna(0)

# 提取特征
feature_data = extract_features(user_data, candidates, candidate_date)

# 选择特征列
feature_columns = [col for col in feature_data.columns 
                   if col not in ['user_id', 'item_id', 'label', 'last_action_time']]

print(f"特征数量: {len(feature_columns)}")

# ============================================
# 4. 准备训练数据
# ============================================
print("\n【4】准备训练数据...")

X = feature_data[feature_columns].values
y = feature_data['label'].values

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 转换为PyTorch张量
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")

# 创建数据加载器
from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

batch_size = 256
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ============================================
# 5. 定义模型
# ============================================
print("\n【5】定义神经网络模型...")

class RecommendationNet(nn.Module):
    def __init__(self, input_size):
        super(RecommendationNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer3(x)
        x = self.sigmoid(x)
        return x

input_size = len(feature_columns)
model = RecommendationNet(input_size)

# 损失函数和优化器
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

print(f"模型结构: {input_size} -> 64 -> 32 -> 1")

# ============================================
# 6. 训练模型
# ============================================
print("\n【6】训练模型...")

def evaluate_model(model, data_loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)
    
    return total_loss / len(data_loader), correct / total

num_epochs = 50
best_val_loss = float('inf')

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    train_loss = epoch_loss / len(train_loader)
    val_loss, val_acc = evaluate_model(model, val_loader, criterion)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    # 保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pth')

print(f"\n最佳验证损失: {best_val_loss:.4f}")

# 加载最佳模型
model.load_state_dict(torch.load('best_model.pth'))

# ============================================
# 7. 模型评估
# ============================================
print("\n【7】模型评估...")

model.eval()
with torch.no_grad():
    val_predictions = model(X_val_tensor)
    val_probs = val_predictions.numpy().flatten()
    val_preds = (val_probs > 0.5).astype(int)

precision = precision_score(y_val, val_preds)
recall = recall_score(y_val, val_preds)
f1 = f1_score(y_val, val_preds)

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

# ============================================
# 8. 生成预测结果
# ============================================
print("\n【8】生成预测结果...")

# 构建测试候选集
test_candidate_date = pd.to_datetime('2014-12-18')
test_candidates = user_data[
    user_data['datetime'] == test_candidate_date
][['user_id', 'item_id']].drop_duplicates()

print(f"测试候选集: {len(test_candidates)}")

# 提取测试特征
test_features = extract_features(user_data, test_candidates, test_candidate_date)

# 准备测试数据
X_test = test_features[feature_columns].values
X_test_scaled = scaler.transform(X_test)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

# 预测
model.eval()
with torch.no_grad():
    test_predictions = model(X_test_tensor)
    test_probs = test_predictions.numpy().flatten()

test_features['predict_prob'] = test_probs

# 选择Top-K
k = int(len(test_features) * 0.01)  # Top 1%
top_k_predictions = test_features.nlargest(k, 'predict_prob')

# 生成提交文件
submission = top_k_predictions[['user_id', 'item_id']].copy()
submission['user_id'] = submission['user_id'].astype(str)
submission['item_id'] = submission['item_id'].astype(str)
submission = submission.drop_duplicates()

output_file = 'tianchi_mobile_recommendation_predict.csv'
submission.to_csv(output_file, index=False, encoding='utf-8')

print(f"\n预测结果已保存: {output_file}")
print(f"预测结果数: {len(submission)}")
print(f"唯一用户数: {submission['user_id'].nunique()}")
print(f"唯一商品数: {submission['item_id'].nunique()}")

print("\n" + "=" * 60)
print("🎉 完成！可以提交结果到天池竞赛了！")
print("=" * 60)
