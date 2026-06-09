# 步骤五：模型训练与选择

## 一、整体思路

### 1.1 评估策略
- **每个窗口独立训练与评估**：使用窗口 i 的 `window{i}_features.csv` 作为数据集
- **交叉验证**：在每个窗口内使用5折分层交叉验证，确保正负样本比例一致
- **模型稳定性**：记录每个窗口的指标（AUC、F1等），计算平均值评估模型稳定性

> **⚠️ 重要说明**：本阶段使用**采样后的数据**进行模型选择，交叉验证指标反映的是"采样后分布"下的性能。由于负采样改变了原始分布（从1:13500变为1:1000），这些指标的绝对值会比实际比赛环境偏高，但用于模型相对比较是公平的。最终模型将使用**全量数据+类别权重**重新训练。

### 1.2 模型选择流程
1. **基准测试**：使用默认参数在所有窗口上跑一遍，确定基准性能
2. **超参数调优**：在窗口2、3、4上进行调参（覆盖不同分布）
3. **验证窗口评估**：用窗口1和5评估调参后的模型，确认泛化能力
4. **最终验证**：用最佳参数在所有窗口上验证稳定性

### 1.3 最终模型训练
- 用全部历史数据（11.18~12.18）重新构造特征
- **特征工程复用**：使用与滑动窗口相同的 `extract_*_features` 函数
- **候选集构造**：12月18日有行为的用户-商品对
- **不使用负采样**，但训练时设置 `scale_pos_weight = 13500`（全量正负比例）
- 训练最终模型，预测12.19的候选集

---

## 二、数据加载与预处理

### 2.1 特征文件位置
```
windows/window1_features.csv
windows/window2_features.csv
windows/window3_features.csv
windows/window4_features.csv
windows/window5_features.csv
```

### 2.2 加载函数设计
```python
def load_window_features(window_id):
    """
    加载单个窗口的特征数据
    
    参数:
        window_id: 窗口编号(1-5)
    
    返回:
        X: 特征矩阵
        y: 标签
        feature_cols: 特征列名列表
    """
    df = pd.read_csv(f'windows/window{window_id}_features.csv')
    
    # 分离特征和标签
    exclude_cols = ['user_id', 'item_id', 'label', 'candidate_date']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df['label']
    
    return X, y, feature_cols
```

### 2.3 特征标准化说明
LightGBM对特征尺度不敏感，但以下特征已在对数变换处理：
- `user_funnel_score_log`: 用户漏斗得分的对数变换
- 其他计数特征保持原始值

**无需额外标准化**，但需确保训练前特征与滑动窗口阶段一致。

---

## 三、模型选择

### 3.1 候选模型对比
| 模型 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| LightGBM | 速度快、内存效率高、准确率高 | 对异常值敏感 | 大规模数据首选 |
| XGBoost | 精度高、正则化完善 | 训练较慢 | 中小规模数据 |
| CatBoost | 自动处理类别特征 | 训练最慢 | 类别特征多 |

**策略**：
1. 首先用LightGBM（默认参数）建立基准
2. 用XGBoost（默认参数）进行对比验证
3. 选择验证集F1更高的模型进行调参
4. 若时间允许，可对两个模型都进行调参后对比

### 3.2 LightGBM默认参数
```python
default_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'scale_pos_weight': 1000  # 负采样后比例1:1000
}
```

### 3.3 XGBoost默认参数
```python
xgb_default_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'scale_pos_weight': 1000,
    'verbosity': 0
}
```

---

## 四、评估指标

### 4.1 核心指标
- **AUC**: 衡量排序能力，对不平衡数据鲁棒
- **F1-Score**: 比赛官方指标，综合精确率和召回率

### 4.2 F1计算方式
```python
def calculate_best_f1(y_true, y_pred_proba):
    """
    计算最佳F1分数及对应阈值
    
    参数:
        y_true: 真实标签
        y_pred_proba: 预测概率
    
    返回:
        best_f1: 最佳F1分数
        best_threshold: 最佳阈值
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    
    return best_f1, best_threshold
```

---

## 五、交叉验证策略

### 5.1 分层K折交叉验证
```python
from sklearn.model_selection import StratifiedKFold

def cv_evaluate(X, y, params, n_folds=5, model_type='lgb'):
    """
    分层交叉验证评估
    
    参数:
        X: 特征矩阵
        y: 标签
        params: 模型参数
        n_folds: 折数
        model_type: 'lgb' 或 'xgb'
    
    返回:
        mean_auc: 平均AUC
        mean_f1: 平均F1
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    auc_scores = []
    f1_scores = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        auc, best_f1, _ = train_evaluate(X_train, y_train, X_val, y_val, params, model_type)
        auc_scores.append(auc)
        f1_scores.append(best_f1)
    
    return np.mean(auc_scores), np.mean(f1_scores)
```

### 5.2 时间划分验证（备选）
```python
# 用窗口1-3训练，窗口4验证
train_windows = [1, 2, 3]
val_windows = [4]

# 合并训练数据
X_train = pd.concat([load_window_features(i)[0] for i in train_windows])
y_train = pd.concat([load_window_features(i)[1] for i in train_windows])

# 验证数据
X_val, y_val, _ = load_window_features(val_windows[0])
```

---

## 六、超参数调优

### 6.1 调参范围
| 参数 | 范围 | 说明 |
|------|------|------|
| num_leaves | [15, 31, 63] | 控制模型复杂度 |
| learning_rate | [0.01, 0.05, 0.1] | 学习率 |
| min_child_samples | [10, 20, 50] | 最小叶子样本数 |
| subsample | [0.6, 0.8, 1.0] | 行采样比例 |
| colsample_bytree | [0.6, 0.8, 1.0] | 列采样比例 |
| reg_alpha | [0, 0.1, 0.5] | L1正则化 |
| reg_lambda | [0, 0.1, 0.5] | L2正则化 |

### 6.2 网格搜索策略
```python
param_grid = {
    'num_leaves': [15, 31, 63],
    'learning_rate': [0.05, 0.1],
    'min_child_samples': [10, 20],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}
```

### 6.3 贝叶斯优化（推荐）
使用Optuna进行高效调参：
```python
import optuna

def objective(trial):
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'num_leaves': trial.suggest_int('num_leaves', 15, 63),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 1.0),
        'verbose': -1,
        'scale_pos_weight': 1000
    }
    
    # 在窗口2、3、4上评估
    mean_auc = 0
    for window_id in [2, 3, 4]:
        X, y, _ = load_window_features(window_id)
        auc, _ = cv_evaluate(X, y, params, n_folds=3)
        mean_auc += auc
    
    return mean_auc / 3

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

---

## 七、训练与评估流程

### 7.1 基准测试流程
```
对于每个窗口 i in [1, 2, 3, 4, 5]:
    1. 加载窗口i的特征数据
    2. 进行5折分层交叉验证
    3. 记录平均AUC和F1
    4. 保存结果

计算所有窗口的平均指标作为基准
```

### 7.2 调参与验证流程
```
1. 在窗口2、3、4上进行网格搜索/贝叶斯优化
2. 选择验证F1最高的参数组合
3. 【验证窗口】用窗口1和5评估调参后的模型，确认泛化能力
4. 若窗口1和5性能提升，则接受该参数；否则调整调参策略
5. 用最佳参数在所有窗口上重新验证
6. 比较调参前后性能提升
```

### 7.3 模型对比
对比不同模型的性能：
- LightGBM（默认参数）
- LightGBM（调优后参数）
- XGBoost（默认参数）
- XGBoost（调优后参数）

选择平均F1最高的模型作为最终模型。

---

## 八、注意事项

### 8.1 正样本极少问题
- 窗口1只有15个正样本，5折交叉验证每折仅3个正样本
- **解决方案**：
  - 增加折数（如10折）
  - 使用简单训练+全量验证（不划分）
  - 合并多个窗口数据后再划分

### 8.2 类别权重设置
- **采样后数据**：`scale_pos_weight=1000`（比例1:1000）
- **全量数据**：`scale_pos_weight=13500`（原始比例约1:13500）

### 8.3 内存管理
- 每个窗口特征文件约10-20MB
- 同时加载5个窗口约100MB，内存充足
- **最终模型训练时**：全量数据约2300万行，内存压力大
  - **解决方案**：
    - 使用 `dtype` 优化（如int32代替int64）
    - 分块处理特征工程
    - 使用Dask进行分布式处理

### 8.4 随机种子
- 设置固定随机种子（42）确保结果可复现
- 交叉验证、模型训练、负采样都需设置

---

## 九、输出文件

### 9.1 模型文件
```
models/baseline_lgb_model.pkl          # 基准模型
models/tuned_lgb_model.pkl             # 调优后模型
models/final_model.pkl                 # 最终模型
```

### 9.2 评估结果
```
results/baseline_results.csv           # 基准测试结果
results/tuning_results.csv             # 调参过程记录
results/model_comparison.csv           # 模型对比结果
results/best_params.json               # 最佳参数
```

### 9.3 特征重要性
```
results/feature_importance.csv         # 特征重要性排序
results/feature_importance.png         # 特征重要性可视化
```

---

## 十、后续步骤

### 10.1 确定最佳模型后
1. 用最佳参数在全部5个窗口上训练
2. 保存模型和参数
3. 生成特征重要性分析

### 10.2 最终模型训练
1. 用全部历史数据（11.18~12.18）重新构造特征
   - 复用 `extract_*_features` 函数
   - 候选集：12月18日有行为的用户-商品对
2. 设置 `scale_pos_weight = 13500`（全量比例）
3. 使用最佳参数训练
4. 预测12.19的候选集

### 10.3 最佳阈值确定
```python
# 在验证集（或全量训练集的交叉验证）上确定最佳阈值
y_val_pred_proba = model.predict(X_val)
best_f1, best_threshold = calculate_best_f1(y_val, y_val_pred_proba)
print(f"最佳阈值: {best_threshold:.4f}, 对应F1: {best_f1:.4f}")

# 保存最佳阈值
import json
with open('results/best_threshold.json', 'w') as f:
    json.dump({'threshold': best_threshold, 'f1': best_f1}, f)
```

### 10.4 提交文件生成
```python
# 加载最终模型
model = joblib.load('models/final_model.pkl')

# 加载最佳阈值
with open('results/best_threshold.json', 'r') as f:
    threshold_info = json.load(f)
best_threshold = threshold_info['threshold']

# 预测测试集
y_pred_proba = model.predict(X_test)

# 使用最佳阈值转换为二进制预测
y_pred = (y_pred_proba >= best_threshold).astype(int)

# 生成提交文件
submission = pd.DataFrame({
    'user_id': test_df['user_id'],
    'item_id': test_df['item_id'],
    'predicted': y_pred
})
submission.to_csv('submission.csv', index=False)
print(f"提交文件已生成: {len(submission)} 条预测")
print(f"预测正样本数: {submission['predicted'].sum()}")
```

---

## 十一、快速验证 checklist

- [ ] 能成功加载5个窗口的特征文件
- [ ] 交叉验证能正常运行
- [ ] 基准测试得到合理的AUC和F1
- [ ] 调参过程能正常进行
- [ ] 验证窗口（1和5）性能提升确认
- [ ] 能保存和加载模型
- [ ] 能生成特征重要性分析
- [ ] 能确定并保存最佳阈值

---

## 十二、参考指标

### 12.1 预期性能范围
| 指标 | 基准值 | 调优后 | 说明 |
|------|--------|--------|------|
| AUC | 0.75-0.80 | 0.80-0.85 | 越高越好 |
| F1 | 0.10-0.15 | 0.15-0.25 | 比赛核心指标 |

### 12.2 过拟合判断
- 训练AUC >> 验证AUC（差距>0.1）
- 不同窗口性能差异大（>0.1）
- **解决方案**：增加正则化、减少特征、早停

---

**下一步**：编写 `step5_model_training.py` 实现上述流程
