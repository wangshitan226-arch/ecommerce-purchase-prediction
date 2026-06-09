# E-commerce Purchase Prediction

基于XGBoost的电商用户次日购买行为预测系统

## 项目简介

本项目基于阿里云天池竞赛提供的淘宝用户行为数据（2300万行），构建端到端的购买行为预测系统，预测特定用户-商品对在次日是否会发生购买行为。

## 技术栈

- Python, Pandas, NumPy
- XGBoost, LightGBM, Scikit-learn
- Optuna (贝叶斯超参数优化)
- Matplotlib, Seaborn

## 项目结构

```
├── step1_EDA.py                  # 数据探索与可视化
├── step2_data_processing.py      # 数据清洗与预处理
├── step3_sliding_window.py       # 滑动窗口数据集构建
├── step4_feature_engineering.py  # 特征工程（核心）
├── step5_model_training.py       # 模型训练与评估
├── step6_prediction_final.py     # 最终预测与提交
├── fresh_comp_offline/           # 原始数据目录
├── windows/                      # 滑动窗口数据
├── models/                       # 训练好的模型
└── results/                      # 评估结果与可视化
```

## 项目流程

### 1. 数据探索 (EDA)
- 原始数据2300万行，先采样10万行快速验证
- 行为分布：浏览94.56%，收藏2.54%，加购1.89%，购买1.00%
- 双12当天数据量激增至平时的3-4倍
- user_geohash缺失率68.3%

### 2. 数据清洗与预处理
- 保留重复行为（重复浏览=高购买意向信号）
- 时间特征深度提取：hour, dayofweek, time_segment, is_weekend, is_near_double12
- 地理位置处理：提取geohash前4位作为user_region
- 数据类型优化：int64 -> int32/int8节省内存

### 3. 滑动窗口验证
- 设计8个滑动窗口进行时序验证
- 严格防止数据泄露：特征提取仅使用历史数据
- 候选集：当天有行为的用户-商品对
- 标签：次日是否购买

### 4. 特征工程（核心）
设计了5大类共25-35个特征：

**用户行为转化特征：**
- user_funnel_score = 收藏数 * 2 + 加购数 * 3 + 购买数 * 5
- 转化率特征：browse_to_fav_rate, fav_to_cart_rate, cart_to_buy_rate

**商品热度特征：**
- item_popularity_score = 浏览数 * 1 + 收藏数 * 2 + 加购数 * 3
- item_conversion_rate, item_view_growth_7d

**用户-商品交互深度特征（核心）：**
- ui_weighted_action_score = SUM[ w(bi) * 1/(1 + di) ]
- ui_has_fav_and_cart, ui_browse_after_fav_cart

**地理位置匹配特征：**
- ui_location_match

**双12特殊特征：**
- ui_double12_action_count, user_double12_conversion_rate

特征选择：IV值筛选 -> 方差阈值 -> 相关性筛选，最终保留13个核心特征

### 5. 模型训练与评估

| 模型 | 平均AUC | 平均F1 |
|------|---------|--------|
| LightGBM | 0.7777 | 0.0271 |
| XGBoost | 0.6357 | 0.1153 |

- LightGBM最佳单窗口AUC: 0.922（窗口7）
- 超参数调优：Optuna贝叶斯优化
- 类别不平衡处理：负采样(1:1000) + scale_pos_weight=1000

### 6. 特征重要性 Top 5

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | user_purchase_rate | 410.17 |
| 2 | user_recent_7d_actions | 383.53 |
| 3 | user_cart_count | 378.01 |
| 4 | user_browse_count | 352.19 |
| 5 | user_lifetime_days | 347.29 |

## 运行方式

```bash
# 1. 数据探索
python step1_EDA.py

# 2. 数据清洗
python step2_data_processing.py

# 3. 构建滑动窗口
python step3_sliding_window.py

# 4. 特征工程
python step4_feature_engineering.py

# 5. 模型训练
python step5_model_training.py

# 6. 预测提交
python step6_prediction_final.py
```

## 作者

王士坦 - 大数据管理与应用本科 / 信息资源管理硕士
