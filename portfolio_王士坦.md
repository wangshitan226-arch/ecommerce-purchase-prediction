本文档为毕业设计项目的技术总结，完整代码见附件。

---

# 基于XGBoost的电商用户次日购买行为预测

**作品集技术文档**

**作者：** 王士坦

**日期：** 2026年6月

---

## 1 项目概述

### 1.1 项目背景

电商平台的用户购买行为预测是推荐系统和精准营销的核心问题。准确预测用户次日是否会购买某件商品，可以帮助平台实现个性化推荐、优惠券精准投放和库存智能调度，从而提升转化率和用户满意度。本项目基于阿里云天池竞赛提供的淘宝用户行为数据，构建端到端的购买行为预测系统。

### 1.2 项目目标

- 基于用户历史行为数据，预测特定用户-商品对在次日是否会发生购买行为
- 解决极端类别不平衡问题（正负样本比约1:13500）
- 设计有效的特征工程方案，捕捉用户购买意向信号

### 1.3 技术栈

| 类别 | 工具 |
|------|------|
| 编程语言 | Python |
| 数据处理 | Pandas, NumPy |
| 机器学习 | XGBoost, LightGBM, Scikit-learn |
| 可视化 | Matplotlib |
| 超参数调优 | Optuna（贝叶斯优化） |

---

## 2 数据理解与探索

### 2.1 数据规模与字段说明

- **数据来源：** 阿里云天池竞赛（淘宝用户行为数据）
- **数据规模：** 2300万行用户行为记录，42万商品
- **时间范围：** 2014-11-18 ~ 2014-12-18（30天）

原始数据字段：

| 字段 | 说明 |
|------|------|
| user_id | 用户标识 |
| item_id | 商品标识 |
| behavior_type | 行为类型（1:浏览, 2:收藏, 3:加购物车, 4:购买） |
| item_category | 商品类别 |
| user_geohash | 用户地理位置（Geohash编码） |
| time | 行为时间（精确到小时） |

### 2.2 关键发现

**行为分布极不平衡：**

| 行为类型 | 占比 |
|----------|------|
| 浏览 | 94.56% |
| 收藏 | 2.54% |
| 加购物车 | 1.89% |
| 购买 | 1.00% |

浏览行为占绝对主导，购买行为仅占1%，这直接导致预测任务中正负样本极度不平衡。

**双12效应显著：** 双12当天数据量激增至平时的3-4倍，用户活跃度和购买行为出现明显峰值，需要在特征工程中专门处理。

**地理位置缺失严重：** user_geohash字段缺失率68.3%，需要合理的缺失值处理策略。

**EDA流程采用采样策略：** 面对2300万行原始数据，先采样10万行快速验证分析逻辑，再扩展到全量数据，兼顾效率与准确性。

> *行为分布饼图、每日数据量趋势图、双12效应对比图，详见PPT附件*

---

## 3 特征工程

特征工程是本项目的核心环节。基于业务理解和数据探索，设计了5大类共25-35个特征，经过特征选择后保留13个核心特征。

### 3.1 用户行为转化特征

**设计思路：** 用户的购买行为遵循"浏览→收藏→加购→购买"的漏斗模型，不同行为对购买意向的指示强度不同。

**关键特征：**

- **user_funnel_score（用户漏斗得分）：** 对不同行为赋予差异化权重，量化用户整体购买意向

> user_funnel_score = 收藏数 × 2 + 加购数 × 3 + 购买数 × 5

- **转化率特征：** 捕捉漏斗各环节的转化效率

> browse_to_fav_rate = 收藏数 / max(浏览数, 1)

> fav_to_cart_rate = 加购数 / max(收藏数, 1)

> cart_to_buy_rate = 购买数 / max(加购数, 1)

- **行为深度特征：** repeat_browse_count（重复浏览次数）、browse_after_fav（收藏后继续浏览）、multi_action_items（多行为商品数）

### 3.2 商品热度与转化特征

**设计思路：** 商品本身的热度和转化效率影响用户购买决策。热门商品和转化率高的商品更可能被购买。

- **item_popularity_score（商品热度得分）：**

> item_popularity_score = 浏览数 * 1 + 收藏数 * 2 + 加购数 * 3

- **item_conversion_rate（商品转化率）：** 被购买次数与被浏览次数的比值
- **item_view_growth_7d（7天浏览增长）：** 近期浏览趋势，捕捉商品热度变化

### 3.3 用户-商品交互深度特征（核心）

**设计思路：** 用户对特定商品的行为序列是最直接的购买意向信号。交互越深、越近、越多样，购买概率越高。这是本项目最重要的特征类别。

- **ui_weighted_action_score（时间加权行为得分）：** 核心特征，对用户-商品对的全部历史行为进行时间衰减加权

> ui_weighted_action_score = SUM[ w(bi) * 1/(1 + di) ]

其中 w(bi) 为行为权重（浏览=1, 收藏=2, 加购=3, 购买=5），di 为该行为距预测日的天数。衰减因子 1/(1+d) 使近期行为获得更高权重。

- **ui_has_fav_and_cart：** 同时收藏并加购，强购买意向信号（二值特征）
- **ui_browse_after_fav_cart：** 收藏/加购后继续浏览，表明用户在比较决策
- **ui_first_to_last_days：** 首次交互与末次交互的时间跨度，衡量用户关注持续度
- **ui_days_since_last_action：** 最后一次交互距今天数，衡量用户活跃度

### 3.4 地理位置匹配特征

**设计思路：** 用户与商品所在区域的匹配度可能影响购买决策（如物流时效）。

- **ui_location_match：** 用户区域与商品区域是否匹配
- 处理策略：提取geohash前4位作为user_region，缺失值标记为"unknown"

### 3.5 双12特殊特征

**设计思路：** 双12促销期间用户行为模式与日常显著不同，需要专门建模。

- **ui_double12_action_count：** 用户-商品对在双12期间的行为次数
- **user_double12_conversion_rate：** 用户在双12期间的转化率

### 3.6 特征选择

采用三阶段筛选流程，从25-35个原始特征中筛选出13个核心特征：

1. **IV值筛选：** 计算每个特征的信息价值（Information Value），删除IV < 0.02的特征
2. **方差阈值筛选：** 删除方差过低的特征（几乎无区分能力）
3. **相关性筛选：** 对相关系数 |r| > 0.9 的特征对，保留IV值更高的特征

### 3.7 类别不平衡处理

原始数据中正负样本比例约1:13500，直接训练会导致模型偏向负类。采用以下策略：

- **负采样：** 将负样本随机采样至正负比1:1000
- **scale_pos_weight：** 在XGBoost中设置scale_pos_weight=1000，在损失函数中放大正样本权重

---

## 4 模型训练与评估

### 4.1 滑动窗口验证策略

设计8个滑动窗口进行时序验证，每个窗口包含训练数据、候选集和标签：

| 窗口 | 特征数据范围 | 候选集日期 | 预测目标 |
|------|-------------|-----------|---------|
| 1 | 11-18 ~ 12-10 | 12-10 | 12-11是否购买 |
| 2 | 11-18 ~ 12-11 | 12-11 | 12-12是否购买 |
| ... | ... | ... | ... |
| 8 | 11-18 ~ 12-17 | 12-17 | 12-18是否购买 |

严格防止数据泄露：特征提取仅使用候选集日期及之前的数据，标签使用次日购买记录。

### 4.2 模型对比结果

采用5折分层交叉验证，8个窗口的平均结果如下：

| 模型 | 平均AUC | 平均F1 |
|------|---------|--------|
| LightGBM | 0.7777 | 0.0271 |
| XGBoost | 0.6357 | 0.1153 |

- LightGBM在AUC指标上表现更优，排序能力更强，最佳单窗口AUC达到0.922（窗口7）
- XGBoost在F1指标上表现更优，分类校准能力更强
- 两个模型各有优势，最终选择XGBoost作为提交模型，因竞赛评价更关注F1

### 4.3 特征重要性分析

基于LightGBM的gain类型特征重要性（5个窗口平均）：

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | user_purchase_rate | 410.17 |
| 2 | user_recent_7d_actions | 383.53 |
| 3 | user_cart_count | 378.01 |
| 4 | user_browse_count | 352.19 |
| 5 | user_lifetime_days | 347.29 |
| 6 | user_fav_count | 319.57 |
| 7 | user_buy_count | 306.03 |
| 8 | user_funnel_score | 301.53 |
| 9 | ui_is_recent_3d | 250.19 |
| 10 | item_popularity_score | 245.88 |

用户级特征占据主导地位，其中用户购买率（user_purchase_rate）是最重要的特征，说明用户历史购买习惯是预测未来购买行为的最强信号。

### 4.4 超参数调优

采用Optuna贝叶斯优化进行超参数搜索，XGBoost最终最佳参数：

| 参数 | 值 |
|------|-----|
| max_depth | 6 |
| learning_rate | 0.05 |
| subsample | 1.0 |
| colsample_bytree | 1.0 |
| scale_pos_weight | 1000 |

---

## 5 关键代码片段

### 5.1 滑动窗口构建

```python
def build_single_window(df, feature_end_date, candidate_date, label_date, window_id):
    # 1. 提取历史数据（从11月18日到feature_end_date）
    historical_data = df[
        (df['datetime'].dt.date >= data_start_date) &
        (df['datetime'].dt.date <= feature_end_date)
    ].copy()

    # 2. 构建候选集（candidate_date有行为的用户-商品对）
    candidates = df[df['datetime'].dt.date == candidate_date][['user_id', 'item_id']].drop_duplicates()

    # 3. 查找标签（label_date的购买记录）
    purchases = df[
        (df['datetime'].dt.date == label_date) & (df['behavior_type'] == 4)
    ][['user_id', 'item_id']].drop_duplicates()

    # 4. 给候选集打标签
    candidates_with_label = candidates.merge(
        purchases, on=['user_id', 'item_id'], how='left', indicator=True
    )
    candidates['label'] = (candidates_with_label['_merge'] == 'both').astype(int)
```

### 5.2 时间加权行为得分

```python
# 行为权重映射：浏览=1, 收藏=2, 加购=3, 购买=5
behavior_weights = {1: 1, 2: 2, 3: 3, 4: 5}

# 计算时间衰减因子：1/(1+距预测日天数)
historical_df['days_to_predict'] = (candidate_dt - historical_df['datetime']).dt.days
historical_df['decay_factor'] = 1 / (1 + historical_df['days_to_predict'])
historical_df['action_weight'] = historical_df['behavior_type'].map(behavior_weights)
historical_df['weighted_score'] = historical_df['action_weight'] * historical_df['decay_factor']

# 聚合到用户-商品对
ui_weighted = historical_df.groupby(['user_id', 'item_id'])['weighted_score'].sum().reset_index()
```

### 5.3 模型训练与交叉验证

```python
def cv_evaluate(X, y, params, model_type='xgb', n_folds=5):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    auc_scores, f1_scores = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        train_data = xgb.DMatrix(X_train, label=y_train)
        val_data = xgb.DMatrix(X_val, label=y_val)
        model = xgb.train(params, train_data, num_boost_round=1000,
                          evals=[(val_data, 'val')], early_stopping_rounds=50)

        y_pred = model.predict(val_data)
        auc_scores.append(roc_auc_score(y_val, y_pred))
        best_f1, _ = calculate_best_f1(y_val, y_pred)
        f1_scores.append(best_f1)

    return np.mean(auc_scores), np.mean(f1_scores)
```

---

## 6 项目总结与反思

### 6.1 核心成果

- 构建了完整的电商用户购买行为预测系统，涵盖数据探索、清洗、特征工程、模型训练和预测提交全流程
- 设计了5大类特征体系，其中时间加权行为得分（ui_weighted_action_score）有效捕捉了用户购买意向的时序衰减特性
- LightGBM最佳单窗口AUC达到0.922，证明特征工程方案在排序能力上的有效性
- 采用8个滑动窗口的时序验证策略，严格防止数据泄露，评估结果更贴近真实场景

### 6.2 遇到的挑战

- **极端类别不平衡：** 正负样本比1:13500，导致F1指标普遍偏低。负采样和scale_pos_weight虽有效缓解，但F1仍有较大提升空间
- **地理位置缺失：** 68.3%的geohash缺失率限制了地理特征的贡献，仅能作为辅助特征
- **模型选择权衡：** LightGBM排序能力强（AUC高），XGBoost分类校准好（F1高），两者无法同时最优

### 6.3 改进方向

- **深度学习方案：** 引入序列模型（如GRU/Transformer）建模用户行为序列，捕捉更丰富的时序模式
- **更精细的采样策略：** 尝试Focal Loss、难例挖掘等方法替代简单负采样
- **多模型融合：** 结合LightGBM和XGBoost的互补优势，通过Stacking或加权融合提升整体性能
- **实时特征更新：** 构建在线特征管道，支持实时预测场景
