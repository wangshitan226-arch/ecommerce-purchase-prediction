# 步骤三：构建滑动窗口数据集详细说明

## 3.1 目的

将清洗后的数据划分为多个训练/验证窗口，实现滑动窗口验证策略，确保模型评估的可靠性。

## 3.2 滑动窗口策略回顾

基于步骤一的数据时间范围（2014-11-18 ~ 2014-12-18，共30天），设计8个滑动窗口：

| 窗口 | 训练数据（特征提取） | 候选集日期 | 标签日期 | 说明 |
|------|---------------------|-----------|---------|------|
| 窗口1 | 11.18 ~ 12.10 | 12.10 | 12.11 | 用23天预测第24天 |
| 窗口2 | 11.18 ~ 12.11 | 12.11 | 12.12 | 用24天预测第25天 |
| 窗口3 | 11.18 ~ 12.12 | 12.12 | 12.13 | 用25天预测第26天 |
| 窗口4 | 11.18 ~ 12.13 | 12.13 | 12.14 | 用26天预测第27天 |
| 窗口5 | 11.18 ~ 12.14 | 12.14 | 12.15 | 用27天预测第28天 |
| 窗口6 | 11.18 ~ 12.15 | 12.15 | 12.16 | 用28天预测第29天 |
| 窗口7 | 11.18 ~ 12.16 | 12.16 | 12.17 | 用29天预测第30天 |
| 窗口8 | 11.18 ~ 12.17 | 12.17 | 12.18 | 用30天预测第31天 |

**最终提交**：用11.18 ~ 12.18全部数据训练，预测12.19

## 3.3 关键概念

### 3.3.1 三个关键日期

每个窗口需要定义三个日期：

1. **feature_end_date**：特征提取截止日期
   - 用这个日期之前的所有历史数据提取特征
   - 例如：窗口8的feature_end_date = 2014-12-17

2. **candidate_date**：候选集日期
   - 预测这个日期的用户-商品对是否会购买
   - 提取该日期有行为的用户-商品对作为候选
   - 例如：窗口8的candidate_date = 2014-12-17

3. **label_date**：标签日期
   - 查看候选集在第二天是否购买
   - 购买=1，未购买=0
   - 例如：窗口8的label_date = 2014-12-18

### 3.3.2 数据划分示例（窗口8）

**历史数据（用于特征提取）**：
- 时间范围：2014-11-18 ~ 2014-12-17
- 用途：提取用户特征、商品特征、交互特征

**候选集**：
- 时间：2014-12-17
- 内容：当天有行为的用户-商品对
- 格式：user_id, item_id

**标签**：
- 时间：2014-12-18
- 内容：候选集中的用户-商品对是否在12-18购买
- 格式：user_id, item_id, label(0/1)

## 3.4 构建单个窗口的数据集

### 步骤1：加载清洗后的数据

读取步骤二生成的 `processed_data.csv`

### 步骤2：划分历史数据

```python
historical_data = df[df['datetime'].dt.date <= feature_end_date]
```

### 步骤3：构建候选集

```python
candidates = df[df['datetime'].dt.date == candidate_date][['user_id', 'item_id']].drop_duplicates()
```

### 步骤4：构建标签

```python
purchases = df[
    (df['datetime'].dt.date == label_date) & 
    (df['behavior_type'] == 4)
][['user_id', 'item_id']].drop_duplicates()

# 给候选集打标签
candidates['label'] = 0
candidates_with_label = candidates.merge(
    purchases, 
    on=['user_id', 'item_id'], 
    how='left', 
    indicator=True
)
candidates['label'] = (candidates_with_label['_merge'] == 'both').astype(int)
```

### 步骤5：保存窗口数据

每个窗口保存为独立文件，避免内存溢出：
- `window1_historical.csv` + `window1_candidates.csv`
- `window2_historical.csv` + `window2_candidates.csv`
- ...

## 3.5 数据泄露警告

### 严禁以下操作

1. **用未来数据提取特征**
   - ❌ 错误：用12月18日的数据提取特征，预测12月18日
   - ✅ 正确：只用12月17日之前的数据提取特征

2. **在训练集中混入验证数据**
   - ❌ 错误：训练集包含12月17日的数据，验证集也包含12月17日
   - ✅ 正确：训练集到12月16日，验证集是12月17日

3. **用标签日期之前的行为作为标签**
   - ❌ 错误：用12月17日的购买行为预测12月17日
   - ✅ 正确：用12月18日的购买行为作为12月17日的标签

## 3.6 预期输出

完成本步骤后，生成8个窗口的数据集，每个窗口包含：
- `window{N}_historical.csv`：历史数据（用于特征提取）
- `window{N}_candidates.csv`：候选集（带label列）

## 3.7 关键函数设计

### 函数1：build_single_window

```python
def build_single_window(df, feature_end_date, candidate_date, label_date):
    """
    构建单个窗口的数据集
    
    参数:
        df: 清洗后的数据框
        feature_end_date: 特征提取截止日期（datetime.date）
        candidate_date: 候选集日期（datetime.date）
        label_date: 标签日期（datetime.date）
    
    返回:
        historical_data: 历史数据（用于提取特征）
        candidates: 候选集（带label列）
    """
```

### 函数2：build_all_windows

```python
def build_all_windows(df, window_dates):
    """
    构建所有窗口的数据集
    
    参数:
        df: 清洗后的数据框
        window_dates: 窗口日期列表
    
    返回:
        保存8个窗口的数据文件
    """
```

## 3.8 注意事项

1. **日期格式**：使用 `datetime.date` 进行比较，避免时区问题
2. **去重**：候选集需要 `drop_duplicates()`，避免重复
3. **效率**：打标签时用merge比循环快得多
4. **内存**：每个窗口保存为独立文件，避免内存溢出
5. **时间顺序**：确保窗口按时间顺序排列

## 3.9 下一步

滑动窗口数据集构建完成后，进入**步骤四：特征工程**。
