# 步骤一：数据采样与探索（EDA）详细说明

## 1.1 目的

理解数据结构，快速验证代码逻辑，为后续特征工程和模型训练做准备。

## 1.2 为什么先采样？

原始数据有**2300万行**，直接处理会：
- 内存占用过大（可能超过10GB）
- 运行速度极慢
- 调试困难

**解决方案**：先读取前10万行，快速理解数据结构，验证代码逻辑。

## 1.3 数据文件说明

### 文件位置
- 用户行为数据：`fresh_comp_offline/tianchi_fresh_comp_train_user.csv`
- 商品子集数据：`fresh_comp_offline/tianchi_fresh_comp_train_item.csv`

### 用户行为数据字段
| 字段名 | 类型 | 说明 |
|--------|------|------|
| user_id | int64 | 用户标识 |
| item_id | int64 | 商品标识 |
| behavior_type | int64 | 行为类型（1=浏览，2=收藏，3=加购物车，4=购买） |
| user_geohash | object | 用户位置（可能为空） |
| item_category | int64 | 商品分类标识 |
| time | object | 行为时间（格式：YYYY-MM-DD HH） |

## 1.4 具体操作步骤

### 第1步：导入必要的库

需要导入的库：
- `pandas`：数据处理
- `numpy`：数值计算
- `matplotlib`：可视化（可选）

### 第2步：读取数据样本

使用 `pd.read_csv()` 的 `nrows` 参数，只读取前10万行：

```python
df = pd.read_csv('fresh_comp_offline/tianchi_fresh_comp_train_user.csv', nrows=100000)
```

### 第3步：查看数据基本信息

**查看形状**：
- `df.shape`：返回 (行数, 列数)

**查看前5行**：
- `df.head()`：查看数据长什么样

**查看数据类型**：
- `df.dtypes`：看每列是什么类型

**查看统计信息**：
- `df.describe()`：数值列的统计信息（均值、标准差、最值等）

### 第4步：处理时间字段

原始时间格式是字符串，需要转换成 `datetime` 类型方便处理：

```python
df['datetime'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H')
```

### 第5步：分析时间范围

查看数据覆盖的时间范围：
- 最早时间：`df['datetime'].min()`
- 最晚时间：`df['datetime'].max()`

### 第6步：分析行为类型分布

统计每种行为类型的数量：
- 1 = 浏览
- 2 = 收藏
- 3 = 加购物车
- 4 = 购买

使用 `value_counts()` 统计分布。

### 第7步：分析用户和商品数量

统计唯一值数量：
- `df['user_id'].nunique()`：唯一用户数
- `df['item_id'].nunique()`：唯一商品数
- `df['item_category'].nunique()`：商品类别数

### 第8步：按天统计数据量

查看每天有多少条记录，了解数据分布是否均匀：

```python
daily_counts = df.groupby(df['datetime'].dt.date).size()
```

## 1.5 预期输出

完成本步骤后，你应该知道：
1. 数据有多少行、多少列
2. 每列的数据类型
3. 时间范围（从哪天到哪天）
4. 行为类型分布（浏览最多，购买最少）
5. 有多少不同的用户、商品、类别
6. 每天的数据量分布

## 1.6 注意事项

1. **内存管理**：采样数据只占内存约几十MB，全量数据会占几GB
2. **时间格式**：转换时间时要注意格式 `%Y-%m-%d %H`
3. **数据顺序**：CSV文件可能不是按时间排序的，不要假设数据有序
4. **缺失值**：`user_geohash` 列可能有很多空值，这是正常的

## 1.7 下一步

完成EDA后，进入**步骤二：构建滑动窗口数据集**。
