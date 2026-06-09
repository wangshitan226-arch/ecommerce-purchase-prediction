"""
步骤一：数据采样与探索（EDA）
详细说明见 step1_EDA.md
"""

import pandas as pd
import numpy as np

print("=" * 60)
print("步骤一：数据采样与探索（EDA）")
print("=" * 60)

# 第1步：读取数据样本（只读10万行）
print("\n【1】读取数据样本...")
df = pd.read_csv(
    'fresh_comp_offline/tianchi_fresh_comp_train_user.csv'
)


# 第2步：查看数据形状
print("\n【2】数据基本信息：")
print(f"数据形状: {df.shape}")
print(f"行数: {df.shape[0]}, 列数: {df.shape[1]}")

# 第3步：查看前5行
print("\n【3】前5行数据：")
print(df.head())

# 第4步：查看数据类型
print("\n【4】数据类型：")
print(df.dtypes)

# 第5步：查看统计信息
print("\n【5】统计信息：")
print(df.describe())

# 第6步：处理时间字段
print("\n【6】处理时间字段...")
df['datetime'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H')
print("✓ 时间转换完成")

# 第7步：分析时间范围
print("\n【7】时间范围分析：")
print(f"最早时间: {df['datetime'].min()}")
print(f"最晚时间: {df['datetime'].max()}")
print(f"时间跨度: {(df['datetime'].max() - df['datetime'].min()).days} 天")

# 第8步：分析行为类型分布
print("\n【8】行为类型分布：")
behavior_counts = df['behavior_type'].value_counts().sort_index()
behavior_map = {1: '浏览', 2: '收藏', 3: '加购物车', 4: '购买'}
for btype, count in behavior_counts.items():
    percentage = count / len(df) * 100
    print(f"  {btype} ({behavior_map[btype]}): {count:6d} 次 ({percentage:5.2f}%)")

# 第9步：分析用户和商品数量
print("\n【9】用户和商品统计：")
print(f"唯一用户数: {df['user_id'].nunique():,}")
print(f"唯一商品数: {df['item_id'].nunique():,}")
print(f"商品类别数: {df['item_category'].nunique():,}")

# 第10步：按天统计数据量
print("\n【10】每天数据量统计：")
daily_counts = df.groupby(df['datetime'].dt.date).size().sort_index()
print(daily_counts)

# 第11步：检查缺失值
print("\n【11】缺失值检查：")
missing = df.isnull().sum()
print(missing[missing > 0])

print("\n" + "=" * 60)
print("✅ 步骤一完成！")
print("=" * 60)
print("\n关键发现：")
print(f"- 数据时间范围: {df['datetime'].min().date()} ~ {df['datetime'].max().date()}")
print(f"- 购买行为占比: {behavior_counts.get(4, 0) / len(df) * 100:.2f}%")
print(f"- 用户总数: {df['user_id'].nunique():,}")
print(f"- 商品总数: {df['item_id'].nunique():,}")
print("\n下一步：步骤二 - 数据处理")
