"""
步骤二：数据处理（不筛选版本）
保留全部数据，只进行清洗和特征提取
"""

import pandas as pd
import numpy as np
from datetime import datetime
import gc

print("=" * 60)
print("步骤二：数据处理（保留全部数据）")
print("=" * 60)


def extract_user_region(geohash):
    """提取用户区域（geohash前4位或unknown）"""
    if pd.isna(geohash):
        return "unknown"
    return str(geohash)[:4]


def process_data():
    """主处理函数"""
    
    # 1. 读取原始数据（全量2300万行）
    print("\n【1】读取原始数据...")
    print("文件：fresh_comp_offline/tianchi_fresh_comp_train_user.csv")
    
    try:
        df = pd.read_csv('fresh_comp_offline/tianchi_fresh_comp_train_user.csv')
        print(f"✓ 成功读取 {len(df):,} 行数据")
        print(f"  内存占用: {df.memory_usage(deep=True).sum() / 1024**3:.2f} GB")
    except Exception as e:
        print(f"✗ 读取失败: {e}")
        return None
    
    # 2. 地理位置深度处理
    print("\n【2】地理位置深度处理...")
    print("  提取 user_region（geohash前4位或unknown）...")
    df['user_region'] = df['user_geohash'].apply(extract_user_region)
    
    region_counts = df['user_region'].value_counts()
    print(f"  区域数量: {len(region_counts)}")
    print(f"  unknown用户: {(df['user_region'] == 'unknown').sum():,} ({(df['user_region'] == 'unknown').mean()*100:.1f}%)")
    print(f"  Top 5 区域:")
    for region, count in region_counts.head(5).items():
        print(f"    {region}: {count:,}")
    
    # 3. 基础时间转换
    print("\n【3】基础时间转换...")
    df['datetime'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H')
    print(f"  ✓ time → datetime")
    
    # 4. 数据类型优化（节省内存）
    print("\n【4】数据类型优化...")
    print("  优化前内存: {:.2f} GB".format(df.memory_usage(deep=True).sum() / 1024**3))
    
    df['user_id'] = df['user_id'].astype(np.int32)
    df['item_id'] = df['item_id'].astype(np.int32)
    df['behavior_type'] = df['behavior_type'].astype(np.int8)
    df['item_category'] = df['item_category'].astype(np.int32)
    
    print("  优化后内存: {:.2f} GB".format(df.memory_usage(deep=True).sum() / 1024**3))
    
    # 5. 保留重复行为（关键！）
    print("\n【5】数据去重策略...")
    print(f"  数据量: {len(df):,} 行")
    print("  策略：保留所有重复行为（重复浏览=高购买意向）")
    print("  ✓ 不去重")
    
    # 6. 类别分布统计
    print("\n【6】类别分布...")
    behavior_counts = df['behavior_type'].value_counts().sort_index()
    behavior_map = {1: '浏览', 2: '收藏', 3: '加购物车', 4: '购买'}
    for btype, count in behavior_counts.items():
        pct = count / len(df) * 100
        print(f"    {btype} ({behavior_map[btype]}): {count:9,} ({pct:5.2f}%)")
    
    return df


def save_data(df):
    """保存处理后的数据"""
    print("\n【7】保存数据...")
    
    output_file = 'processed_data.csv'
    columns = [
        'user_id', 'item_id', 'behavior_type', 'item_category',
        'user_geohash', 'user_region',
        'datetime', 'time'
    ]
    
    df[columns].to_csv(output_file, index=False)
    print(f"✓ 已保存: {output_file}")
    print(f"  列数: {len(columns)}")
    print(f"  行数: {len(df):,}")
    return output_file


def print_report(df):
    """打印报告"""
    print("\n" + "=" * 60)
    print("数据处理报告")
    print("=" * 60)
    print(f"总行数: {len(df):,}")
    print(f"唯一用户: {df['user_id'].nunique():,}")
    print(f"唯一商品: {df['item_id'].nunique():,}")
    print(f"区域数量: {df['user_region'].nunique()}")
    print(f"内存占用: {df.memory_usage(deep=True).sum() / 1024**3:.2f} GB")
    
    print("\n数据列:")
    for col in df.columns:
        print(f"  - {col}: {df[col].dtype}")


if __name__ == "__main__":
    df = process_data()
    
    if df is not None:
        print_report(df)
        save_data(df)
        print("\n" + "=" * 60)
        print("✅ 步骤二完成！（保留全部数据）")
        print("=" * 60)
    else:
        print("\n✗ 失败")
