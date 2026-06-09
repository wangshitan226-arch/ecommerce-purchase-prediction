"""
步骤三：构建滑动窗口数据集
使用D:\thesis\课程作业\数据挖掘\fresh_comp_offline\processed_data.csv
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import gc
import os

print("=" * 60)
print("步骤三：构建滑动窗口数据集")
print("=" * 60)


def build_single_window(df, feature_end_date, candidate_date, label_date, window_id):
    """
    构建单个窗口的数据集
    
    参数:
        df: 清洗后的数据框
        feature_end_date: 特征提取截止日期（datetime.date）
        candidate_date: 候选集日期（datetime.date）
        label_date: 标签日期（datetime.date）
        window_id: 窗口编号
    
    返回:
        historical_data: 历史数据（用于提取特征）
        candidates: 候选集（带label列）
    """
    print(f"\n  窗口{window_id}:")
    print(f"    特征数据: 2014-11-18 ~ {feature_end_date}")
    print(f"    候选集: {candidate_date}")
    print(f"    标签: {label_date}")
    
    # 数据开始日期
    data_start_date = datetime(2014, 11, 18).date()
    
    # 1. 提取历史数据（从11月18日到feature_end_date）
    historical_data = df[
        (df['datetime'].dt.date >= data_start_date) & 
        (df['datetime'].dt.date <= feature_end_date)
    ].copy()
    
    # 2. 构建候选集（candidate_date有行为的用户-商品对）
    candidates = df[df['datetime'].dt.date == candidate_date][['user_id', 'item_id']].drop_duplicates()
    
    # 3. 查找标签（label_date的购买记录）
    purchases = df[
        (df['datetime'].dt.date == label_date) & 
        (df['behavior_type'] == 4)
    ][['user_id', 'item_id']].drop_duplicates()
    
    # 4. 给候选集打标签（使用merge，比循环快）
    candidates_with_label = candidates.merge(
        purchases, 
        on=['user_id', 'item_id'], 
        how='left', 
        indicator=True
    )
    candidates['label'] = (candidates_with_label['_merge'] == 'both').astype(int)
    
    # 计算天数
    days_count = (feature_end_date - data_start_date).days + 1
    
    print(f"    历史数据: {len(historical_data):,} 行（{days_count}天）")
    print(f"    候选集: {len(candidates):,} 对")
    print(f"    正样本: {candidates['label'].sum()}")
    print(f"    正样本比例: {candidates['label'].mean()*100:.2f}%")
    
    return historical_data, candidates


def save_window_data(historical_data, candidates, window_id):
    """保存单个窗口的数据"""
    # 创建输出目录
    output_dir = 'windows'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 保存历史数据
    hist_file = f'{output_dir}/window{window_id}_historical.csv'
    historical_data.to_csv(hist_file, index=False)
    
    # 保存候选集
    cand_file = f'{output_dir}/window{window_id}_candidates.csv'
    candidates.to_csv(cand_file, index=False)
    
    print(f"    ✓ 已保存: window{window_id}_historical.csv ({len(historical_data):,}行), window{window_id}_candidates.csv ({len(candidates):,}对)")


def build_all_windows(df):
    """构建所有滑动窗口"""
    print("\n【构建滑动窗口】...")
    
    # 定义8个窗口的日期
    # 从12月10日开始，到12月17日结束
    window_start = datetime(2014, 12, 10).date()
    
    total_candidates = 0
    total_positive = 0
    
    for i in range(8):
        candidate_date = window_start + timedelta(days=i)
        label_date = candidate_date + timedelta(days=1)
        feature_end_date = candidate_date  # 包含candidate_date当天的数据
        
        # 构建单个窗口
        historical_data, candidates = build_single_window(
            df, feature_end_date, candidate_date, label_date, i+1
        )
        
        # 保存窗口数据
        save_window_data(historical_data, candidates, i+1)
        
        # 统计
        total_candidates += len(candidates)
        total_positive += candidates['label'].sum()
        
        # 释放内存
        del historical_data, candidates
        gc.collect()
    
    return total_candidates, total_positive


def print_summary(total_candidates, total_positive):
    """打印汇总信息"""
    print("\n" + "=" * 60)
    print("滑动窗口构建完成")
    print("=" * 60)
    print(f"总窗口数: 8")
    print(f"总候选集大小: {total_candidates:,}")
    print(f"总正样本数: {total_positive}")
    print(f"平均正样本比例: {total_positive/total_candidates*100:.2f}%")
    print(f"\n输出目录: windows/")


# 主程序
if __name__ == "__main__":
    # 1. 加载清洗后的数据（使用你处理的文件）
    print("\n【1】加载清洗后的数据...")
    print("文件：fresh_comp_offline/processed_data.csv")
    try:
        df = pd.read_csv('fresh_comp_offline/processed_data.csv')
        df['datetime'] = pd.to_datetime(df['datetime'])
        print(f"✓ 成功加载 {len(df):,} 行数据")
    except Exception as e:
        print(f"✗ 加载失败: {e}")
        exit(1)
    
    # 2. 构建所有窗口
    total_candidates, total_positive = build_all_windows(df)
    
    # 3. 打印汇总
    print_summary(total_candidates, total_positive)
    
    print("\n" + "=" * 60)
    print("✅ 步骤三完成！")
    print("=" * 60)
    print("\n下一步：步骤四 - 特征工程")
