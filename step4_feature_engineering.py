"""
步骤四：特征工程
基于滑动窗口数据提取特征

改进点：
1. 转化率特征在用户-商品对级别计算漏斗
2. 时间加权得分先聚合再merge，优化内存
3. 增加特征选择（方差阈值、相关性筛选）
4. 补充地理位置、双12、用户生命周期特征
5. 动态负采样比例
6. 保存特征名称列表
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import gc
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("步骤四：特征工程（改进版）")
print("=" * 60)


# ==================== 工具函数 ====================

def calculate_iv(feature, target, n_bins=10):
    """
    计算信息价值(Information Value)
    
    参数:
        feature: 特征值数组
        target: 目标变量数组
        n_bins: 分箱数
    
    返回:
        iv: 信息价值
    """
    # 处理缺失值和无穷值
    feature = np.nan_to_num(feature, nan=0, posinf=0, neginf=0)
    
    # 等频分箱
    try:
        bins = pd.qcut(feature, q=n_bins, duplicates='drop', retbins=True)[1]
        if len(bins) < 3:
            return 0
    except:
        return 0
    
    # 计算WOE和IV
    df = pd.DataFrame({'feature': feature, 'target': target})
    df['bin'] = pd.cut(df['feature'], bins=bins, include_lowest=True)
    
    grouped = df.groupby('bin')['target'].agg(['count', 'sum'])
    grouped.columns = ['total', 'bad']
    grouped['good'] = grouped['total'] - grouped['bad']
    
    # 避免除零
    grouped['bad_rate'] = grouped['bad'] / np.maximum(grouped['bad'].sum(), 1)
    grouped['good_rate'] = grouped['good'] / np.maximum(grouped['good'].sum(), 1)
    
    # 计算WOE
    grouped['woe'] = np.log(np.maximum(grouped['good_rate'], 0.0001) / np.maximum(grouped['bad_rate'], 0.0001))
    grouped['iv'] = (grouped['good_rate'] - grouped['bad_rate']) * grouped['woe']
    
    return grouped['iv'].sum()


def select_features_by_iv(features_df, feature_cols, target_col='label', iv_threshold=0.02):
    """
    基于IV值选择特征
    
    参数:
        features_df: 特征DataFrame
        feature_cols: 特征列名列表
        target_col: 目标列名
        iv_threshold: IV阈值
    
    返回:
        selected_features: 选中的特征列表
        iv_scores: 各特征IV值
    """
    print(f"\n  【特征选择 - IV值筛选】...")
    print(f"    IV阈值: {iv_threshold}")
    
    iv_scores = {}
    
    for col in feature_cols:
        try:
            iv = calculate_iv(features_df[col].values, features_df[target_col].values)
            iv_scores[col] = iv
        except:
            iv_scores[col] = 0
    
    # 筛选高IV特征
    selected_features = [col for col, iv in iv_scores.items() if iv >= iv_threshold]
    
    # 按IV值排序
    sorted_iv = sorted(iv_scores.items(), key=lambda x: x[1], reverse=True)
    
    print(f"    原始特征数: {len(feature_cols)}")
    print(f"    选中特征数: {len(selected_features)}")
    print(f"\n    Top 10 特征IV值:")
    for col, iv in sorted_iv[:10]:
        mark = "✓" if iv >= iv_threshold else "✗"
        print(f"      {mark} {col}: {iv:.4f}")
    
    return selected_features, iv_scores


def remove_high_correlation(features_df, feature_cols, corr_threshold=0.95):
    """
    移除高相关性特征
    
    参数:
        features_df: 特征DataFrame
        feature_cols: 特征列名列表
        corr_threshold: 相关性阈值
    
    返回:
        selected_features: 筛选后的特征列表
    """
    print(f"\n  【特征选择 - 相关性筛选】...")
    print(f"    相关性阈值: {corr_threshold}")
    
    if len(feature_cols) < 2:
        return feature_cols
    
    # 计算相关系数矩阵
    corr_matrix = features_df[feature_cols].corr().abs()
    
    # 上三角矩阵
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # 找出高相关性特征对
    to_drop = set()
    for col in upper.columns:
        high_corr = upper[col][upper[col] > corr_threshold].index.tolist()
        to_drop.update(high_corr)
    
    selected_features = [col for col in feature_cols if col not in to_drop]
    
    print(f"    移除特征数: {len(to_drop)}")
    print(f"    剩余特征数: {len(selected_features)}")
    
    return selected_features


# ==================== 特征提取函数 ====================

def extract_user_features(historical_df, candidate_date):
    """
    提取用户特征
    
    参数:
        historical_df: 历史数据DataFrame
        candidate_date: 候选集日期
    
    返回:
        user_features: 用户特征DataFrame
    """
    print("\n  【提取用户特征】...")
    
    # 1. 基础行为统计
    user_stats = historical_df.groupby('user_id').agg({
        'item_id': 'count',  # 总行为次数
        'behavior_type': [
            lambda x: (x == 1).sum(),  # 浏览次数
            lambda x: (x == 2).sum(),  # 收藏次数
            lambda x: (x == 3).sum(),  # 加购次数
            lambda x: (x == 4).sum()   # 购买次数
        ]
    }).reset_index()
    
    user_stats.columns = ['user_id', 'user_total_actions', 
                          'user_browse_count', 'user_fav_count', 
                          'user_cart_count', 'user_buy_count']
    
    # 2. 用户转化漏斗得分
    user_stats['user_funnel_score'] = (
        user_stats['user_fav_count'] * 2 + 
        user_stats['user_cart_count'] * 3 + 
        user_stats['user_buy_count'] * 5
    )
    
    # 对数变换处理长尾分布
    user_stats['user_funnel_score_log'] = np.log1p(user_stats['user_funnel_score'])
    
    # 3. 用户全局转化率（作为基准）
    user_stats['user_purchase_rate'] = (
        user_stats['user_buy_count'] / 
        np.maximum(user_stats['user_total_actions'], 1)
    )
    
    # 4. 用户活跃度（最近7天行为数）
    candidate_dt = pd.to_datetime(candidate_date)
    recent_7d = historical_df[
        historical_df['datetime'] >= candidate_dt - timedelta(days=7)
    ].groupby('user_id').size().reset_index(name='user_recent_7d_actions')
    user_stats = user_stats.merge(recent_7d, on='user_id', how='left')
    user_stats['user_recent_7d_actions'] = user_stats['user_recent_7d_actions'].fillna(0)
    
    # 5. 用户生命周期特征
    user_first_action = historical_df.groupby('user_id')['datetime'].min().reset_index()
    user_first_action.columns = ['user_id', 'user_first_action_date']
    user_first_action['user_lifetime_days'] = (
        candidate_dt - user_first_action['user_first_action_date']
    ).dt.days
    
    # 新用户标识（首次行为在7天内）
    user_first_action['user_is_new'] = (user_first_action['user_lifetime_days'] <= 7).astype(int)
    
    user_stats = user_stats.merge(
        user_first_action[['user_id', 'user_lifetime_days', 'user_is_new']], 
        on='user_id', 
        how='left'
    )
    
    # 6. 双12特殊特征（如果历史数据包含双12）
    double12_date = pd.to_datetime('2014-12-12')
    if historical_df['datetime'].min() <= double12_date <= historical_df['datetime'].max():
        double12_actions = historical_df[
            historical_df['datetime'].dt.date == double12_date.date()
        ].groupby('user_id').agg({
            'behavior_type': [
                'count',
                lambda x: (x == 4).sum()
            ]
        }).reset_index()
        double12_actions.columns = ['user_id', 'user_d12_actions', 'user_d12_buys']
        user_stats = user_stats.merge(double12_actions, on='user_id', how='left')
        user_stats[['user_d12_actions', 'user_d12_buys']] = user_stats[['user_d12_actions', 'user_d12_buys']].fillna(0)
    
    print(f"    完成，共 {len(user_stats)} 个用户的特征")
    
    return user_stats


def extract_item_features(historical_df, candidate_date):
    """
    提取商品特征
    
    参数:
        historical_df: 历史数据DataFrame
        candidate_date: 候选集日期
    
    返回:
        item_features: 商品特征DataFrame
    """
    print("\n  【提取商品特征】...")
    
    # 1. 基础行为统计
    item_stats = historical_df.groupby('item_id').agg({
        'user_id': 'count',  # 总被交互次数
        'behavior_type': [
            lambda x: (x == 1).sum(),  # 被浏览次数
            lambda x: (x == 2).sum(),  # 被收藏次数
            lambda x: (x == 3).sum(),  # 被加购次数
            lambda x: (x == 4).sum()   # 被购买次数
        ]
    }).reset_index()
    
    item_stats.columns = ['item_id', 'item_total_views',
                          'item_browse_count', 'item_fav_count',
                          'item_cart_count', 'item_buy_count']
    
    # 2. 商品热度得分
    item_stats['item_popularity_score'] = (
        item_stats['item_browse_count'] * 1 +
        item_stats['item_fav_count'] * 2 +
        item_stats['item_cart_count'] * 3
    )
    
    # 3. 商品全局转化率
    item_stats['item_conversion_rate'] = (
        item_stats['item_buy_count'] / 
        np.maximum(item_stats['item_browse_count'], 1)
    )
    
    # 4. 商品趋势（最近3天vs前3天）
    candidate_dt = pd.to_datetime(candidate_date)
    recent_3d = historical_df[
        historical_df['datetime'] >= candidate_dt - timedelta(days=3)
    ].groupby('item_id').size().reset_index(name='item_recent_3d_views')
    
    prev_3d = historical_df[
        (historical_df['datetime'] >= candidate_dt - timedelta(days=6)) &
        (historical_df['datetime'] < candidate_dt - timedelta(days=3))
    ].groupby('item_id').size().reset_index(name='item_prev_3d_views')
    
    item_stats = item_stats.merge(recent_3d, on='item_id', how='left')
    item_stats = item_stats.merge(prev_3d, on='item_id', how='left')
    item_stats[['item_recent_3d_views', 'item_prev_3d_views']] = item_stats[['item_recent_3d_views', 'item_prev_3d_views']].fillna(0)
    
    # 趋势比率（加1避免除零）
    item_stats['item_trend_ratio'] = (
        item_stats['item_recent_3d_views'] / 
        np.maximum(item_stats['item_prev_3d_views'], 1)
    )
    
    print(f"    完成，共 {len(item_stats)} 个商品的特征")
    
    return item_stats


def extract_ui_features(historical_df, candidates_df, candidate_date):
    """
    提取用户-商品交互特征
    优化：先聚合再merge，避免中间表膨胀
    
    参数:
        historical_df: 历史数据DataFrame
        candidates_df: 候选集DataFrame
        candidate_date: 候选集日期
    
    返回:
        ui_features: 用户-商品交互特征DataFrame
    """
    print("\n  【提取用户-商品交互特征】...")
    
    candidate_dt = pd.to_datetime(candidate_date)
    
    # ===== 优化：先聚合再merge =====
    
    # 1. 基础交互统计（先全局聚合）
    ui_stats = historical_df.groupby(['user_id', 'item_id']).agg({
        'behavior_type': [
            'count',  # 总交互次数
            lambda x: (x == 1).sum(),  # 浏览次数
            lambda x: (x == 2).sum(),  # 收藏次数
            lambda x: (x == 3).sum(),  # 加购次数
            lambda x: (x == 4).sum()   # 购买次数
        ]
    }).reset_index()
    
    ui_stats.columns = ['user_id', 'item_id', 'ui_total_actions',
                        'ui_browse_count', 'ui_fav_count',
                        'ui_cart_count', 'ui_buy_count']
    
    # 2. 时间加权行为得分（优化版）
    # 先计算每个交互的加权得分
    behavior_weights = {1: 1, 2: 2, 3: 3, 4: 5}
    historical_df = historical_df.copy()
    historical_df['days_to_predict'] = (candidate_dt - historical_df['datetime']).dt.days
    historical_df['decay_factor'] = 1 / (1 + historical_df['days_to_predict'])
    historical_df['action_weight'] = historical_df['behavior_type'].map(behavior_weights)
    historical_df['weighted_score'] = historical_df['action_weight'] * historical_df['decay_factor']
    
    # 聚合到用户-商品对
    ui_weighted = historical_df.groupby(['user_id', 'item_id'])['weighted_score'].sum().reset_index()
    ui_weighted.columns = ['user_id', 'item_id', 'ui_weighted_action_score']
    
    # 合并
    ui_stats = ui_stats.merge(ui_weighted, on=['user_id', 'item_id'], how='left')
    
    # 3. 最近交互特征
    recent_3d = historical_df[historical_df['days_to_predict'] <= 3].groupby(['user_id', 'item_id']).size().reset_index()
    recent_3d.columns = ['user_id', 'item_id', 'ui_is_recent_3d']
    ui_stats = ui_stats.merge(recent_3d, on=['user_id', 'item_id'], how='left')
    ui_stats['ui_is_recent_3d'] = ui_stats['ui_is_recent_3d'].fillna(0).astype(int)
    
    recent_7d = historical_df[historical_df['days_to_predict'] <= 7].groupby(['user_id', 'item_id']).size().reset_index()
    recent_7d.columns = ['user_id', 'item_id', 'ui_is_recent_7d']
    ui_stats = ui_stats.merge(recent_7d, on=['user_id', 'item_id'], how='left')
    ui_stats['ui_is_recent_7d'] = ui_stats['ui_is_recent_7d'].fillna(0).astype(int)
    
    # 4. 用户-商品对级别转化漏斗（核心改进）
    # 浏览→收藏转化率（针对该商品）
    ui_stats['ui_browse_to_fav_rate'] = (
        ui_stats['ui_fav_count'] / 
        np.maximum(ui_stats['ui_browse_count'], 1)
    )
    
    # 收藏→加购转化率
    ui_stats['ui_fav_to_cart_rate'] = (
        ui_stats['ui_cart_count'] / 
        np.maximum(ui_stats['ui_fav_count'], 1)
    )
    
    # 加购→购买转化率
    ui_stats['ui_cart_to_buy_rate'] = (
        ui_stats['ui_buy_count'] / 
        np.maximum(ui_stats['ui_cart_count'], 1)
    )
    
    # 5. 强意向信号
    ui_stats['ui_has_fav_and_cart'] = (
        (ui_stats['ui_fav_count'] > 0) & 
        (ui_stats['ui_cart_count'] > 0)
    ).astype(int)
    
    # 6. 最后一次交互距今天数
    last_action = historical_df.groupby(['user_id', 'item_id'])['days_to_predict'].min().reset_index()
    last_action.columns = ['user_id', 'item_id', 'ui_days_since_last_action']
    ui_stats = ui_stats.merge(last_action, on=['user_id', 'item_id'], how='left')
    
    # 7. 只保留候选集中的用户-商品对
    candidate_pairs = candidates_df[['user_id', 'item_id']].drop_duplicates()
    ui_stats = ui_stats.merge(candidate_pairs, on=['user_id', 'item_id'], how='inner')
    
    print(f"    完成，共 {len(ui_stats)} 个用户-商品对的特征")
    
    return ui_stats


def extract_geolocation_features(historical_df, candidates_df):
    """
    提取地理位置特征（仅使用用户地理位置）
    
    参数:
        historical_df: 历史数据DataFrame
        candidates_df: 候选集DataFrame
    
    返回:
        geo_features: 地理位置特征DataFrame
    """
    print("\n  【提取地理位置特征】...")
    
    # 获取用户的常用地区（历史行为中最频繁的地区）
    user_geo = historical_df.groupby(['user_id', 'user_geohash']).size().reset_index(name='count')
    user_geo = user_geo.sort_values('count', ascending=False).drop_duplicates('user_id', keep='first')
    user_geo = user_geo.rename(columns={'user_geohash': 'user_frequent_geo'})
    
    # 合并到候选集
    geo_features = candidates_df[['user_id', 'item_id']].merge(
        user_geo[['user_id', 'user_frequent_geo']], 
        on='user_id', 
        how='left'
    )
    
    # 用户地区是否未知
    geo_features['user_geo_unknown'] = geo_features['user_frequent_geo'].isna().astype(int)
    
    # 提取地区前缀（前4位）
    geo_features['user_geo_prefix'] = geo_features['user_frequent_geo'].str[:4]
    
    # 用户所在区域（使用step2中定义的user_region）
    user_region = historical_df.groupby('user_id')['user_region'].first().reset_index()
    geo_features = geo_features.merge(user_region, on='user_id', how='left')
    
    print(f"    完成，用户地理位置已知率: {(1-geo_features['user_geo_unknown'].mean()):.2%}")
    
    return geo_features[['user_id', 'item_id', 'user_geo_unknown', 'user_geo_prefix', 'user_region']]


# ==================== 主流程函数 ====================

def merge_features(candidates_df, user_features, item_features, ui_features, geo_features=None):
    """
    合并所有特征到候选集
    
    参数:
        candidates_df: 候选集DataFrame
        user_features: 用户特征DataFrame
        item_features: 商品特征DataFrame
        ui_features: 用户-商品交互特征DataFrame
        geo_features: 地理位置特征DataFrame
    
    返回:
        features_df: 合并后的特征DataFrame
    """
    print("\n  【合并特征】...")
    
    # 从候选集开始
    features_df = candidates_df.copy()
    
    # 合并用户特征
    features_df = features_df.merge(user_features, on='user_id', how='left')
    
    # 合并商品特征
    features_df = features_df.merge(item_features, on='item_id', how='left')
    
    # 合并用户-商品交互特征
    features_df = features_df.merge(ui_features, on=['user_id', 'item_id'], how='left')
    
    # 合并地理位置特征
    if geo_features is not None:
        features_df = features_df.merge(geo_features, on=['user_id', 'item_id'], how='left')
    
    # 填充缺失值
    features_df = features_df.fillna(0)
    
    print(f"    完成，特征维度: {features_df.shape}")
    
    return features_df


def negative_sampling(features_df, neg_pos_ratio=1000, min_neg_samples=10000):
    """
    负采样处理类别不平衡（动态比例）
    
    参数:
        features_df: 特征DataFrame
        neg_pos_ratio: 负正样本比例
        min_neg_samples: 最小负样本数
    
    返回:
        sampled_df: 采样后的DataFrame
    """
    print(f"\n  【负采样】...")
    print(f"    原始数据: {len(features_df)} 行")
    
    # 分离正负样本
    pos_df = features_df[features_df['label'] == 1]
    neg_df = features_df[features_df['label'] == 0]
    
    n_pos = len(pos_df)
    n_neg = len(neg_df)
    
    print(f"    正样本: {n_pos} 个")
    print(f"    负样本: {n_neg} 个")
    print(f"    原始正负比例: 1:{n_neg/n_pos:.0f}")
    
    # 动态调整采样比例
    # 如果正样本很少，确保至少有min_neg_samples个负样本
    target_neg = max(n_pos * neg_pos_ratio, min_neg_samples)
    target_neg = min(target_neg, n_neg)  # 不超过实际负样本数
    
    # 随机采样负样本
    neg_sampled = neg_df.sample(n=target_neg, random_state=42)
    
    # 合并
    sampled_df = pd.concat([pos_df, neg_sampled], ignore_index=True)
    
    actual_ratio = target_neg / n_pos
    print(f"    采样后: {len(sampled_df)} 行")
    print(f"    实际正负比例: 1:{actual_ratio:.0f}")
    
    return sampled_df


def process_single_window(window_id, neg_pos_ratio=1000, do_feature_selection=True):
    """
    处理单个窗口的特征工程
    
    参数:
        window_id: 窗口编号
        neg_pos_ratio: 负正样本比例
        do_feature_selection: 是否进行特征选择
    
    返回:
        features_df: 特征DataFrame
    """
    print(f"\n{'='*60}")
    print(f"处理窗口 {window_id}")
    print(f"{'='*60}")
    
    # 1. 加载数据
    print(f"\n【1】加载窗口 {window_id} 的数据...")
    
    historical_file = f'windows/window{window_id}_historical.csv'
    candidates_file = f'windows/window{window_id}_candidates.csv'
    
    try:
        historical_df = pd.read_csv(historical_file)
        candidates_df = pd.read_csv(candidates_file)
        
        # 转换时间格式
        historical_df['datetime'] = pd.to_datetime(historical_df['datetime'])
        
        # 根据窗口ID推断候选日期（窗口1-8对应12月10日-12月17日）
        from datetime import datetime, timedelta
        window_start = datetime(2014, 12, 10).date()
        candidate_date = window_start + timedelta(days=window_id - 1)
        
        # 添加候选日期列（方便后续使用）
        candidates_df['candidate_date'] = candidate_date
        
        print(f"    历史数据: {len(historical_df)} 行")
        print(f"    候选集: {len(candidates_df)} 对")
        print(f"    正样本: {candidates_df['label'].sum()} 个")
        print(f"    候选日期: {candidate_date}")
    except Exception as e:
        print(f"    ✗ 加载失败: {e}")
        return None
    
    # 2. 提取特征
    print(f"\n【2】提取特征...")
    
    user_features = extract_user_features(historical_df, candidate_date)
    item_features = extract_item_features(historical_df, candidate_date)
    ui_features = extract_ui_features(historical_df, candidates_df, candidate_date)
    geo_features = extract_geolocation_features(historical_df, candidates_df)
    
    # 3. 合并特征
    print(f"\n【3】合并特征...")
    features_df = merge_features(candidates_df, user_features, item_features, ui_features, geo_features)
    
    # 4. 特征选择
    if do_feature_selection:
        print(f"\n【4】特征选择...")
        
        # 识别特征列
        exclude_cols = ['user_id', 'item_id', 'label', 'candidate_date', 
                       'item_category', 'user_geohash', 'item_geohash']
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        print(f"    原始特征数: {len(feature_cols)}")
        
        # IV值筛选
        selected_features, iv_scores = select_features_by_iv(
            features_df, feature_cols, iv_threshold=0.01
        )
        
        # 相关性筛选
        selected_features = remove_high_correlation(
            features_df, selected_features, corr_threshold=0.95
        )
        
        # 保存特征选择结果
        selection_result = pd.DataFrame({
            'feature': list(iv_scores.keys()),
            'iv_value': list(iv_scores.values()),
            'selected': [f in selected_features for f in iv_scores.keys()]
        }).sort_values('iv_value', ascending=False)
        
        selection_file = f'windows/window{window_id}_feature_selection.csv'
        selection_result.to_csv(selection_file, index=False)
        print(f"    ✓ 特征选择结果已保存: {selection_file}")
        
        # 保留选中的特征 + 基础列
        keep_cols = ['user_id', 'item_id', 'label', 'candidate_date'] + selected_features
        features_df = features_df[keep_cols]
    
    # 5. 负采样
    print(f"\n【5】负采样...")
    sampled_df = negative_sampling(features_df, neg_pos_ratio)
    
    # 6. 保存
    print(f"\n【6】保存特征...")
    output_file = f'windows/window{window_id}_features.csv'
    sampled_df.to_csv(output_file, index=False)
    print(f"    ✓ 已保存: {output_file}")
    print(f"    特征维度: {sampled_df.shape}")
    
    # 7. 保存特征列表
    feature_cols = [col for col in sampled_df.columns 
                   if col not in ['user_id', 'item_id', 'label', 'candidate_date']]
    feature_list_file = f'windows/window{window_id}_feature_names.txt'
    with open(feature_list_file, 'w') as f:
        f.write('\n'.join(feature_cols))
    print(f"    ✓ 特征列表已保存: {feature_list_file}")
    
    # 释放内存
    del historical_df, candidates_df, user_features, item_features, ui_features, geo_features, features_df
    gc.collect()
    
    return sampled_df


def main():
    """主函数"""
    print("\n开始特征工程...")
    
    # 处理所有8个窗口
    for window_id in range(1, 9):
        process_single_window(window_id, neg_pos_ratio=1000, do_feature_selection=True)
    
    print("\n" + "=" * 60)
    print("✅ 步骤四完成！")
    print("=" * 60)
    print("\n生成的特征文件:")
    for i in range(1, 9):
        print(f"  - windows/window{i}_features.csv")
        print(f"  - windows/window{i}_feature_names.txt")
        print(f"  - windows/window{i}_feature_selection.csv")


if __name__ == "__main__":
    main()
