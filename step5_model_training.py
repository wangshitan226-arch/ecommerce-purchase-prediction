"""
步骤五：模型训练与选择
使用滑动窗口特征进行模型训练、评估和选择
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, roc_curve
import joblib
import json
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# 设置可视化样式
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# 设置随机种子
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# 创建输出目录
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

print("=" * 60)
print("步骤五：模型训练与选择")
print("=" * 60)


# ==================== 1. 数据加载函数 ====================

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
    
    X = df[feature_cols].copy()
    y = df['label'].copy()
    
    print(f"  窗口 {window_id}: {len(df)} 样本, {len(feature_cols)} 特征, 正样本 {y.sum()}")
    
    return X, y, feature_cols


# ==================== 2. F1计算函数 ====================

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


# ==================== 3. 训练与评估函数 ====================

def train_evaluate_lgb(X_train, y_train, X_val, y_val, params):
    """
    训练LightGBM并返回验证集指标
    
    参数:
        X_train: 训练特征
        y_train: 训练标签
        X_val: 验证特征
        y_val: 验证标签
        params: 模型参数
    
    返回:
        auc: AUC分数
        best_f1: 最佳F1分数
        model: 训练好的模型
    """
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000,
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(0)
        ]
    )
    
    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    auc = roc_auc_score(y_val, y_pred)
    best_f1, _ = calculate_best_f1(y_val, y_pred)
    
    return auc, best_f1, model


def train_evaluate_xgb(X_train, y_train, X_val, y_val, params):
    """
    训练XGBoost并返回验证集指标
    
    参数:
        X_train: 训练特征
        y_train: 训练标签
        X_val: 验证特征
        y_val: 验证标签
        params: 模型参数
    
    返回:
        auc: AUC分数
        best_f1: 最佳F1分数
        model: 训练好的模型
    """
    train_data = xgb.DMatrix(X_train, label=y_train)
    val_data = xgb.DMatrix(X_val, label=y_val)
    
    model = xgb.train(
        params,
        train_data,
        num_boost_round=1000,
        evals=[(val_data, 'val')],
        early_stopping_rounds=50,
        verbose_eval=False
    )
    
    y_pred = model.predict(val_data)
    auc = roc_auc_score(y_val, y_pred)
    best_f1, _ = calculate_best_f1(y_val, y_pred)
    
    return auc, best_f1, model


# ==================== 4. 交叉验证评估函数 ====================

def cv_evaluate(X, y, params, model_type='lgb', n_folds=5):
    """
    分层交叉验证评估
    
    参数:
        X: 特征矩阵
        y: 标签
        params: 模型参数
        model_type: 'lgb' 或 'xgb'
        n_folds: 折数
    
    返回:
        mean_auc: 平均AUC
        mean_f1: 平均F1
        auc_scores: 每折AUC列表
        f1_scores: 每折F1列表
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    
    auc_scores = []
    f1_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        if model_type == 'lgb':
            auc, best_f1, _ = train_evaluate_lgb(X_train, y_train, X_val, y_val, params)
        else:  # xgb
            auc, best_f1, _ = train_evaluate_xgb(X_train, y_train, X_val, y_val, params)
        
        auc_scores.append(auc)
        f1_scores.append(best_f1)
    
    return np.mean(auc_scores), np.mean(f1_scores), auc_scores, f1_scores


# ==================== 可视化函数 ====================

def plot_tuning_curve(tuning_results, save_path='results/tuning_curve.png'):
    """
    绘制调优曲线（F1随参数组合变化）
    
    参数:
        tuning_results: 调参结果DataFrame
        save_path: 保存路径
    """
    plt.figure(figsize=(14, 6))
    
    # 按F1排序
    sorted_results = tuning_results.sort_values('mean_f1', ascending=False).reset_index(drop=True)
    
    # 绘制F1曲线
    plt.subplot(1, 2, 1)
    plt.plot(sorted_results.index, sorted_results['mean_f1'], 'b-', linewidth=2, alpha=0.7)
    plt.axhline(y=sorted_results['mean_f1'].max(), color='r', linestyle='--', 
                label=f'Best F1: {sorted_results["mean_f1"].max():.4f}')
    plt.xlabel('Parameter Rank')
    plt.ylabel('F1 Score')
    plt.title('Tuning Curve: F1 vs Parameter Rank')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 绘制F1分布直方图
    plt.subplot(1, 2, 2)
    plt.hist(tuning_results['mean_f1'], bins=20, edgecolor='black', alpha=0.7)
    plt.axvline(x=sorted_results['mean_f1'].max(), color='r', linestyle='--', 
                label=f'Best: {sorted_results["mean_f1"].max():.4f}')
    plt.xlabel('F1 Score')
    plt.ylabel('Frequency')
    plt.title('F1 Score Distribution')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"✓ 调优曲线已保存: {save_path}")
    plt.close()


def plot_roc_curves(X, y, params, model_type='lgb', save_path='results/roc_curves.png'):
    """
    绘制ROC曲线（交叉验证各折）
    
    参数:
        X: 特征矩阵
        y: 标签
        params: 模型参数
        model_type: 模型类型
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 8))
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    colors = plt.cm.rainbow(np.linspace(0, 1, 5))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        if model_type == 'lgb':
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            model = lgb.train(params, train_data, valid_sets=[val_data],
                            num_boost_round=1000, callbacks=[lgb.early_stopping(50, verbose=False)])
            y_pred = model.predict(X_val, num_iteration=model.best_iteration)
        else:
            train_data = xgb.DMatrix(X_train, label=y_train)
            val_data = xgb.DMatrix(X_val, label=y_val)
            model = xgb.train(params, train_data, evals=[(val_data, 'val')],
                            num_boost_round=1000, early_stopping_rounds=50, verbose_eval=False)
            y_pred = model.predict(val_data)
        
        fpr, tpr, _ = roc_curve(y_val, y_pred)
        auc = roc_auc_score(y_val, y_pred)
        plt.plot(fpr, tpr, color=colors[fold], lw=2, 
                label=f'Fold {fold+1} (AUC = {auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (5-Fold Cross Validation)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150)
    print(f"✓ ROC曲线已保存: {save_path}")
    plt.close()


def plot_pr_curves(X, y, params, model_type='lgb', save_path='results/pr_curves.png'):
    """
    绘制Precision-Recall曲线
    
    参数:
        X: 特征矩阵
        y: 标签
        params: 模型参数
        model_type: 模型类型
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 8))
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    colors = plt.cm.rainbow(np.linspace(0, 1, 5))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        if model_type == 'lgb':
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            model = lgb.train(params, train_data, valid_sets=[val_data],
                            num_boost_round=1000, callbacks=[lgb.early_stopping(50, verbose=False)])
            y_pred = model.predict(X_val, num_iteration=model.best_iteration)
        else:
            train_data = xgb.DMatrix(X_train, label=y_train)
            val_data = xgb.DMatrix(X_val, label=y_val)
            model = xgb.train(params, train_data, evals=[(val_data, 'val')],
                            num_boost_round=1000, early_stopping_rounds=50, verbose_eval=False)
            y_pred = model.predict(val_data)
        
        precision, recall, _ = precision_recall_curve(y_val, y_pred)
        best_f1, _ = calculate_best_f1(y_val, y_pred)
        plt.plot(recall, precision, color=colors[fold], lw=2,
                label=f'Fold {fold+1} (F1 = {best_f1:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves (5-Fold Cross Validation)')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150)
    print(f"✓ PR曲线已保存: {save_path}")
    plt.close()


def plot_baseline_comparison(results_df, save_path='results/baseline_comparison.png'):
    """
    绘制基准测试结果对比图
    
    参数:
        results_df: 基准测试结果DataFrame
        save_path: 保存路径
    """
    plt.figure(figsize=(14, 6))
    
    # 过滤掉Average行
    plot_df = results_df[results_df['window'] != 'Average'].copy()
    
    # AUC对比
    plt.subplot(1, 2, 1)
    x = np.arange(len(plot_df))
    width = 0.35
    plt.bar(x - width/2, plot_df['lgb_auc'], width, label='LightGBM', alpha=0.8)
    plt.bar(x + width/2, plot_df['xgb_auc'], width, label='XGBoost', alpha=0.8)
    plt.xlabel('Window')
    plt.ylabel('AUC')
    plt.title('AUC Comparison by Window')
    plt.xticks(x, plot_df['window'])
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # F1对比
    plt.subplot(1, 2, 2)
    plt.bar(x - width/2, plot_df['lgb_f1'], width, label='LightGBM', alpha=0.8)
    plt.bar(x + width/2, plot_df['xgb_f1'], width, label='XGBoost', alpha=0.8)
    plt.xlabel('Window')
    plt.ylabel('F1 Score')
    plt.title('F1 Score Comparison by Window')
    plt.xticks(x, plot_df['window'])
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"✓ 基准对比图已保存: {save_path}")
    plt.close()


# ==================== 5. 基准测试 ====================

def run_baseline_test(window_ids=[1, 2, 3, 4, 5]):
    """
    运行基准测试
    
    参数:
        window_ids: 要测试的窗口列表
    
    返回:
        results: 各窗口结果字典
    """
    print("\n" + "=" * 60)
    print("【基准测试】使用默认参数评估各窗口")
    print("=" * 60)
    
    # LightGBM默认参数
    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'scale_pos_weight': 1000,
        'random_state': RANDOM_SEED
    }
    
    # XGBoost默认参数
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': 1000,
        'random_state': RANDOM_SEED,
        'verbosity': 0
    }
    
    results = {
        'window': [],
        'lgb_auc': [],
        'lgb_f1': [],
        'xgb_auc': [],
        'xgb_f1': []
    }
    
    for window_id in window_ids:
        print(f"\n处理窗口 {window_id}...")
        X, y, _ = load_window_features(window_id)
        
        # LightGBM
        lgb_auc, lgb_f1, _, _ = cv_evaluate(X, y, lgb_params, model_type='lgb')
        print(f"  LightGBM: AUC={lgb_auc:.4f}, F1={lgb_f1:.4f}")
        
        # XGBoost
        xgb_auc, xgb_f1, _, _ = cv_evaluate(X, y, xgb_params, model_type='xgb')
        print(f"  XGBoost:  AUC={xgb_auc:.4f}, F1={xgb_f1:.4f}")
        
        results['window'].append(window_id)
        results['lgb_auc'].append(lgb_auc)
        results['lgb_f1'].append(lgb_f1)
        results['xgb_auc'].append(xgb_auc)
        results['xgb_f1'].append(xgb_f1)
    
    # 计算平均
    results['window'].append('Average')
    results['lgb_auc'].append(np.mean(results['lgb_auc']))
    results['lgb_f1'].append(np.mean(results['lgb_f1']))
    results['xgb_auc'].append(np.mean(results['xgb_auc']))
    results['xgb_f1'].append(np.mean(results['xgb_f1']))
    
    # 保存结果
    results_df = pd.DataFrame(results)
    results_df.to_csv('results/baseline_results.csv', index=False)
    print(f"\n✓ 基准测试结果已保存: results/baseline_results.csv")
    
    # 打印汇总
    print("\n" + "-" * 60)
    print("基准测试汇总:")
    print(f"  LightGBM 平均 AUC: {results['lgb_auc'][-1]:.4f}, 平均 F1: {results['lgb_f1'][-1]:.4f}")
    print(f"  XGBoost  平均 AUC: {results['xgb_auc'][-1]:.4f}, 平均 F1: {results['xgb_f1'][-1]:.4f}")
    
    # 绘制基准对比图
    plot_baseline_comparison(results_df)
    
    # 为最佳模型绘制ROC和PR曲线（使用第一个窗口）
    print("\n生成可视化图表...")
    X, y, _ = load_window_features(window_ids[0])
    if results['lgb_f1'][-1] >= results['xgb_f1'][-1]:
        plot_roc_curves(X, y, lgb_params, model_type='lgb', save_path='results/baseline_roc_curves.png')
        plot_pr_curves(X, y, lgb_params, model_type='lgb', save_path='results/baseline_pr_curves.png')
    else:
        plot_roc_curves(X, y, xgb_params, model_type='xgb', save_path='results/baseline_roc_curves.png')
        plot_pr_curves(X, y, xgb_params, model_type='xgb', save_path='results/baseline_pr_curves.png')
    
    # 选择更好的模型
    if results['lgb_f1'][-1] >= results['xgb_f1'][-1]:
        print(f"\n→ 推荐模型: LightGBM (F1更高)")
        best_model_type = 'lgb'
        best_params = lgb_params
    else:
        print(f"\n→ 推荐模型: XGBoost (F1更高)")
        best_model_type = 'xgb'
        best_params = xgb_params
    
    return results, best_model_type, best_params


# ==================== 6. 超参数调优 ====================

def grid_search_tuning(window_ids=[2, 3, 4], model_type='lgb'):
    """
    网格搜索超参数调优
    
    参数:
        window_ids: 用于调参的窗口
        model_type: 模型类型 'lgb' 或 'xgb'
    
    返回:
        best_params: 最佳参数
        best_score: 最佳分数
    """
    print("\n" + "=" * 60)
    print(f"【超参数调优】使用网格搜索 ({model_type})")
    print("=" * 60)
    
    # 定义参数网格
    if model_type == 'lgb':
        param_grid = {
            'num_leaves': [15, 31, 63],
            'learning_rate': [0.05, 0.1],
            'min_child_samples': [10, 20],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        base_params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'bagging_freq': 5,
            'verbose': -1,
            'scale_pos_weight': 1000,
            'random_state': RANDOM_SEED
        }
    else:  # xgb
        param_grid = {
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1],
            'min_child_weight': [1, 3],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        base_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'scale_pos_weight': 1000,
            'random_state': RANDOM_SEED,
            'verbosity': 0
        }
    
    # 生成所有参数组合
    from itertools import product
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    param_combinations = [dict(zip(keys, v)) for v in product(*values)]
    
    print(f"共 {len(param_combinations)} 组参数需要测试")
    
    best_score = 0
    best_params = None
    tuning_results = []
    
    for i, param_set in enumerate(param_combinations):
        params = {**base_params, **param_set}
        
        # 在调参窗口上评估
        scores = []
        for window_id in window_ids:
            X, y, _ = load_window_features(window_id)
            _, f1, _, _ = cv_evaluate(X, y, params, model_type=model_type, n_folds=3)
            scores.append(f1)
        
        mean_score = np.mean(scores)
        
        tuning_results.append({
            'param_id': i,
            'params': str(param_set),
            'mean_f1': mean_score,
            **param_set
        })
        
        if mean_score > best_score:
            best_score = mean_score
            best_params = params.copy()
            print(f"  [{i+1}/{len(param_combinations)}] 新最佳F1: {mean_score:.4f}, 参数: {param_set}")
        else:
            print(f"  [{i+1}/{len(param_combinations)}] F1: {mean_score:.4f}")
    
    # 保存调参结果
    tuning_df = pd.DataFrame(tuning_results)
    tuning_df.to_csv('results/tuning_results.csv', index=False)
    print(f"\n✓ 调参结果已保存: results/tuning_results.csv")
    
    # 绘制调优曲线
    plot_tuning_curve(tuning_df, save_path='results/tuning_curve.png')
    
    # 保存最佳参数
    with open('results/best_params.json', 'w') as f:
        # 将numpy类型转换为普通类型
        best_params_serializable = {k: int(v) if isinstance(v, (np.integer, np.int64)) else 
                                     float(v) if isinstance(v, (np.floating, np.float64)) else v
                                     for k, v in best_params.items()}
        json.dump(best_params_serializable, f, indent=2)
    print(f"✓ 最佳参数已保存: results/best_params.json")
    
    print(f"\n最佳参数:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print(f"最佳F1: {best_score:.4f}")
    
    # 为最佳参数绘制ROC和PR曲线
    print("\n生成最佳参数的可视化图表...")
    X, y, _ = load_window_features(window_ids[0])
    plot_roc_curves(X, y, best_params, model_type=model_type, save_path='results/tuned_roc_curves.png')
    plot_pr_curves(X, y, best_params, model_type=model_type, save_path='results/tuned_pr_curves.png')
    
    return best_params, best_score


# ==================== 7. 验证窗口评估 ====================

def validate_on_holdout_windows(best_params, model_type='lgb', holdout_windows=[1, 5]):
    """
    在验证窗口上评估调参后的模型
    
    参数:
        best_params: 最佳参数
        model_type: 模型类型
        holdout_windows: 验证窗口列表
    
    返回:
        validation_results: 验证结果
    """
    print("\n" + "=" * 60)
    print(f"【验证窗口评估】在窗口 {holdout_windows} 上测试泛化能力")
    print("=" * 60)
    
    validation_results = {
        'window': [],
        'auc': [],
        'f1': []
    }
    
    for window_id in holdout_windows:
        print(f"\n评估窗口 {window_id}...")
        X, y, _ = load_window_features(window_id)
        auc, f1, _, _ = cv_evaluate(X, y, best_params, model_type=model_type)
        
        validation_results['window'].append(window_id)
        validation_results['auc'].append(auc)
        validation_results['f1'].append(f1)
        
        print(f"  AUC: {auc:.4f}, F1: {f1:.4f}")
    
    mean_f1 = np.mean(validation_results['f1'])
    print(f"\n验证窗口平均F1: {mean_f1:.4f}")
    
    # 保存验证结果
    val_df = pd.DataFrame(validation_results)
    val_df.to_csv('results/validation_results.csv', index=False)
    print(f"✓ 验证结果已保存: results/validation_results.csv")
    
    return validation_results


# ==================== 8. 特征重要性分析 ====================

def analyze_feature_importance(window_ids=[1, 2, 3, 4, 5], params=None, model_type='lgb'):
    """
    分析特征重要性（修复版：处理不同窗口特征不一致问题）
    
    参数:
        window_ids: 用于分析的窗口
        params: 模型参数
        model_type: 模型类型
    """
    print("\n" + "=" * 60)
    print("【特征重要性分析】")
    print("=" * 60)
    
    if params is None:
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'verbose': -1,
            'scale_pos_weight': 1000,
            'random_state': RANDOM_SEED
        }
    
    # 收集所有窗口的特征重要性
    all_importance_dict = {}
    
    for window_id in window_ids:
        X, y, feature_cols = load_window_features(window_id)
        
        # 训练模型
        if model_type == 'lgb':
            train_data = lgb.Dataset(X, label=y)
            model = lgb.train(params, train_data, num_boost_round=100)
            importance = model.feature_importance(importance_type='gain')
            # 创建特征名到重要性的映射
            importance_dict = dict(zip(feature_cols, importance))
        else:
            train_data = xgb.DMatrix(X, label=y)
            model = xgb.train(params, train_data, num_boost_round=100)
            importance_dict = model.get_score(importance_type='gain')
            # 转换XGBoost的f0, f1格式为实际特征名
            importance_dict = {feature_cols[int(k[1:])]: v for k, v in importance_dict.items()}
        
        all_importance_dict[window_id] = importance_dict
    
    # 获取所有窗口共有的特征（交集）
    common_features = set(all_importance_dict[window_ids[0]].keys())
    for window_id in window_ids[1:]:
        common_features = common_features & set(all_importance_dict[window_id].keys())
    
    common_features = sorted(list(common_features))
    print(f"\n共有的特征数: {len(common_features)}")
    
    # 计算共有特征的平均重要性
    mean_importance = []
    for feature in common_features:
        values = [all_importance_dict[w].get(feature, 0) for w in window_ids]
        mean_importance.append(np.mean(values))
    
    # 创建重要性DataFrame
    importance_df = pd.DataFrame({
        'feature': common_features,
        'importance': mean_importance
    }).sort_values('importance', ascending=False)
    
    # 保存
    importance_df.to_csv('results/feature_importance.csv', index=False)
    print(f"✓ 特征重要性已保存: results/feature_importance.csv")
    
    # 打印Top 15
    print("\nTop 15 重要特征:")
    for i, row in importance_df.head(15).iterrows():
        print(f"  {row['feature']}: {row['importance']:.2f}")
    
    # 可视化
    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(20)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title('Top 20 Feature Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=150)
    print(f"✓ 特征重要性图已保存: results/feature_importance.png")
    
    return importance_df


# ==================== 9. 保存最终模型 ====================

def save_final_model(window_ids=[1, 2, 3, 4, 5], params=None, model_type='lgb'):
    """
    在所有窗口数据上训练并保存最终模型
    
    参数:
        window_ids: 用于训练的窗口
        params: 模型参数
        model_type: 模型类型
    """
    print("\n" + "=" * 60)
    print("【保存最终模型】")
    print("=" * 60)
    
    if params is None:
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'verbose': -1,
            'scale_pos_weight': 1000,
            'random_state': RANDOM_SEED
        }
    
    # 合并所有窗口数据
    print("合并所有窗口数据...")
    X_list = []
    y_list = []
    for window_id in window_ids:
        X, y, feature_cols = load_window_features(window_id)
        X_list.append(X)
        y_list.append(y)
    
    X_all = pd.concat(X_list, ignore_index=True)
    y_all = pd.concat(y_list, ignore_index=True)
    
    print(f"总样本数: {len(X_all)}, 正样本: {y_all.sum()}")
    
    # 训练最终模型
    print("训练最终模型...")
    if model_type == 'lgb':
        train_data = lgb.Dataset(X_all, label=y_all)
        model = lgb.train(params, train_data, num_boost_round=1000)
        model_path = 'models/final_lgb_model.pkl'
    else:
        train_data = xgb.DMatrix(X_all, label=y_all)
        model = xgb.train(params, train_data, num_boost_round=1000)
        model_path = 'models/final_xgb_model.pkl'
    
    # 保存模型
    joblib.dump(model, model_path)
    print(f"✓ 最终模型已保存: {model_path}")
    
    # 保存特征列表
    with open('models/feature_cols.txt', 'w') as f:
        f.write('\n'.join(feature_cols))
    print(f"✓ 特征列表已保存: models/feature_cols.txt")
    
    return model, feature_cols


# ==================== 10. 主函数 ====================

def main():
    """主函数"""
    print("\n开始模型训练与选择...")
    
    # 1. 基准测试
    baseline_results, best_model_type, default_params = run_baseline_test(window_ids=[1, 2, 3, 4, 5])
    
    # 2. 超参数调优（可选，如果基准性能不够好）
    print("\n是否进行超参数调优? (y/n): ", end='')
    # 自动进行调优
    best_params, best_score = grid_search_tuning(window_ids=[2, 3, 4], model_type=best_model_type)
    
    # 3. 验证窗口评估
    validation_results = validate_on_holdout_windows(best_params, model_type=best_model_type, holdout_windows=[1, 5])
    
    # 4. 特征重要性分析
    importance_df = analyze_feature_importance(window_ids=[1, 2, 3, 4, 5], params=best_params, model_type=best_model_type)
    
    # 5. 保存最终模型
    final_model, feature_cols = save_final_model(window_ids=[1, 2, 3, 4, 5], params=best_params, model_type=best_model_type)
    
    print("\n" + "=" * 60)
    print("✅ 步骤五完成！")
    print("=" * 60)
    print("\n生成的文件:")
    print("  - results/baseline_results.csv")
    print("  - results/tuning_results.csv")
    print("  - results/best_params.json")
    print("  - results/validation_results.csv")
    print("  - results/feature_importance.csv")
    print("  - results/feature_importance.png")
    print("  - models/final_*_model.pkl")
    print("  - models/feature_cols.txt")


if __name__ == "__main__":
    main()
