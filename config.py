"""
配置文件 - 信用卡欺诈检测系统
"""

# 数据配置
DATA_CONFIG = {
    'n_samples': 100000,              # 总样本数
    'fraud_ratio': 0.001,             # 欺诈样本比例（极度不平衡）
    'n_features': 30,                  # 特征数量
    'n_categorical_features': 5,       # 类别特征数量
    'categorical_cardinality': 1000,   # 类别特征基数
    'time_window_size': 100,           # 滑动窗口大小
    'random_state': 42,
}

# XGBoost模型配置
XGBOOST_CONFIG = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'use_label_encoder': False,
    'random_state': 42,
    'scale_pos_weight': 999,           # 代价敏感学习：负样本/正样本比例
}

# 特征哈希配置
FEATURE_HASH_CONFIG = {
    'n_features': 64,                   # 哈希后的特征维度
    'alternate_sign': True,             # 使用符号减少碰撞
}

# 重采样配置
RESAMPLING_CONFIG = {
    'smote_sampling_strategy': 0.1,    # SMOTE采样比例
    'random_state': 42,
}

# 阈值移动配置
THRESHOLD_CONFIG = {
    'default_threshold': 0.5,
    'optimize_for': 'recall',           # 优化目标：recall, precision, f1
}

# 评估配置
EVALUATION_CONFIG = {
    'metrics': ['auc', 'precision', 'recall', 'f1', 'accuracy'],
    'n_cv_folds': 5,
}

# 性能测试配置
PERFORMANCE_CONFIG = {
    'n_test_transactions': 10000,      # 测试事务数
    'batch_size': 1000,                 # 批量处理大小
}
