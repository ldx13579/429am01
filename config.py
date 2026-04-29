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
    'optimize_for': 'recall',           # 优化目标：recall, precision, f1, gmean
    
    # ========== 新增：领域专家可配置的阈值优化参数 ==========
    # 这些参数控制阈值搜索时的约束条件，可根据实际业务风险偏好调整
    
    # 召回率优化时的最小精确率门槛
    # - 用于平衡召回率和精确率的权衡
    # - 较高的值：确保精确率不太低，减少误报
    # - 较低的值：优先保证高召回率，尽可能捕获更多欺诈
    # - 推荐范围：0.01 - 0.3，根据业务风险偏好设定
    'min_precision_threshold': 0.05,
    
    # 精确率优化时的最小召回率门槛
    # - 用于平衡精确率和召回率的权衡
    # - 较高的值：确保不会漏掉太多欺诈
    # - 较低的值：优先保证高精确率，减少误报
    'min_recall_threshold': 0.3,
    
    # 阈值校准集划分比例
    # - 从训练集中划分出一部分用于阈值优化
    # - 该数据集既不参与模型训练，也不进入最终评估
    # - 彻底消除信息泄漏
    'calibration_split_ratio': 0.2,
    
    # 交叉验证折数（用于Out-of-Fold阈值搜索）
    # - 使用交叉验证生成的out-of-fold预测概率来搜索阈值
    # - 彻底隔离训练数据与阈值校正过程
    'cv_folds': 5,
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
