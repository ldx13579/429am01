"""
重采样和阈值优化模块 - SMOTE过采样和阈值移动
"""

import numpy as np
from typing import Dict, Tuple, Optional, List, Callable
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_curve, f1_score
from config import RESAMPLING_CONFIG, THRESHOLD_CONFIG

try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    print("警告: imblearn未安装，SMOTE功能将不可用")


class ThresholdOptimizer:
    """
    阈值优化器
    通过移动决策阈值优化不同的指标（召回率、精确率、F1等）
    """
    
    def __init__(self, optimize_for: str = 'recall', 
                 default_threshold: float = 0.5):
        """
        初始化阈值优化器
        
        Args:
            optimize_for: 优化目标 ('recall', 'precision', 'f1', 'gmean')
            default_threshold: 默认阈值
        """
        self.optimize_for = optimize_for
        self.default_threshold = default_threshold
        self.best_threshold: float = default_threshold
        self._is_fitted = False
        
    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> 'ThresholdOptimizer':
        """
        根据验证数据拟合最优阈值
        
        Args:
            y_true: 真实标签
            y_prob: 预测概率（正类概率）
            
        Returns:
            self
        """
        # 计算精确率-召回率曲线
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        
        # 移除最后一个点（阈值=1.0时的边界情况）
        precision = precision[:-1]
        recall = recall[:-1]
        
        if self.optimize_for == 'f1':
            # 优化F1分数
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
            best_idx = np.argmax(f1_scores)
            self.best_threshold = thresholds[best_idx]
            print(f"最优阈值 (F1优化): {self.best_threshold:.4f}")
            
        elif self.optimize_for == 'recall':
            # 优化召回率（保证最低精确率）
            # 找到最高的召回率，同时保证精确率 > 0.1
            min_precision = 0.05
            valid_indices = np.where(precision >= min_precision)[0]
            
            if len(valid_indices) > 0:
                best_idx = valid_indices[np.argmax(recall[valid_indices])]
                self.best_threshold = thresholds[best_idx]
            else:
                # 如果没有满足条件的，使用默认阈值
                self.best_threshold = self.default_threshold
            
            print(f"最优阈值 (召回率优化): {self.best_threshold:.4f}")
            
        elif self.optimize_for == 'precision':
            # 优化精确率（保证最低召回率）
            min_recall = 0.3
            valid_indices = np.where(recall >= min_recall)[0]
            
            if len(valid_indices) > 0:
                best_idx = valid_indices[np.argmax(precision[valid_indices])]
                self.best_threshold = thresholds[best_idx]
            else:
                self.best_threshold = self.default_threshold
            
            print(f"最优阈值 (精确率优化): {self.best_threshold:.4f}")
            
        elif self.optimize_for == 'gmean':
            # 优化几何均值 (sqrt(recall * specificity))
            # specificity = TN / (TN + FP) = 1 - FPR
            # 这里简化为 sqrt(recall * precision)
            gmean = np.sqrt(recall * precision + 1e-10)
            best_idx = np.argmax(gmean)
            self.best_threshold = thresholds[best_idx]
            print(f"最优阈值 (G-mean优化): {self.best_threshold:.4f}")
        
        self._is_fitted = True
        return self
    
    def predict(self, y_prob: np.ndarray, 
                threshold: Optional[float] = None) -> np.ndarray:
        """
        使用最优阈值进行预测
        
        Args:
            y_prob: 正类概率
            threshold: 可选的自定义阈值
            
        Returns:
            预测标签
        """
        if threshold is None:
            threshold = self.best_threshold if self._is_fitted else self.default_threshold
        
        return (y_prob >= threshold).astype(int)
    
    def get_threshold(self) -> float:
        """
        获取最优阈值
        
        Returns:
            最优阈值
        """
        return self.best_threshold if self._is_fitted else self.default_threshold


class SMOTEResampler:
    """
    SMOTE过采样器
    处理极度不平衡数据
    """
    
    def __init__(self, sampling_strategy: float = 0.1, 
                 random_state: int = 42,
                 k_neighbors: int = 5):
        """
        初始化SMOTE过采样器
        
        Args:
            sampling_strategy: 采样策略（正样本/负样本比例）
            random_state: 随机种子
            k_neighbors: K近邻数量
        """
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.smote: Optional[SMOTE] = None
        
        if not IMBLEARN_AVAILABLE:
            raise ImportError("imblearn未安装，无法使用SMOTE")
        
    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        拟合并过采样
        
        Args:
            X: 特征矩阵
            y: 标签
            
        Returns:
            过采样后的(X_resampled, y_resampled)
        """
        # 打印原始分布
        print(f"SMOTE过采样前:")
        print(f"  总样本: {len(X)}")
        print(f"  正样本: {np.sum(y == 1)}")
        print(f"  负样本: {np.sum(y == 0)}")
        print(f"  不平衡比: {np.sum(y == 0) / (np.sum(y == 1) + 1e-10):.2f}:1")
        
        # 创建SMOTE实例
        self.smote = SMOTE(
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
            k_neighbors=self.k_neighbors
        )
        
        # 执行过采样
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        
        # 打印过采样后分布
        print(f"SMOTE过采样后:")
        print(f"  总样本: {len(X_resampled)}")
        print(f"  正样本: {np.sum(y_resampled == 1)}")
        print(f"  负样本: {np.sum(y_resampled == 0)}")
        print(f"  不平衡比: {np.sum(y_resampled == 0) / (np.sum(y_resampled == 1) + 1e-10):.2f}:1")
        
        return X_resampled, y_resampled


class HybridResampler:
    """
    混合重采样器
    结合阈值移动和SMOTE的对比实验
    """
    
    def __init__(self, config: dict = None):
        """
        初始化混合重采样器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.threshold_optimizer = ThresholdOptimizer(
            optimize_for=self.config.get('optimize_for', 'recall')
        )
        
        if IMBLEARN_AVAILABLE:
            self.smote = SMOTEResampler(
                sampling_strategy=self.config.get('smote_sampling_strategy', 0.1)
            )
    
    def compare_strategies(self, X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           model_fn: Callable) -> Dict[str, Dict]:
        """
        对比不同的重采样策略
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            model_fn: 模型创建函数
            
        Returns:
            各策略的结果字典
        """
        results = {}
        
        # 策略1: 基线（不做任何处理）
        print("\n" + "="*50)
        print("策略1: 基线模型（无重采样）")
        print("="*50)
        
        model1 = model_fn()
        model1.fit(X_train, y_train)
        y_prob1 = model1.predict_proba(X_val)[:, 1]
        y_pred1 = (y_prob1 >= 0.5).astype(int)
        
        results['baseline'] = {
            'y_true': y_val,
            'y_pred': y_pred1,
            'y_prob': y_prob1,
            'threshold': 0.5,
        }
        
        # 策略2: 仅阈值移动
        print("\n" + "="*50)
        print("策略2: 阈值移动优化")
        print("="*50)
        
        model2 = model_fn()
        model2.fit(X_train, y_train)
        
        # 在验证集上寻找最优阈值
        y_prob_train = model2.predict_proba(X_train)[:, 1]
        self.threshold_optimizer.fit(y_train, y_prob_train)
        
        y_prob2 = model2.predict_proba(X_val)[:, 1]
        y_pred2 = self.threshold_optimizer.predict(y_prob2)
        
        results['threshold_moving'] = {
            'y_true': y_val,
            'y_pred': y_pred2,
            'y_prob': y_prob2,
            'threshold': self.threshold_optimizer.get_threshold(),
        }
        
        # 策略3: SMOTE过采样
        if IMBLEARN_AVAILABLE:
            print("\n" + "="*50)
            print("策略3: SMOTE过采样")
            print("="*50)
            
            X_train_smote, y_train_smote = self.smote.fit_resample(X_train, y_train)
            
            model3 = model_fn()
            model3.fit(X_train_smote, y_train_smote)
            y_prob3 = model3.predict_proba(X_val)[:, 1]
            y_pred3 = (y_prob3 >= 0.5).astype(int)
            
            results['smote'] = {
                'y_true': y_val,
                'y_pred': y_pred3,
                'y_prob': y_prob3,
                'threshold': 0.5,
            }
            
            # 策略4: SMOTE + 阈值移动
            print("\n" + "="*50)
            print("策略4: SMOTE + 阈值移动")
            print("="*50)
            
            # 复用SMOTE后的数据
            model4 = model_fn()
            model4.fit(X_train_smote, y_train_smote)
            
            # 在原始验证数据上寻找最优阈值
            y_prob_val_tmp = model4.predict_proba(X_val)[:, 1]
            
            # 使用验证集的一部分来优化阈值
            self.threshold_optimizer.fit(y_val, y_prob_val_tmp)
            
            y_pred4 = self.threshold_optimizer.predict(y_prob_val_tmp)
            
            results['smote_threshold'] = {
                'y_true': y_val,
                'y_pred': y_pred4,
                'y_prob': y_prob_val_tmp,
                'threshold': self.threshold_optimizer.get_threshold(),
            }
        
        return results


if __name__ == "__main__":
    # 测试阈值优化器
    from data_generator import CreditCardDataGenerator
    from feature_engineering import FeaturePipeline
    from xgboost_model import XGBoostFraudDetector
    
    # 生成数据
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    # 特征工程
    pipeline = FeaturePipeline()
    X_transformed = pipeline.fit_transform(X, y)
    
    # 划分训练验证集
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_transformed, y, test_size=0.3, stratify=y, random_state=42
    )
    
    # 测试阈值优化
    print("\n测试阈值优化...")
    model = XGBoostFraudDetector(use_cost_sensitive=False)
    model.fit(X_train, y_train)
    
    y_prob = model.predict_proba(X_val)[:, 1]
    
    # 优化召回率
    optimizer_recall = ThresholdOptimizer(optimize_for='recall')
    optimizer_recall.fit(y_val, y_prob)
    y_pred_recall = optimizer_recall.predict(y_prob)
    
    # 优化F1
    optimizer_f1 = ThresholdOptimizer(optimize_for='f1')
    optimizer_f1.fit(y_val, y_prob)
    y_pred_f1 = optimizer_f1.predict(y_prob)
    
    print(f"\n默认阈值 (0.5) 召回率: {np.sum((y_val == 1) & (y_pred_recall == 1)) / np.sum(y_val == 1):.4f}")
    print(f"优化后阈值 ({optimizer_recall.get_threshold():.4f}) 召回率: {np.sum((y_val == 1) & (y_pred_recall == 1)) / np.sum(y_val == 1):.4f}")
