"""
对比模型模块 - 随机森林和逻辑回归
用于与XGBoost进行性能对比
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class LogisticRegressionWrapper(BaseEstimator, ClassifierMixin):
    """
    逻辑回归包装器
    支持标准化和代价敏感学习
    """
    
    def __init__(self, C: float = 1.0, penalty: str = 'l2',
                 use_scaling: bool = True, class_weight: Optional[str] = 'balanced',
                 max_iter: int = 1000, random_state: int = 42):
        """
        初始化逻辑回归模型
        
        Args:
            C: 正则化强度
            penalty: 正则化类型
            use_scaling: 是否使用标准化
            class_weight: 类别权重（'balanced'为代价敏感学习）
            max_iter: 最大迭代次数
            random_state: 随机种子
        """
        self.C = C
        self.penalty = penalty
        self.use_scaling = use_scaling
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state
        
        self.model: Optional[LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.prediction_times: List[float] = []
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionWrapper':
        """
        训练模型
        
        Args:
            X: 训练特征
            y: 训练标签
            
        Returns:
            self
        """
        print(f"训练逻辑回归模型...")
        print(f"  训练样本: {len(X)}, 特征数: {X.shape[1]}")
        
        start_time = time.time()
        
        # 标准化
        if self.use_scaling:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = X
        
        # 创建并训练模型
        self.model = LogisticRegression(
            C=self.C,
            penalty=self.penalty,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver='liblinear' if self.penalty in ['l1', 'l2'] else 'lbfgs',
            n_jobs=-1
        )
        
        self.model.fit(X_scaled, y)
        
        train_time = time.time() - start_time
        print(f"训练完成，耗时: {train_time:.2f}秒")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵 [n_samples, 2]
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        start_time = time.time()
        
        if self.use_scaling and self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        proba = self.model.predict_proba(X_scaled)
        
        pred_time = (time.time() - start_time) * 1000
        self.prediction_times.append(pred_time)
        
        return proba
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            threshold: 分类阈值
            
        Returns:
            预测标签
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def get_params(self, deep: bool = True) -> dict:
        """
        获取参数
        """
        return {
            'C': self.C,
            'penalty': self.penalty,
            'use_scaling': self.use_scaling,
            'class_weight': self.class_weight,
            'max_iter': self.max_iter,
            'random_state': self.random_state,
        }
    
    def set_params(self, **params) -> 'LogisticRegressionWrapper':
        """
        设置参数
        """
        for key, value in params.items():
            setattr(self, key, value)
        return self


class RandomForestWrapper(BaseEstimator, ClassifierMixin):
    """
    随机森林包装器
    支持代价敏感学习
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 class_weight: Optional[str] = 'balanced_subsample',
                 max_features: str = 'sqrt', random_state: int = 42,
                 n_jobs: int = -1):
        """
        初始化随机森林模型
        
        Args:
            n_estimators: 树的数量
            max_depth: 最大深度
            min_samples_split: 分裂所需最小样本数
            min_samples_leaf: 叶节点最小样本数
            class_weight: 类别权重（'balanced_subsample'为代价敏感学习）
            max_features: 每棵树考虑的最大特征数
            random_state: 随机种子
            n_jobs: 并行工作数
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        self.model: Optional[RandomForestClassifier] = None
        self.prediction_times: List[float] = []
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestWrapper':
        """
        训练模型
        
        Args:
            X: 训练特征
            y: 训练标签
            
        Returns:
            self
        """
        print(f"训练随机森林模型...")
        print(f"  训练样本: {len(X)}, 特征数: {X.shape[1]}")
        print(f"  树数量: {self.n_estimators}")
        
        start_time = time.time()
        
        # 创建并训练模型
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=0
        )
        
        self.model.fit(X, y)
        
        train_time = time.time() - start_time
        print(f"训练完成，耗时: {train_time:.2f}秒")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵 [n_samples, 2]
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        start_time = time.time()
        
        proba = self.model.predict_proba(X)
        
        pred_time = (time.time() - start_time) * 1000
        self.prediction_times.append(pred_time)
        
        return proba
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            threshold: 分类阈值
            
        Returns:
            预测标签
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def get_feature_importance(self) -> np.ndarray:
        """
        获取特征重要性
        
        Returns:
            特征重要性数组
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        return self.model.feature_importances_
    
    def get_params(self, deep: bool = True) -> dict:
        """
        获取参数
        """
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'class_weight': self.class_weight,
            'max_features': self.max_features,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
        }
    
    def set_params(self, **params) -> 'RandomForestWrapper':
        """
        设置参数
        """
        for key, value in params.items():
            setattr(self, key, value)
        return self


class ModelComparator:
    """
    模型比较器
    对比XGBoost、随机森林和逻辑回归的性能
    """
    
    def __init__(self):
        """
        初始化模型比较器
        """
        self.models: Dict[str, BaseEstimator] = {}
        self.results: Dict = {}
        
    def add_model(self, name: str, model: BaseEstimator):
        """
        添加模型
        
        Args:
            name: 模型名称
            model: 模型实例
        """
        self.models[name] = model
        
    def train_all(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: Optional[np.ndarray] = None,
                  y_val: Optional[np.ndarray] = None):
        """
        训练所有模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
        """
        for name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"训练模型: {name}")
            print(f"{'='*50}")
            
            # 训练
            model.fit(X_train, y_train)
            
            print(f"\n{name} 训练完成!")
    
    def compare_predictions(self, X_test: np.ndarray, y_test: np.ndarray,
                            evaluator) -> Dict[str, Dict]:
        """
        对比所有模型的预测性能
        
        Args:
            X_test: 测试特征
            y_test: 测试标签
            evaluator: 评估器实例
            
        Returns:
            各模型的评估结果
        """
        comparison_results = {}
        
        for name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"评估模型: {name}")
            print(f"{'='*50}")
            
            # 评估
            metrics, performance = evaluator.evaluate_with_performance(
                model, X_test, y_test
            )
            
            comparison_results[name] = {
                'metrics': metrics,
                'performance': performance,
            }
            
            # 打印结果
            print(f"\n{name} 评估结果:")
            print(f"  AUC-ROC: {metrics.get('auc_roc', 0):.4f}")
            print(f"  Recall: {metrics.get('recall', 0):.4f}")
            print(f"  Precision: {metrics.get('precision', 0):.4f}")
            print(f"  F1: {metrics.get('f1', 0):.4f}")
            print(f"  平均延迟: {performance.get('mean_latency_ms', 0):.4f} ms")
            print(f"  平均吞吐量: {performance.get('mean_throughput_tps', 0):.2f} TPS")
        
        return comparison_results


def create_default_comparator() -> ModelComparator:
    """
    创建默认的模型比较器（包含XGBoost、随机森林、逻辑回归）
    
    Returns:
        模型比较器实例
    """
    from xgboost_model import XGBoostFraudDetector
    
    comparator = ModelComparator()
    
    # XGBoost
    comparator.add_model('XGBoost', XGBoostFraudDetector(use_cost_sensitive=True))
    
    # 随机森林
    comparator.add_model('RandomForest', RandomForestWrapper(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced_subsample'
    ))
    
    # 逻辑回归
    comparator.add_model('LogisticRegression', LogisticRegressionWrapper(
        C=1.0,
        penalty='l2',
        class_weight='balanced',
        use_scaling=True
    ))
    
    return comparator


if __name__ == "__main__":
    # 测试对比模型
    from data_generator import CreditCardDataGenerator
    from feature_engineering import FeaturePipeline
    from evaluation import ModelEvaluator
    from sklearn.model_selection import train_test_split
    
    # 生成数据
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    # 特征工程
    pipeline = FeaturePipeline()
    X_transformed = pipeline.fit_transform(X, y)
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X_transformed, y, test_size=0.3, stratify=y, random_state=42
    )
    
    # 创建比较器
    comparator = create_default_comparator()
    
    # 训练所有模型
    comparator.train_all(X_train, y_train)
    
    # 对比评估
    evaluator = ModelEvaluator()
    results = comparator.compare_predictions(X_test, y_test, evaluator)
    
    print("\n" + "="*60)
    print("模型对比汇总")
    print("="*60)
    
    print(f"\n{'模型':<20} {'AUC-ROC':<10} {'Recall':<10} {'Precision':<10} {'延迟(ms)':<10} {'TPS':<10}")
    print("-"*80)
    
    for name, result in results.items():
        metrics = result['metrics']
        perf = result['performance']
        print(f"{name:<20} "
              f"{metrics.get('auc_roc', 0):.4f}    "
              f"{metrics.get('recall', 0):.4f}    "
              f"{metrics.get('precision', 0):.4f}    "
              f"{perf.get('mean_latency_ms', 0):.4f}     "
              f"{perf.get('mean_throughput_tps', 0):.0f}")
