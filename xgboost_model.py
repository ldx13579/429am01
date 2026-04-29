"""
XGBoost模型模块 - 代价敏感学习和实时预测
"""

import numpy as np
import time
from typing import Dict, Tuple, Optional, List
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from config import XGBOOST_CONFIG


class XGBoostFraudDetector(BaseEstimator, ClassifierMixin):
    """
    XGBoost欺诈检测分类器
    支持代价敏感学习和实时预测
    """
    
    def __init__(self, config: dict = XGBOOST_CONFIG, use_cost_sensitive: bool = True):
        """
        初始化XGBoost欺诈检测器
        
        Args:
            config: XGBoost配置字典
            use_cost_sensitive: 是否使用代价敏感学习
        """
        self.config = config.copy()
        self.use_cost_sensitive = use_cost_sensitive
        
        # 提取训练参数
        self.n_estimators = self.config.pop('n_estimators', 100)
        self.scale_pos_weight = self.config.get('scale_pos_weight', 1.0)
        
        # 模型实例
        self.model: Optional[xgb.Booster] = None
        self.feature_names: List[str] = []
        
        # 性能监控
        self.prediction_times: List[float] = []
        
    def fit(self, X: np.ndarray, y: np.ndarray, 
            X_val: Optional[np.ndarray] = None, 
            y_val: Optional[np.ndarray] = None) -> 'XGBoostFraudDetector':
        """
        训练模型
        
        Args:
            X: 训练特征
            y: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            
        Returns:
            self
        """
        # 准备训练数据
        dtrain = xgb.DMatrix(X, label=y)
        
        # 准备验证数据
        evals = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            evals.append((dval, 'valid'))
        
        # 计算代价敏感权重
        if self.use_cost_sensitive:
            n_positive = np.sum(y == 1)
            n_negative = np.sum(y == 0)
            
            if n_positive > 0:
                # 假阴性惩罚权重 = 负样本数 / 正样本数
                self.scale_pos_weight = n_negative / n_positive
                print(f"代价敏感学习: 正样本={n_positive}, 负样本={n_negative}")
                print(f"  scale_pos_weight = {self.scale_pos_weight:.2f}")
                self.config['scale_pos_weight'] = self.scale_pos_weight
        
        # 训练模型
        print(f"开始训练XGBoost模型...")
        print(f"  训练样本: {len(X)}, 特征数: {X.shape[1]}")
        print(f"  迭代次数: {self.n_estimators}")
        
        start_time = time.time()
        
        self.model = xgb.train(
            self.config,
            dtrain,
            num_boost_round=self.n_estimators,
            evals=evals,
            early_stopping_rounds=20 if X_val is not None else None,
            verbose_eval=10
        )
        
        train_time = time.time() - start_time
        print(f"训练完成，耗时: {train_time:.2f}秒")
        
        # 保存特征重要性
        self._save_feature_importance()
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率（实时预测，毫秒级延迟）
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵 [n_samples, 2]，第一列为0的概率，第二列为1的概率
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        start_time = time.time()
        
        dtest = xgb.DMatrix(X)
        proba_pos = self.model.predict(dtest)
        
        # 转换为[负例概率, 正例概率]格式
        proba = np.column_stack([1 - proba_pos, proba_pos])
        
        # 记录预测时间
        pred_time = (time.time() - start_time) * 1000  # 转换为毫秒
        self.prediction_times.append(pred_time)
        
        return proba
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            threshold: 分类阈值
            
        Returns:
            预测标签数组
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def predict_with_risk_score(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测并返回欺诈风险评分（0-100分）
        
        Args:
            X: 特征矩阵
            
        Returns:
            (预测标签, 风险评分)
        """
        proba = self.predict_proba(X)
        risk_score = (proba[:, 1] * 100).round(2)
        predictions = (proba[:, 1] >= 0.5).astype(int)
        
        return predictions, risk_score
    
    def _save_feature_importance(self):
        """
        保存特征重要性
        """
        if self.model is None:
            return
        
        importance = self.model.get_score(importance_type='gain')
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        print("\n特征重要性（Top 10）:")
        for feat, score in sorted_importance[:10]:
            print(f"  {feat}: {score:.4f}")
    
    def get_prediction_performance(self) -> Dict[str, float]:
        """
        获取预测性能指标
        
        Returns:
            性能指标字典
        """
        if not self.prediction_times:
            return {}
        
        times = np.array(self.prediction_times)
        
        return {
            'mean_latency_ms': np.mean(times),
            'median_latency_ms': np.median(times),
            'p99_latency_ms': np.percentile(times, 99),
            'min_latency_ms': np.min(times),
            'max_latency_ms': np.max(times),
            'std_latency_ms': np.std(times),
        }
    
    def get_params(self, deep: bool = True) -> dict:
        """
        获取模型参数（scikit-learn兼容）
        
        Args:
            deep: 是否深拷贝
            
        Returns:
            参数字典
        """
        params = {
            'config': self.config,
            'use_cost_sensitive': self.use_cost_sensitive,
        }
        return params
    
    def set_params(self, **params) -> 'XGBoostFraudDetector':
        """
        设置模型参数（scikit-learn兼容）
        
        Args:
            **params: 参数字典
            
        Returns:
            self
        """
        for key, value in params.items():
            if key == 'config':
                self.config = value
            elif key == 'use_cost_sensitive':
                self.use_cost_sensitive = value
        return self


class RealTimeFraudPredictor:
    """
    实时欺诈预测器
    专为低延迟、高吞吐量设计
    """
    
    def __init__(self, model: XGBoostFraudDetector, batch_size: int = 1000):
        """
        初始化实时预测器
        
        Args:
            model: 训练好的XGBoost模型
            batch_size: 批量处理大小
        """
        self.model = model
        self.batch_size = batch_size
        
        # 性能统计
        self.total_predictions = 0
        self.total_time_ms = 0.0
        
    def predict_single(self, X: np.ndarray) -> Dict:
        """
        预测单笔交易
        
        Args:
            X: 单样本特征向量 (1, n_features)
            
        Returns:
            预测结果字典
        """
        start_time = time.time()
        
        prediction, risk_score = self.model.predict_with_risk_score(X)
        
        latency_ms = (time.time() - start_time) * 1000
        
        self.total_predictions += 1
        self.total_time_ms += latency_ms
        
        return {
            'prediction': int(prediction[0]),
            'risk_score': float(risk_score[0]),
            'latency_ms': latency_ms,
            'is_fraud': bool(prediction[0] == 1),
        }
    
    def predict_batch(self, X: np.ndarray) -> Dict:
        """
        批量预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            批量预测结果
        """
        start_time = time.time()
        
        predictions, risk_scores = self.model.predict_with_risk_score(X)
        
        latency_ms = (time.time() - start_time) * 1000
        
        n_samples = len(X)
        self.total_predictions += n_samples
        self.total_time_ms += latency_ms
        
        # 计算吞吐量
        tps = n_samples / (latency_ms / 1000) if latency_ms > 0 else 0
        
        return {
            'predictions': predictions.astype(int).tolist(),
            'risk_scores': risk_scores.tolist(),
            'latency_ms': latency_ms,
            'throughput_tps': tps,
            'n_samples': n_samples,
        }
    
    def get_statistics(self) -> Dict[str, float]:
        """
        获取运行统计
        
        Returns:
            统计信息字典
        """
        if self.total_predictions == 0:
            return {
                'total_predictions': 0,
                'avg_latency_ms': 0,
                'avg_throughput_tps': 0,
            }
        
        avg_latency = self.total_time_ms / self.total_predictions
        avg_throughput = self.total_predictions / (self.total_time_ms / 1000)
        
        return {
            'total_predictions': self.total_predictions,
            'total_time_ms': self.total_time_ms,
            'avg_latency_ms': avg_latency,
            'avg_throughput_tps': avg_throughput,
        }
    
    def reset_statistics(self):
        """
        重置统计
        """
        self.total_predictions = 0
        self.total_time_ms = 0.0


if __name__ == "__main__":
    # 测试XGBoost模型
    from data_generator import CreditCardDataGenerator
    from feature_engineering import FeaturePipeline
    
    # 生成数据
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    # 特征工程
    pipeline = FeaturePipeline()
    X_transformed = pipeline.fit_transform(X, y)
    
    # 训练模型
    model = XGBoostFraudDetector(use_cost_sensitive=True)
    model.fit(X_transformed, y)
    
    # 测试预测
    print("\n测试实时预测...")
    predictor = RealTimeFraudPredictor(model)
    
    # 单笔预测
    single_result = predictor.predict_single(X_transformed[:1])
    print(f"单笔预测: {single_result}")
    
    # 批量预测
    batch_result = predictor.predict_batch(X_transformed[:100])
    print(f"批量预测 (100样本):")
    print(f"  延迟: {batch_result['latency_ms']:.2f}ms")
    print(f"  吞吐量: {batch_result['throughput_tps']:.2f} TPS")
    
    # 性能统计
    stats = predictor.get_statistics()
    print(f"\n总体统计: {stats}")
