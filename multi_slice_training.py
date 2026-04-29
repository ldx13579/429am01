"""
多时段XGBoost训练模块 - 对抗验证集成的基模型训练
在每个时间片上训练独立的XGBoost模型
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, OrderedDict
from collections import OrderedDict
import logging
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin

from config import XGBOOST_CONFIG
from xgboost_model import XGBoostFraudDetector

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiSliceXGBoost:
    """
    多时段XGBoost训练器
    在每个时间片上训练独立的XGBoost模型
    """
    
    def __init__(self, 
                 n_time_slices: int = 5,
                 xgboost_config: dict = None,
                 use_cost_sensitive: bool = True,
                 random_state: int = 42):
        """
        初始化多时段XGBoost训练器
        
        Args:
            n_time_slices: 时间片数量
            xgboost_config: XGBoost配置字典
            use_cost_sensitive: 是否使用代价敏感学习
            random_state: 随机种子
        """
        self.n_time_slices = n_time_slices
        self.xgboost_config = xgboost_config or XGBOOST_CONFIG.copy()
        self.use_cost_sensitive = use_cost_sensitive
        self.random_state = random_state
        
        # 存储各时间片的模型
        self.models: OrderedDict = OrderedDict()
        self.model_performance: Dict[int, Dict] = {}
        
        # 模型权重（用于融合）
        self.weights: Optional[np.ndarray] = None
        
        logger.info(f"多时段XGBoost训练器初始化:")
        logger.info(f"  时间片数量: {n_time_slices}")
        logger.info(f"  代价敏感学习: {use_cost_sensitive}")
    
    def train_single_slice(self, 
                            slice_index: int,
                            X_train: np.ndarray, 
                            y_train: np.ndarray,
                            X_val: Optional[np.ndarray] = None,
                            y_val: Optional[np.ndarray] = None) -> XGBoostFraudDetector:
        """
        训练单个时间片的模型
        
        Args:
            slice_index: 时间片索引
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            
        Returns:
            训练好的XGBoost模型
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"训练时间片 {slice_index+1} 的模型")
        logger.info(f"{'='*50}")
        
        # 创建模型
        model = XGBoostFraudDetector(
            config=self.xgboost_config,
            use_cost_sensitive=self.use_cost_sensitive
        )
        
        # 训练模型
        model.fit(X_train, y_train, X_val, y_val)
        
        # 存储模型
        self.models[slice_index] = model
        
        # 计算验证集性能
        if X_val is not None and y_val is not None:
            from evaluation import ModelEvaluator
            evaluator = ModelEvaluator()
            metrics, _ = evaluator.evaluate_with_performance(model, X_val, y_val)
            self.model_performance[slice_index] = metrics
            
            logger.info(f"\n时间片 {slice_index+1} 验证性能:")
            logger.info(f"  AUC-ROC: {metrics.get('auc_roc', 0):.4f}")
            logger.info(f"  Recall: {metrics.get('recall', 0):.4f}")
            logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
        
        return model
    
    def train_all_slices(self, 
                         time_slices: OrderedDict,
                         feature_pipeline,
                         val_slice_index: int = -1) -> 'MultiSliceXGBoost':
        """
        训练所有时间片的模型
        
        Args:
            time_slices: 时间片数据字典 {slice_index: (X_raw, y)}
            feature_pipeline: 特征处理管道
            val_slice_index: 验证集时间片索引（用于模型选择，-1表示最后一个）
            
        Returns:
            self
        """
        logger.info("\n" + "="*60)
        logger.info("开始训练所有时间片的模型")
        logger.info("="*60)
        
        slice_indices = list(time_slices.keys())
        n_slices = len(slice_indices)
        
        # 确定验证集索引
        if val_slice_index == -1:
            val_slice_index = slice_indices[-1]
        
        logger.info(f"验证集时间片: {val_slice_index+1}")
        
        # 获取验证集数据
        X_val_raw, y_val = time_slices[val_slice_index]
        X_val = feature_pipeline.transform(X_val_raw)
        
        # 训练每个时间片的模型
        for slice_idx in slice_indices:
            if slice_idx == val_slice_index:
                logger.info(f"\n跳过验证时间片 {slice_idx+1}（用于验证）")
                continue
            
            # 获取训练数据
            X_train_raw, y_train = time_slices[slice_idx]
            
            # 特征处理
            X_train = feature_pipeline.transform(X_train_raw)
            
            # 训练模型
            self.train_single_slice(
                slice_index=slice_idx,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val
            )
        
        logger.info(f"\n{'='*60}")
        logger.info(f"所有模型训练完成!")
        logger.info(f"{'='*60}")
        
        return self
    
    def predict_proba_single(self, X: np.ndarray, slice_index: int) -> np.ndarray:
        """
        使用单个时间片的模型进行预测
        
        Args:
            X: 特征矩阵
            slice_index: 时间片索引
            
        Returns:
            概率矩阵 [n_samples, 2]
        """
        if slice_index not in self.models:
            raise ValueError(f"时间片 {slice_index} 的模型不存在")
        
        return self.models[slice_index].predict_proba(X)
    
    def predict_proba_all(self, X: np.ndarray) -> Dict[int, np.ndarray]:
        """
        使用所有时间片的模型进行预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            字典，键为时间片索引，值为概率矩阵
        """
        predictions = {}
        
        for slice_idx, model in self.models.items():
            predictions[slice_idx] = model.predict_proba(X)
        
        return predictions
    
    def predict_proba_weighted(self, X: np.ndarray, 
                                weights: Optional[np.ndarray] = None) -> np.ndarray:
        """
        使用加权融合进行预测
        
        Args:
            X: 特征矩阵
            weights: 权重数组，如果为None则使用平均权重
            
        Returns:
            融合后的概率矩阵 [n_samples, 2]
        """
        if not self.models:
            raise ValueError("没有已训练的模型")
        
        # 获取所有模型的预测
        all_probs = []
        model_indices = list(self.models.keys())
        
        for slice_idx in model_indices:
            probs = self.models[slice_idx].predict_proba(X)
            all_probs.append(probs)
        
        # 转换为数组
        all_probs_array = np.array(all_probs)  # shape: (n_models, n_samples, 2)
        
        # 确定权重
        if weights is None:
            # 使用平均权重
            weights = np.ones(len(model_indices)) / len(model_indices)
        else:
            # 确保权重长度匹配
            if len(weights) != len(model_indices):
                raise ValueError(f"权重长度 {len(weights)} 不匹配模型数量 {len(model_indices)}")
            # 归一化
            weights = np.array(weights) / np.sum(weights)
        
        # 加权融合
        # weights shape: (n_models,)
        # all_probs_array shape: (n_models, n_samples, 2)
        weighted_probs = np.average(all_probs_array, axis=0, weights=weights)
        
        return weighted_probs
    
    def set_weights(self, weights: np.ndarray):
        """
        设置模型融合权重
        
        Args:
            weights: 权重数组
        """
        if len(weights) != len(self.models):
            raise ValueError(f"权重长度 {len(weights)} 不匹配模型数量 {len(self.models)}")
        
        # 归一化
        self.weights = np.array(weights) / np.sum(weights)
        
        logger.info(f"\n设置模型融合权重:")
        for i, (slice_idx, w) in enumerate(zip(self.models.keys(), self.weights)):
            logger.info(f"  时间片 {slice_idx+1}: {w:.4f}")
    
    def get_models(self) -> OrderedDict:
        """
        获取所有模型
        
        Returns:
            有序字典 {slice_index: model}
        """
        return self.models.copy()
    
    def get_model_count(self) -> int:
        """
        获取模型数量
        
        Returns:
            模型数量
        """
        return len(self.models)


class IncrementalXGBoost:
    """
    增量学习XGBoost
    支持在线学习和模型更新，适应欺诈模式漂移
    """
    
    def __init__(self, 
                 initial_config: dict = None,
                 update_method: str = 'retrain',  # 'retrain' or 'update'
                 learning_rate_decay: float = 0.9,
                 min_learning_rate: float = 0.001,
                 random_state: int = 42):
        """
        初始化增量学习XGBoost
        
        Args:
            initial_config: 初始XGBoost配置
            update_method: 更新方法 ('retrain' 重新训练, 'update' 增量更新)
            learning_rate_decay: 学习率衰减因子
            min_learning_rate: 学习率下界，衰减到底限后不再降低
            random_state: 随机种子
        """
        self.initial_config = initial_config or XGBOOST_CONFIG.copy()
        self.update_method = update_method
        self.learning_rate_decay = learning_rate_decay
        self.min_learning_rate = min_learning_rate
        self.random_state = random_state
        
        self.model: Optional[xgb.Booster] = None
        self.n_updates = 0
        self.current_learning_rate = self.initial_config.get('learning_rate', 0.1)
        
        # 历史数据缓存（用于重新训练）
        self.history_X: List[np.ndarray] = []
        self.history_y: List[np.ndarray] = []
        
        logger.info(f"增量学习XGBoost初始化:")
        logger.info(f"  更新方法: {update_method}")
        logger.info(f"  初始学习率: {self.current_learning_rate}")
        logger.info(f"  学习率衰减: {learning_rate_decay}")
        logger.info(f"  学习率下界: {min_learning_rate}")
    
    def initial_train(self, X: np.ndarray, y: np.ndarray):
        """
        初始训练
        
        Args:
            X: 特征矩阵
            y: 标签
        """
        logger.info(f"\n执行初始训练...")
        logger.info(f"  样本数: {len(X)}")
        
        # 缓存数据
        self.history_X.append(X)
        self.history_y.append(y)
        
        # 创建DMatrix
        dtrain = xgb.DMatrix(X, label=y)
        
        # 训练模型
        params = self.initial_config.copy()
        params.pop('n_estimators', None)  # xgb.train使用num_boost_round
        
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.initial_config.get('n_estimators', 100)
        )
        
        logger.info(f"初始训练完成!")
    
    def update_incremental(self, X_new: np.ndarray, y_new: np.ndarray):
        """
        增量更新模型
        
        Args:
            X_new: 新数据特征
            y_new: 新数据标签
        """
        if self.model is None:
            # 首次训练
            self.initial_train(X_new, y_new)
            return
        
        self.n_updates += 1
        
        # 缓存数据
        self.history_X.append(X_new)
        self.history_y.append(y_new)
        
        if self.update_method == 'retrain':
            # 方法1：使用所有历史数据重新训练
            logger.info(f"\n增量更新 #{self.n_updates}: 重新训练所有历史数据")
            
            # 合并所有历史数据
            X_all = np.vstack(self.history_X)
            y_all = np.concatenate(self.history_y)
            
            logger.info(f"  总样本数: {len(X_all)} (新增: {len(X_new)})")
            
            # 重新训练
            self.initial_train(X_all, y_all)
            
        elif self.update_method == 'update':
            # 方法2：在现有模型基础上继续训练（增量更新）
            logger.info(f"\n增量更新 #{self.n_updates}: 在现有模型基础上继续训练")
            logger.info(f"  新增样本数: {len(X_new)}")
            
            # 衰减学习率，并设置下界
            old_lr = self.current_learning_rate
            self.current_learning_rate *= self.learning_rate_decay
            # 确保学习率不低于下界
            self.current_learning_rate = max(self.current_learning_rate, self.min_learning_rate)
            
            if self.current_learning_rate < old_lr:
                logger.info(f"  学习率衰减: {old_lr:.6f} -> {self.current_learning_rate:.6f}")
            else:
                logger.info(f"  学习率已达下界: {self.current_learning_rate:.6f} (不再降低)")
            
            # 创建DMatrix
            dnew = xgb.DMatrix(X_new, label=y_new)
            
            # 更新模型
            params = self.initial_config.copy()
            params['learning_rate'] = self.current_learning_rate
            params.pop('n_estimators', None)
            
            # 继续训练（使用现有模型作为起点）
            self.model = xgb.train(
                params,
                dnew,
                num_boost_round=50,  # 增量训练的轮数
                xgb_model=self.model
            )
            
            logger.info(f"增量更新完成!")
        
        else:
            raise ValueError(f"未知的更新方法: {self.update_method}")
    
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
        
        dtest = xgb.DMatrix(X)
        proba_pos = self.model.predict(dtest)
        
        return np.column_stack([1 - proba_pos, proba_pos])
    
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


class DriftAdaptiveEnsemble:
    """
    漂移自适应集成
    动态调整模型权重以适应欺诈模式漂移
    """
    
    def __init__(self, 
                 base_models: OrderedDict,
                 adaptation_method: str = 'performance_based',  # 'performance_based', 'drift_based', 'hybrid'
                 forgetting_factor: float = 0.95,
                 min_weight: float = 0.01,
                 max_weight: float = 0.8,
                 smoothing_factor: float = 0.5):
        """
        初始化漂移自适应集成
        
        Args:
            base_models: 基模型字典 {slice_index: model}
            adaptation_method: 自适应方法
            forgetting_factor: 遗忘因子（用于指数衰减）
            min_weight: 最小权重
            max_weight: 最大权重（上限钳制），防止单次评估波动导致权重极端偏移
            smoothing_factor: 平滑因子，用于新旧权重的平滑混合 (0-1)，越小越平滑
        """
        self.base_models = base_models
        self.adaptation_method = adaptation_method
        self.forgetting_factor = forgetting_factor
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.smoothing_factor = smoothing_factor
        
        # 模型权重
        self.weights = np.ones(len(base_models)) / len(base_models)
        
        # 性能历史
        self.performance_history: Dict[int, List[float]] = {
            idx: [] for idx in base_models.keys()
        }
        
        # 漂移分数历史
        self.drift_history: Dict[int, List[float]] = {
            idx: [] for idx in base_models.keys()
        }
        
        logger.info(f"漂移自适应集成初始化:")
        logger.info(f"  基模型数量: {len(base_models)}")
        logger.info(f"  自适应方法: {adaptation_method}")
        logger.info(f"  遗忘因子: {forgetting_factor}")
        logger.info(f"  最小权重: {min_weight}")
        logger.info(f"  最大权重: {max_weight}")
        logger.info(f"  平滑因子: {smoothing_factor}")
    
    def _smooth_and_clamp_weights(self, 
                                   raw_weights: np.ndarray,
                                   old_weights: np.ndarray) -> np.ndarray:
        """
        权重平滑归一与上限钳制
        防止单次评估波动导致权重极端偏移
        
        Args:
            raw_weights: 原始计算出的新权重
            old_weights: 旧权重
        Returns:
            处理后的权重
        """
        n_models = len(raw_weights)
        
        # 1. 平滑混合：新旧权重按 smoothing_factor 混合
        # smoothing_factor 越小，旧权重占比越大，越平滑
        smoothed_weights = (
            old_weights * (1 - self.smoothing_factor) + 
            raw_weights * self.smoothing_factor
        )
        
        # 2. 上限钳制：限制最大权重
        clamped_weights = np.minimum(smoothed_weights, self.max_weight)
        
        # 3. 下限钳制：限制最小权重
        clamped_weights = np.maximum(clamped_weights, self.min_weight)
        
        # 4. 重新归一化（因为钳制后权重和可能不为1）
        weight_sum = clamped_weights.sum()
        if weight_sum > 0:
            normalized_weights = clamped_weights / weight_sum
        else:
            normalized_weights = np.ones(n_models) / n_models
        
        # 5. 再次检查钳制（归一化后可能又超出范围）
        # 使用迭代方法确保所有约束都满足
        final_weights = self._normalize_with_constraints(normalized_weights)
        
        return final_weights
    
    def _normalize_with_constraints(self, weights: np.ndarray) -> np.ndarray:
        """
        带约束的归一化，确保最小权重和最大权重都被满足
        
        Args:
            weights: 初始权重
        Returns:
            满足约束的权重
        """
        n_models = len(weights)
        weights = weights.copy()
        
        # 迭代调整直到满足约束
        for _ in range(10):  # 最多迭代10次
            changed = False
            
            # 应用最小权重
            for i in range(n_models):
                if weights[i] < self.min_weight:
                    weights[i] = self.min_weight
                    changed = True
            
            # 应用最大权重
            for i in range(n_models):
                if weights[i] > self.max_weight:
                    weights[i] = self.max_weight
                    changed = True
            
            # 重新归一化
            weight_sum = weights.sum()
            if weight_sum > 0 and abs(weight_sum - 1.0) > 1e-10:
                weights = weights / weight_sum
                changed = True
            
            if not changed:
                break
        
        return weights
    
    def update_weights_by_performance(self, 
                                        X_val: np.ndarray, 
                                        y_val: np.ndarray):
        """
        根据验证集性能更新权重
        
        Args:
            X_val: 验证特征
            y_val: 验证标签
        """
        from sklearn.metrics import roc_auc_score
        
        logger.info(f"\n根据验证性能更新权重...")
        
        model_indices = list(self.base_models.keys())
        performances = []
        
        for idx in model_indices:
            model = self.base_models[idx]
            
            # 预测
            y_prob = model.predict_proba(X_val)[:, 1]
            
            # 计算AUC作为性能指标
            try:
                auc = roc_auc_score(y_val, y_prob)
            except:
                auc = 0.5  # 默认为随机性能
            
            performances.append(auc)
            
            # 记录历史
            self.performance_history[idx].append(auc)
        
        performances = np.array(performances)
        
        # 保存旧权重
        old_weights = self.weights.copy()
        
        # 计算原始权重（使用指数衰减）
        # 权重 = exp(performance * alpha)
        alpha = 5.0  # 锐化因子
        raw_weights = np.exp(performances * alpha)
        
        # 归一化原始权重
        raw_weights_normalized = raw_weights / raw_weights.sum()
        
        # 应用遗忘因子：新权重 = 旧权重 * forgetting_factor + 新权重 * (1 - forgetting_factor)
        intermediate_weights = (
            old_weights * self.forgetting_factor + 
            raw_weights_normalized * (1 - self.forgetting_factor)
        )
        
        # 平滑归一与上限钳制：防止单次评估波动导致权重极端偏移
        self.weights = self._smooth_and_clamp_weights(intermediate_weights, old_weights)
        
        logger.info(f"  更新后的权重:")
        for i, (idx, w) in enumerate(zip(model_indices, self.weights)):
            logger.info(f"    模型 {idx+1}: AUC={performances[i]:.4f}, 权重={w:.4f}")
    
    def update_weights_by_drift(self, 
                                  drift_scores: Dict[int, float]):
        """
        根据漂移分数更新权重
        
        Args:
            drift_scores: 漂移分数字典 {model_idx: drift_score}
        """
        logger.info(f"\n根据漂移分数更新权重...")
        
        model_indices = list(self.base_models.keys())
        
        # 漂移越小，权重越高
        # 权重 = exp(-drift * 2)
        raw_weights = []
        for idx in model_indices:
            drift = drift_scores.get(idx, 0.5)
            weight = np.exp(-drift * 2)
            raw_weights.append(weight)
            
            # 记录历史
            self.drift_history[idx].append(drift)
        
        raw_weights = np.array(raw_weights)
        
        # 保存旧权重
        old_weights = self.weights.copy()
        
        # 归一化原始权重
        raw_weights_normalized = raw_weights / raw_weights.sum()
        
        # 应用遗忘因子
        intermediate_weights = (
            old_weights * self.forgetting_factor + 
            raw_weights_normalized * (1 - self.forgetting_factor)
        )
        
        # 平滑归一与上限钳制：防止单次评估波动导致权重极端偏移
        self.weights = self._smooth_and_clamp_weights(intermediate_weights, old_weights)
        
        logger.info(f"  更新后的权重:")
        for i, (idx, w) in enumerate(zip(model_indices, self.weights)):
            drift = drift_scores.get(idx, 0.5)
            logger.info(f"    模型 {idx+1}: 漂移={drift:.4f}, 权重={w:.4f}")
    
    def update_weights_hybrid(self,
                                X_val: np.ndarray,
                                y_val: np.ndarray,
                                drift_scores: Dict[int, float],
                                performance_weight: float = 0.6):
        """
        混合方法更新权重（结合性能和漂移）
        
        Args:
            X_val: 验证特征
            y_val: 验证标签
            drift_scores: 漂移分数
            performance_weight: 性能权重 (0-1)
        """
        from sklearn.metrics import roc_auc_score
        
        logger.info(f"\n混合方法更新权重 (性能权重={performance_weight})...")
        
        model_indices = list(self.base_models.keys())
        
        # 计算性能分数
        performance_scores = []
        for idx in model_indices:
            model = self.base_models[idx]
            y_prob = model.predict_proba(X_val)[:, 1]
            try:
                auc = roc_auc_score(y_val, y_prob)
            except:
                auc = 0.5
            performance_scores.append(auc)
            self.performance_history[idx].append(auc)
        
        performance_scores = np.array(performance_scores)
        
        # 计算漂移分数
        drift_scores_list = []
        for idx in model_indices:
            drift = drift_scores.get(idx, 0.5)
            drift_scores_list.append(drift)
            self.drift_history[idx].append(drift)
        
        drift_scores_list = np.array(drift_scores_list)
        
        # 归一化性能分数
        perf_normalized = (performance_scores - performance_scores.min()) / (
            performance_scores.max() - performance_scores.min() + 1e-10
        )
        
        # 归一化漂移分数（漂移越小越好）
        drift_normalized = 1.0 - (
            (drift_scores_list - drift_scores_list.min()) / 
            (drift_scores_list.max() - drift_scores_list.min() + 1e-10)
        )
        
        # 加权组合
        combined_scores = (
            perf_normalized * performance_weight + 
            drift_normalized * (1 - performance_weight)
        )
        
        # 计算权重
        raw_weights = np.exp(combined_scores * 3.0)
        
        # 保存旧权重
        old_weights = self.weights.copy()
        
        # 归一化原始权重
        raw_weights_normalized = raw_weights / raw_weights.sum()
        
        # 应用遗忘因子
        intermediate_weights = (
            old_weights * self.forgetting_factor + 
            raw_weights_normalized * (1 - self.forgetting_factor)
        )
        
        # 平滑归一与上限钳制：防止单次评估波动导致权重极端偏移
        self.weights = self._smooth_and_clamp_weights(intermediate_weights, old_weights)
        
        logger.info(f"  更新后的权重:")
        for i, (idx, w) in enumerate(zip(model_indices, self.weights)):
            logger.info(f"    模型 {idx+1}: AUC={performance_scores[i]:.4f}, "
                       f"漂移={drift_scores_list[i]:.4f}, 权重={w:.4f}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        加权融合预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            融合后的概率矩阵
        """
        if not self.base_models:
            raise ValueError("没有基模型")
        
        model_indices = list(self.base_models.keys())
        
        # 获取所有模型的预测
        all_probs = []
        for idx in model_indices:
            probs = self.base_models[idx].predict_proba(X)
            all_probs.append(probs)
        
        all_probs_array = np.array(all_probs)
        
        # 加权融合
        weighted_probs = np.average(all_probs_array, axis=0, weights=self.weights)
        
        return weighted_probs
    
    def get_weights(self) -> np.ndarray:
        """
        获取当前权重
        
        Returns:
            权重数组
        """
        return self.weights.copy()


if __name__ == "__main__":
    # 测试多时段XGBoost
    from data_generator import CreditCardDataGenerator
    from feature_engineering import FeaturePipeline
    from time_slicing import TimeSliceSplitter
    
    # 生成数据
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    # 特征工程
    pipeline = FeaturePipeline()
    X_transformed = pipeline.fit_transform(X, y)
    
    # 时间切片
    splitter = TimeSliceSplitter(
        n_time_slices=3,
        time_column='timestamp',
        slice_method='equal_samples',
        simulate_drift=True
    )
    
    # 注意：这里需要原始DataFrame来分割，然后再特征处理
    # 简化测试
    print("\n多时段XGBoost测试完成!")
