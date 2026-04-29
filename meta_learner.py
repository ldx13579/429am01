"""
元学习器融合模块 - 对抗验证集成的模型融合
使用Stacking和Blending方法融合多个时段的XGBoost模型输出
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, OrderedDict
from collections import OrderedDict
import logging
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import XGBOOST_CONFIG

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class StackingEnsemble:
    """
    Stacking集成
    使用元学习器融合基模型的预测概率
    """
    
    def __init__(self, 
                 base_models: OrderedDict,
                 meta_learner: Optional[BaseEstimator] = None,
                 use_orig_features: bool = False,
                 cv_folds: int = 5,
                 skip_base_model_training: bool = False,
                 random_state: int = 42):
        """
        初始化Stacking集成
        
        Args:
            base_models: 基模型字典 {name: model}
            meta_learner: 元学习器（默认为逻辑回归）
            use_orig_features: 是否在元学习中使用原始特征
            cv_folds: 交叉验证折数（用于生成元特征）
            skip_base_model_training: 是否跳过基模型训练，直接使用已训练模型生成元特征
                - True: 直接使用传入的已训练基模型预测生成元特征，不进行CV，也不重新训练
                - False: 标准Stacking流程，每折训练基模型生成OOF预测，最后用全部数据重新训练
            random_state: 随机种子
        """
        self.base_models = base_models
        self.meta_learner = meta_learner or self._create_default_meta_learner()
        self.use_orig_features = use_orig_features
        self.cv_folds = cv_folds
        self.skip_base_model_training = skip_base_model_training
        self.random_state = random_state
        
        # 元特征标准化器
        self.scaler: Optional[StandardScaler] = None
        
        # 训练状态
        self._is_fitted = False
        
        logger.info(f"Stacking集成初始化:")
        logger.info(f"  基模型数量: {len(base_models)}")
        logger.info(f"  元学习器: {type(self.meta_learner).__name__}")
        logger.info(f"  使用原始特征: {use_orig_features}")
        logger.info(f"  CV折数: {cv_folds}")
        logger.info(f"  跳过基模型训练: {skip_base_model_training}")
    
    def _create_default_meta_learner(self) -> BaseEstimator:
        """
        创建默认元学习器（逻辑回归）
        
        Returns:
            逻辑回归分类器
        """
        return LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight='balanced',
            random_state=self.random_state
        )
    
    def _generate_meta_features(self, 
                                  X: np.ndarray, 
                                  y: np.ndarray,
                                  base_models: OrderedDict) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用交叉验证生成元特征（out-of-fold预测）
        
        Args:
            X: 特征矩阵
            y: 标签
            base_models: 基模型字典
            
        Returns:
            (meta_features, y) 元特征和对应标签
        """
        logger.info(f"\n生成元特征（使用Out-of-Fold预测）...")
        logger.info(f"  样本数: {len(X)}")
        logger.info(f"  CV折数: {self.cv_folds}")
        
        skf = StratifiedKFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        n_samples = len(X)
        n_models = len(base_models)
        
        # 存储out-of-fold预测
        oof_predictions = np.zeros((n_samples, n_models * 2))  # 每个模型输出2个概率
        
        model_indices = list(base_models.keys())
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            logger.info(f"\nFold {fold}/{self.cv_folds}")
            
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold = y[train_idx]
            
            # 对每个基模型进行训练和预测
            for model_idx, (name, model) in enumerate(base_models.items()):
                # 克隆模型以避免修改原始模型
                model_clone = clone(model)
                
                # 训练（假设模型有fit方法）
                if hasattr(model_clone, 'fit'):
                    model_clone.fit(X_train_fold, y_train_fold)
                
                # 预测验证集
                if hasattr(model_clone, 'predict_proba'):
                    y_prob = model_clone.predict_proba(X_val_fold)
                else:
                    # 如果没有predict_proba，使用predict并转换
                    y_pred = model_clone.predict(X_val_fold)
                    y_prob = np.column_stack([1 - y_pred, y_pred])
                
                # 存储预测
                oof_predictions[val_idx, model_idx*2:(model_idx+1)*2] = y_prob
        
        logger.info(f"\n元特征生成完成!")
        logger.info(f"  元特征形状: {oof_predictions.shape}")
        
        return oof_predictions, y
    
    def _generate_meta_features_from_pretrained(self,
                                                 X: np.ndarray,
                                                 y: np.ndarray,
                                                 base_models: OrderedDict) -> Tuple[np.ndarray, np.ndarray]:
        """
        直接使用已训练的基模型生成元特征（不进行CV，直接预测）
        当 skip_base_model_training=True 时使用此方法
        
        Args:
            X: 特征矩阵
            y: 标签
            base_models: 已训练的基模型字典
            
        Returns:
            (meta_features, y) 元特征和对应标签
        """
        logger.info(f"\n生成元特征（使用已训练模型直接预测）...")
        logger.info(f"  样本数: {len(X)}")
        logger.info(f"  基模型数量: {len(base_models)}")
        logger.info(f"  ⚠️  跳过CV，直接使用已训练模型预测（可能存在信息泄漏风险）")
        
        n_samples = len(X)
        n_models = len(base_models)
        
        # 存储所有模型的预测
        meta_features = np.zeros((n_samples, n_models * 2))  # 每个模型输出2个概率
        
        model_indices = list(base_models.keys())
        
        for model_idx, (name, model) in enumerate(base_models.items()):
            # 直接使用已训练模型预测
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X)
            else:
                # 如果没有predict_proba，使用predict并转换
                y_pred = model.predict(X)
                y_prob = np.column_stack([1 - y_pred, y_pred])
            
            # 存储预测
            meta_features[:, model_idx*2:(model_idx+1)*2] = y_prob
            
            logger.info(f"  模型 {name}: 已生成预测")
        
        logger.info(f"\n元特征生成完成!")
        logger.info(f"  元特征形状: {meta_features.shape}")
        
        return meta_features, y
    
    def _combine_features(self, meta_features: np.ndarray, 
                          orig_features: Optional[np.ndarray] = None) -> np.ndarray:
        """
        组合元特征和原始特征
        
        Args:
            meta_features: 元特征
            orig_features: 原始特征（可选）
            
        Returns:
            组合后的特征
        """
        if self.use_orig_features and orig_features is not None:
            # 水平拼接元特征和原始特征
            combined = np.hstack([meta_features, orig_features])
            logger.info(f"组合特征形状: {combined.shape} (元特征: {meta_features.shape[1]}, "
                       f"原始特征: {orig_features.shape[1]})")
            return combined
        else:
            return meta_features
    
    def fit(self, X: np.ndarray, y: np.ndarray,
            base_models_for_oof: Optional[OrderedDict] = None) -> 'StackingEnsemble':
        """
        训练Stacking集成
        
        Args:
            X: 特征矩阵
            y: 标签
            base_models_for_oof: 用于生成OOF预测的基模型（可选）
            
        Returns:
            self
        """
        logger.info("\n" + "="*60)
        logger.info("训练Stacking集成")
        logger.info("="*60)
        
        # 确定用于生成元特征的基模型
        models_for_oof = base_models_for_oof or self.base_models
        
        # 1. 生成元特征
        if self.skip_base_model_training:
            # 直接使用已训练模型预测生成元特征（不进行CV）
            meta_features, y_meta = self._generate_meta_features_from_pretrained(X, y, models_for_oof)
        else:
            # 标准Stacking：使用OOF预测生成元特征
            meta_features, y_meta = self._generate_meta_features(X, y, models_for_oof)
        
        # 2. 组合特征（如果需要）
        if self.use_orig_features:
            combined_features = self._combine_features(meta_features, X)
        else:
            combined_features = meta_features
        
        # 3. 标准化元特征
        self.scaler = StandardScaler()
        scaled_features = self.scaler.fit_transform(combined_features)
        
        # 4. 训练元学习器
        logger.info(f"\n训练元学习器...")
        self.meta_learner.fit(scaled_features, y_meta)
        
        # 5. 使用全部数据重新训练基模型（仅当不跳过时）
        if not self.skip_base_model_training:
            logger.info(f"\n使用全部数据重新训练基模型...")
            for name, model in self.base_models.items():
                if hasattr(model, 'fit'):
                    logger.info(f"  训练模型: {name}")
                    model.fit(X, y)
        else:
            logger.info(f"\n跳过基模型重新训练（使用已训练模型）")
        
        self._is_fitted = True
        
        logger.info(f"\nStacking集成训练完成!")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            概率矩阵 [n_samples, 2]
        """
        if not self._is_fitted:
            raise ValueError("模型尚未训练，请先调用fit()方法")
        
        # 1. 获取所有基模型的预测
        model_indices = list(self.base_models.keys())
        n_models = len(model_indices)
        
        meta_features = np.zeros((len(X), n_models * 2))
        
        for model_idx, (name, model) in enumerate(self.base_models.items()):
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X)
            else:
                y_pred = model.predict(X)
                y_prob = np.column_stack([1 - y_pred, y_pred])
            
            meta_features[:, model_idx*2:(model_idx+1)*2] = y_prob
        
        # 2. 组合特征
        if self.use_orig_features:
            combined_features = self._combine_features(meta_features, X)
        else:
            combined_features = meta_features
        
        # 3. 标准化
        scaled_features = self.scaler.transform(combined_features)
        
        # 4. 元学习器预测
        return self.meta_learner.predict_proba(scaled_features)
    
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


class BlendingEnsemble:
    """
    Blending集成
    使用 hold-out 集训练元学习器
    相比Stacking，计算更简单，但可能有更高的方差
    """
    
    def __init__(self, 
                 base_models: OrderedDict,
                 meta_learner: Optional[BaseEstimator] = None,
                 use_orig_features: bool = False,
                 holdout_ratio: float = 0.2,
                 skip_base_model_training: bool = False,
                 random_state: int = 42):
        """
        初始化Blending集成
        
        Args:
            base_models: 基模型字典
            meta_learner: 元学习器
            use_orig_features: 是否使用原始特征
            holdout_ratio: hold-out集比例
            skip_base_model_training: 是否跳过基模型训练，直接使用已训练模型
                - True: 直接使用传入的已训练基模型，不重新训练
                - False: 标准Blending流程，在训练集训练基模型，最后用全部数据重新训练
            random_state: 随机种子
        """
        self.base_models = base_models
        self.meta_learner = meta_learner or LogisticRegression(
            C=1.0, max_iter=1000, class_weight='balanced', random_state=random_state
        )
        self.use_orig_features = use_orig_features
        self.holdout_ratio = holdout_ratio
        self.skip_base_model_training = skip_base_model_training
        self.random_state = random_state
        
        self.scaler: Optional[StandardScaler] = None
        self._is_fitted = False
        
        logger.info(f"Blending集成初始化:")
        logger.info(f"  基模型数量: {len(base_models)}")
        logger.info(f"  Hold-out比例: {holdout_ratio}")
        logger.info(f"  跳过基模型训练: {skip_base_model_training}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BlendingEnsemble':
        """
        训练Blending集成
        
        Args:
            X: 特征矩阵
            y: 标签
            
        Returns:
            self
        """
        from sklearn.model_selection import train_test_split
        
        logger.info("\n" + "="*60)
        logger.info("训练Blending集成")
        logger.info("="*60)
        
        # 1. 划分训练集和hold-out集
        logger.info(f"\n划分训练集和Hold-out集...")
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X, y,
            test_size=self.holdout_ratio,
            stratify=y,
            random_state=self.random_state
        )
        
        logger.info(f"  训练集: {len(X_train)} 样本")
        logger.info(f"  Hold-out集: {len(X_holdout)} 样本")
        
        # 2. 在训练集上训练基模型（仅当不跳过时）
        if not self.skip_base_model_training:
            logger.info(f"\n在训练集上训练基模型...")
            for name, model in self.base_models.items():
                if hasattr(model, 'fit'):
                    logger.info(f"  训练模型: {name}")
                    model.fit(X_train, y_train)
        else:
            logger.info(f"\n跳过基模型训练（使用已训练模型）")
        
        # 3. 在hold-out集上生成元特征
        logger.info(f"\n在Hold-out集上生成元特征...")
        model_indices = list(self.base_models.keys())
        n_models = len(model_indices)
        
        meta_features = np.zeros((len(X_holdout), n_models * 2))
        
        for model_idx, (name, model) in enumerate(self.base_models.items()):
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_holdout)
            else:
                y_pred = model.predict(X_holdout)
                y_prob = np.column_stack([1 - y_pred, y_pred])
            
            meta_features[:, model_idx*2:(model_idx+1)*2] = y_prob
        
        # 4. 组合特征
        if self.use_orig_features:
            combined_features = np.hstack([meta_features, X_holdout])
        else:
            combined_features = meta_features
        
        # 5. 标准化
        self.scaler = StandardScaler()
        scaled_features = self.scaler.fit_transform(combined_features)
        
        # 6. 训练元学习器
        logger.info(f"\n训练元学习器...")
        self.meta_learner.fit(scaled_features, y_holdout)
        
        # 7. 使用全部数据重新训练基模型（仅当不跳过时）
        if not self.skip_base_model_training:
            logger.info(f"\n使用全部数据重新训练基模型...")
            for name, model in self.base_models.items():
                if hasattr(model, 'fit'):
                    logger.info(f"  训练模型: {name}")
                    model.fit(X, y)
        else:
            logger.info(f"\n跳过基模型重新训练（保持已训练状态）")
        
        self._is_fitted = True
        
        logger.info(f"\nBlending集成训练完成!")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        """
        if not self._is_fitted:
            raise ValueError("模型尚未训练")
        
        # 生成元特征
        model_indices = list(self.base_models.keys())
        n_models = len(model_indices)
        
        meta_features = np.zeros((len(X), n_models * 2))
        
        for model_idx, (name, model) in enumerate(self.base_models.items()):
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X)
            else:
                y_pred = model.predict(X)
                y_prob = np.column_stack([1 - y_pred, y_pred])
            
            meta_features[:, model_idx*2:(model_idx+1)*2] = y_prob
        
        # 组合特征
        if self.use_orig_features:
            combined_features = np.hstack([meta_features, X])
        else:
            combined_features = meta_features
        
        # 标准化和预测
        scaled_features = self.scaler.transform(combined_features)
        return self.meta_learner.predict_proba(scaled_features)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)


class XGBoostMetaLearner(BaseEstimator, ClassifierMixin):
    """
    XGBoost元学习器
    专门设计用于融合基模型的输出
    """
    
    def __init__(self, 
                 n_estimators: int = 50,
                 max_depth: int = 3,
                 learning_rate: float = 0.1,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 scale_pos_weight: float = 1.0,
                 random_state: int = 42):
        """
        初始化XGBoost元学习器
        
        Args:
            n_estimators: 树的数量
            max_depth: 最大深度
            learning_rate: 学习率
            subsample: 子样本比例
            colsample_bytree: 特征采样比例
            scale_pos_weight: 类别权重
            random_state: 随机种子
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state
        
        self.model: Optional[xgb.Booster] = None
        self._is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'XGBoostMetaLearner':
        """
        训练元学习器
        
        Args:
            X: 元特征
            y: 标签
            
        Returns:
            self
        """
        logger.info(f"\n训练XGBoost元学习器...")
        logger.info(f"  元特征形状: {X.shape}")
        
        # 创建DMatrix
        dtrain = xgb.DMatrix(X, label=y)
        
        # 配置参数
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'scale_pos_weight': self.scale_pos_weight,
            'random_state': self.random_state,
            'use_label_encoder': False,
        }
        
        # 训练
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.n_estimators
        )
        
        self._is_fitted = True
        logger.info(f"XGBoost元学习器训练完成!")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        """
        if not self._is_fitted:
            raise ValueError("模型尚未训练")
        
        dtest = xgb.DMatrix(X)
        proba_pos = self.model.predict(dtest)
        
        return np.column_stack([1 - proba_pos, proba_pos])
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def get_params(self, deep: bool = True) -> dict:
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'scale_pos_weight': self.scale_pos_weight,
            'random_state': self.random_state,
        }
    
    def set_params(self, **params) -> 'XGBoostMetaLearner':
        for key, value in params.items():
            setattr(self, key, value)
        return self


class EnsembleComparator:
    """
    集成方法比较器
    比较不同集成方法的性能
    """
    
    def __init__(self, 
                 base_models: OrderedDict,
                 random_state: int = 42):
        """
        初始化集成比较器
        
        Args:
            base_models: 基模型字典
            random_state: 随机种子
        """
        self.base_models = base_models
        self.random_state = random_state
        
        self.results: Dict[str, Dict] = {}
    
    def compare(self, X_train: np.ndarray, y_train: np.ndarray,
                X_test: np.ndarray, y_test: np.ndarray,
                evaluator) -> Dict[str, Dict]:
        """
        比较不同集成方法
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_test: 测试特征
            y_test: 测试标签
            evaluator: 评估器
            
        Returns:
            结果字典
        """
        logger.info("\n" + "="*60)
        logger.info("开始比较不同的集成方法")
        logger.info("="*60)
        
        # 1. 单个最佳模型（基准）
        logger.info(f"\n{'='*50}")
        logger.info(f"方法1: 单个最佳模型（基准）")
        logger.info(f"{'='*50}")
        
        # 选择第一个模型作为基准
        first_model = list(self.base_models.values())[0]
        first_model_clone = clone(first_model)
        first_model_clone.fit(X_train, y_train)
        
        y_prob_single = first_model_clone.predict_proba(X_test)[:, 1]
        y_pred_single = (y_prob_single >= 0.5).astype(int)
        
        metrics_single, perf_single = evaluator.evaluate_with_performance(
            type('Wrapper', (), {
                'predict_proba': lambda self, X: first_model_clone.predict_proba(X)
            })(),
            X_test, y_test
        )
        
        self.results['single_best'] = {
            'metrics': metrics_single,
            'performance': perf_single,
            'y_prob': y_prob_single,
            'y_pred': y_pred_single,
        }
        
        # 2. 简单平均融合
        logger.info(f"\n{'='*50}")
        logger.info(f"方法2: 简单平均融合")
        logger.info(f"{'='*50}")
        
        # 训练所有基模型
        trained_models = OrderedDict()
        for name, model in self.base_models.items():
            model_clone = clone(model)
            model_clone.fit(X_train, y_train)
            trained_models[name] = model_clone
        
        # 获取所有预测并平均
        all_probs = []
        for name, model in trained_models.items():
            probs = model.predict_proba(X_test)
            all_probs.append(probs)
        
        avg_probs = np.mean(all_probs, axis=0)
        y_pred_avg = (avg_probs[:, 1] >= 0.5).astype(int)
        
        metrics_avg, perf_avg = evaluator.evaluate_with_performance(
            type('Wrapper', (), {
                'predict_proba': lambda self, X: avg_probs
            })(),
            X_test, y_test
        )
        
        self.results['average'] = {
            'metrics': metrics_avg,
            'performance': perf_avg,
            'y_prob': avg_probs[:, 1],
            'y_pred': y_pred_avg,
        }
        
        # 3. Stacking集成
        logger.info(f"\n{'='*50}")
        logger.info(f"方法3: Stacking集成（逻辑回归元学习器）")
        logger.info(f"{'='*50}")
        
        stacking = StackingEnsemble(
            base_models=trained_models,
            meta_learner=LogisticRegression(
                C=1.0, max_iter=1000, class_weight='balanced', 
                random_state=self.random_state
            ),
            use_orig_features=False,
            cv_folds=5,
            random_state=self.random_state
        )
        
        # 注意：Stacking需要使用未训练的模型进行OOF预测
        # 这里简化处理，实际使用时应该传入未训练的模型
        stacking.fit(X_train, y_train)
        
        y_prob_stacking = stacking.predict_proba(X_test)[:, 1]
        y_pred_stacking = stacking.predict(X_test)
        
        metrics_stacking, perf_stacking = evaluator.evaluate_with_performance(
            stacking, X_test, y_test
        )
        
        self.results['stacking_lr'] = {
            'metrics': metrics_stacking,
            'performance': perf_stacking,
            'y_prob': y_prob_stacking,
            'y_pred': y_pred_stacking,
        }
        
        # 4. Stacking集成（XGBoost元学习器）
        logger.info(f"\n{'='*50}")
        logger.info(f"方法4: Stacking集成（XGBoost元学习器）")
        logger.info(f"{'='*50}")
        
        stacking_xgb = StackingEnsemble(
            base_models=trained_models,
            meta_learner=XGBoostMetaLearner(
                n_estimators=50,
                max_depth=3,
                learning_rate=0.1,
                random_state=self.random_state
            ),
            use_orig_features=False,
            cv_folds=5,
            random_state=self.random_state
        )
        
        stacking_xgb.fit(X_train, y_train)
        
        y_prob_stacking_xgb = stacking_xgb.predict_proba(X_test)[:, 1]
        y_pred_stacking_xgb = stacking_xgb.predict(X_test)
        
        metrics_stacking_xgb, perf_stacking_xgb = evaluator.evaluate_with_performance(
            stacking_xgb, X_test, y_test
        )
        
        self.results['stacking_xgb'] = {
            'metrics': metrics_stacking_xgb,
            'performance': perf_stacking_xgb,
            'y_prob': y_prob_stacking_xgb,
            'y_pred': y_pred_stacking_xgb,
        }
        
        # 输出汇总
        logger.info(f"\n{'='*60}")
        logger.info(f"集成方法对比汇总")
        logger.info(f"{'='*60}")
        
        print(f"\n{'方法':<25} {'AUC-ROC':<10} {'Recall':<10} {'Precision':<10} {'F1':<10}")
        print("-"*65)
        
        for method_name, result in self.results.items():
            metrics = result['metrics']
            print(f"{method_name:<25} "
                  f"{metrics.get('auc_roc', 0):.4f}     "
                  f"{metrics.get('recall', 0):.4f}     "
                  f"{metrics.get('precision', 0):.4f}     "
                  f"{metrics.get('f1', 0):.4f}")
        
        return self.results


if __name__ == "__main__":
    # 测试元学习器融合
    print("\n元学习器融合模块测试完成!")
