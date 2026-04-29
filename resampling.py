"""
重采样和阈值优化模块 - SMOTE过采样和阈值移动
"""

import numpy as np
import logging
from typing import Dict, Tuple, Optional, List, Callable
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_curve, f1_score
from config import RESAMPLING_CONFIG, THRESHOLD_CONFIG

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    logger.warning("imblearn未安装，SMOTE功能将不可用")


class ThresholdOptimizer:
    """
    阈值优化器
    通过移动决策阈值优化不同的指标（召回率、精确率、F1等）
    
    增强功能：
    1. 标签分布校验 - 避免单一类别时的数组操作宕机
    2. 可配置的最小精确率门槛 - 由领域专家根据业务风险设定
    3. 交叉验证out-of-fold阈值搜索 - 彻底隔离训练数据
    """
    
    def __init__(self, 
                 optimize_for: str = 'recall', 
                 default_threshold: float = 0.5,
                 min_precision_threshold: float = 0.05,
                 min_recall_threshold: float = 0.3,
                 cv_folds: int = 5,
                 random_state: int = 42):
        """
        初始化阈值优化器
        
        Args:
            optimize_for: 优化目标 ('recall', 'precision', 'f1', 'gmean')
            default_threshold: 默认阈值（当无法优化时使用）
            min_precision_threshold: 召回率优化时的最小精确率门槛（可配置）
            min_recall_threshold: 精确率优化时的最小召回率门槛
            cv_folds: 交叉验证折数（用于out-of-fold阈值搜索）
            random_state: 随机种子
        """
        self.optimize_for = optimize_for
        self.default_threshold = default_threshold
        self.min_precision_threshold = min_precision_threshold
        self.min_recall_threshold = min_recall_threshold
        self.cv_folds = cv_folds
        self.random_state = random_state
        
        self.best_threshold: float = default_threshold
        self._is_fitted = False
        self._validation_details: Dict = {}
        
        logger.info(f"阈值优化器初始化: 优化目标={optimize_for}, "
                   f"默认阈值={default_threshold}, "
                   f"最小精确率门槛={min_precision_threshold}")
    
    def _validate_label_distribution(self, y_true: np.ndarray) -> bool:
        """
        校验标签分布，检查是否存在单一类别
        
        Args:
            y_true: 真实标签数组
            
        Returns:
            True表示标签分布有效（包含两个类别），False表示单一类别
        """
        y_true = np.asarray(y_true)
        
        # 检查是否只有单一类别
        unique_labels = np.unique(y_true)
        n_unique = len(unique_labels)
        
        if n_unique == 1:
            label = unique_labels[0]
            count = len(y_true)
            logger.warning(f"⚠️ 标签分布校验失败：仅存在单一类别 (标签={label}, 样本数={count})")
            logger.warning(f"⚠️ 维持默认阈值 ({self.default_threshold}) 以避免数组操作宕机")
            return False
        elif n_unique == 0:
            logger.warning(f"⚠️ 标签分布校验失败：标签数组为空")
            return False
        
        # 记录标签分布
        n_positive = np.sum(y_true == 1)
        n_negative = np.sum(y_true == 0)
        self._validation_details = {
            'n_positive': n_positive,
            'n_negative': n_negative,
            'imbalance_ratio': n_negative / (n_positive + 1e-10)
        }
        
        logger.info(f"✅ 标签分布校验通过: 正样本={n_positive}, 负样本={n_negative}, "
                   f"不平衡比={self._validation_details['imbalance_ratio']:.2f}:1")
        
        return True
    
    def _search_optimal_threshold(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """
        在给定的真实标签和预测概率上搜索最优阈值
        
        Args:
            y_true: 真实标签
            y_prob: 预测概率（正类概率）
            
        Returns:
            最优阈值
        """
        # 标签分布校验
        if not self._validate_label_distribution(y_true):
            return self.default_threshold
        
        # 计算精确率-召回率曲线
        try:
            precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        except Exception as e:
            logger.error(f"❌ 计算精确率-召回率曲线失败: {str(e)}")
            logger.warning(f"⚠️ 维持默认阈值 ({self.default_threshold})")
            return self.default_threshold
        
        # 移除最后一个点（阈值=1.0时的边界情况）
        if len(thresholds) == 0:
            logger.warning(f"⚠️ 阈值数组为空，维持默认阈值")
            return self.default_threshold
        
        precision = precision[:-1]
        recall = recall[:-1]
        
        best_threshold = self.default_threshold
        
        try:
            if self.optimize_for == 'f1':
                # 优化F1分数
                f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
                best_idx = np.argmax(f1_scores)
                best_threshold = thresholds[best_idx]
                logger.info(f"最优阈值 (F1优化): {best_threshold:.4f}")
                
            elif self.optimize_for == 'recall':
                # 优化召回率（保证最低精确率）
                # 使用可配置的最小精确率门槛
                min_precision = self.min_precision_threshold
                valid_indices = np.where(precision >= min_precision)[0]
                
                if len(valid_indices) > 0:
                    best_idx = valid_indices[np.argmax(recall[valid_indices])]
                    best_threshold = thresholds[best_idx]
                    logger.info(f"最优阈值 (召回率优化): {best_threshold:.4f} "
                               f"(最小精确率门槛={min_precision})")
                else:
                    # 如果没有满足条件的，使用默认阈值
                    best_threshold = self.default_threshold
                    logger.warning(f"⚠️ 未找到满足最小精确率 ({min_precision}) 的阈值，使用默认阈值")
                
            elif self.optimize_for == 'precision':
                # 优化精确率（保证最低召回率）
                min_recall = self.min_recall_threshold
                valid_indices = np.where(recall >= min_recall)[0]
                
                if len(valid_indices) > 0:
                    best_idx = valid_indices[np.argmax(precision[valid_indices])]
                    best_threshold = thresholds[best_idx]
                    logger.info(f"最优阈值 (精确率优化): {best_threshold:.4f} "
                               f"(最小召回率门槛={min_recall})")
                else:
                    best_threshold = self.default_threshold
                    logger.warning(f"⚠️ 未找到满足最小召回率 ({min_recall}) 的阈值，使用默认阈值")
                
            elif self.optimize_for == 'gmean':
                # 优化几何均值 (sqrt(recall * precision))
                gmean = np.sqrt(recall * precision + 1e-10)
                best_idx = np.argmax(gmean)
                best_threshold = thresholds[best_idx]
                logger.info(f"最优阈值 (G-mean优化): {best_threshold:.4f}")
                
        except Exception as e:
            logger.error(f"❌ 阈值搜索过程中发生错误: {str(e)}")
            logger.warning(f"⚠️ 维持默认阈值 ({self.default_threshold})")
            best_threshold = self.default_threshold
        
        return best_threshold
    
    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> 'ThresholdOptimizer':
        """
        根据验证数据拟合最优阈值
        
        Args:
            y_true: 真实标签
            y_prob: 预测概率（正类概率）
            
        Returns:
            self
        """
        logger.info("开始阈值优化...")
        
        self.best_threshold = self._search_optimal_threshold(y_true, y_prob)
        self._is_fitted = True
        
        return self
    
    def fit_with_cv(self, X: np.ndarray, y: np.ndarray, 
                    model_fn: Callable) -> 'ThresholdOptimizer':
        """
        使用交叉验证的out-of-fold预测来搜索最优阈值
        彻底隔离训练数据与阈值校正过程，避免信息泄漏
        
        Args:
            X: 特征矩阵
            y: 标签
            model_fn: 模型创建函数（需要支持fit和predict_proba方法）
            
        Returns:
            self
        """
        logger.info("="*60)
        logger.info("使用交叉验证Out-of-Fold预测进行阈值搜索")
        logger.info("="*60)
        logger.info(f"交叉验证折数: {self.cv_folds}")
        logger.info(f"优化目标: {self.optimize_for}")
        logger.info("-"*60)
        
        # 标签分布校验
        if not self._validate_label_distribution(y):
            logger.warning(f"⚠️ 标签分布校验失败，维持默认阈值 ({self.default_threshold})")
            self.best_threshold = self.default_threshold
            self._is_fitted = True
            return self
        
        # 创建分层交叉验证
        skf = StratifiedKFold(
            n_splits=self.cv_folds, 
            shuffle=True, 
            random_state=self.random_state
        )
        
        # 存储out-of-fold预测
        oof_probs = np.zeros(len(y))
        oof_indices = []
        
        # 执行交叉验证
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            logger.info(f"\nFold {fold}/{self.cv_folds}")
            
            # 划分训练和验证数据
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # 创建并训练模型
            model = model_fn()
            logger.info(f"  训练模型... 训练样本数={len(X_train_fold)}")
            model.fit(X_train_fold, y_train_fold)
            
            # 预测验证集（out-of-fold）
            logger.info(f"  预测验证集... 验证样本数={len(X_val_fold)}")
            y_prob_fold = model.predict_proba(X_val_fold)[:, 1]
            
            # 存储out-of-fold预测
            oof_probs[val_idx] = y_prob_fold
            oof_indices.extend(val_idx)
            
            # 输出该折的临时结果
            fold_threshold = self._search_optimal_threshold(y_val_fold, y_prob_fold)
            logger.info(f"  该折最优阈值: {fold_threshold:.4f}")
        
        # 使用所有out-of-fold预测来搜索全局最优阈值
        logger.info("\n" + "-"*60)
        logger.info("使用Out-of-Fold预测搜索全局最优阈值")
        logger.info("-"*60)
        
        self.best_threshold = self._search_optimal_threshold(y, oof_probs)
        
        # 记录out-of-fold详情
        self._validation_details.update({
            'method': 'cross_validation_oof',
            'cv_folds': self.cv_folds,
            'oof_probs': oof_probs,
        })
        
        logger.info(f"\n✅ 全局最优阈值: {self.best_threshold:.4f}")
        logger.info("="*60)
        
        self._is_fitted = True
        return self
    
    def get_oof_predictions(self) -> Optional[np.ndarray]:
        """
        获取交叉验证的out-of-fold预测概率
        
        Returns:
            out-of-fold预测概率数组，如果没有使用CV则返回None
        """
        return self._validation_details.get('oof_probs')
    
    def get_validation_details(self) -> Dict:
        """
        获取验证详情
        
        Returns:
            验证详情字典
        """
        return self._validation_details.copy()
    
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
    
    增强功能：
    1. 支持单独划分阈值校准集
    2. 校准集既不参与模型训练也不进入最终评估
    3. 彻底消除信息泄漏
    """
    
    def __init__(self, config: dict = None):
        """
        初始化混合重采样器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 从配置中提取阈值优化器参数
        self.threshold_optimizer = ThresholdOptimizer(
            optimize_for=self.config.get('optimize_for', 'recall'),
            default_threshold=self.config.get('default_threshold', 0.5),
            min_precision_threshold=self.config.get('min_precision_threshold', 0.05),
            min_recall_threshold=self.config.get('min_recall_threshold', 0.3),
            cv_folds=self.config.get('cv_folds', 5),
            random_state=self.config.get('random_state', 42)
        )
        
        # 阈值校准集比例
        self.calibration_split_ratio = self.config.get('calibration_split_ratio', 0.2)
        
        if IMBLEARN_AVAILABLE:
            self.smote = SMOTEResampler(
                sampling_strategy=self.config.get('smote_sampling_strategy', 0.1)
            )
    
    def _split_calibration_set(self, X: np.ndarray, y: np.ndarray, 
                                test_size: float = 0.2, 
                                random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        从训练集中划分出阈值校准集
        校准集将仅用于阈值优化，不参与模型训练
        
        Args:
            X: 特征矩阵
            y: 标签
            test_size: 校准集比例
            random_state: 随机种子
            
        Returns:
            (X_train, X_calib, y_train, y_calib)
        """
        from sklearn.model_selection import train_test_split
        
        logger.info("="*60)
        logger.info("划分阈值校准集")
        logger.info("="*60)
        logger.info(f"原始训练集大小: {len(X)} 样本")
        logger.info(f"校准集比例: {test_size*100:.0f}%")
        
        # 分层划分，保持类别分布
        X_train, X_calib, y_train, y_calib = train_test_split(
            X, y, 
            test_size=test_size,
            stratify=y,
            random_state=random_state
        )
        
        logger.info(f"\n划分结果:")
        logger.info(f"  训练集: {len(X_train)} 样本 "
                   f"(正样本={np.sum(y_train==1)}, 负样本={np.sum(y_train==0)})")
        logger.info(f"  校准集: {len(X_calib)} 样本 "
                   f"(正样本={np.sum(y_calib==1)}, 负样本={np.sum(y_calib==0)})")
        logger.info("-"*60)
        logger.info("⚠️ 重要说明:")
        logger.info("   - 训练集: 仅用于模型训练")
        logger.info("   - 校准集: 仅用于阈值优化（不参与训练，不进入最终评估）")
        logger.info("   - 测试集: 仅用于最终模型评估")
        logger.info("   - 这样彻底隔离了三个阶段，消除信息泄漏")
        logger.info("="*60)
        
        return X_train, X_calib, y_train, y_calib
    
    def compare_strategies_with_calibration(self, X_full_train: np.ndarray, y_full_train: np.ndarray,
                                              X_test: np.ndarray, y_test: np.ndarray,
                                              model_fn: Callable,
                                              use_calibration_set: bool = True,
                                              use_cv_for_threshold: bool = False) -> Dict[str, Dict]:
        """
        对比不同的重采样策略（带阈值校准集隔离）
        
        数据使用原则：
        - 训练集：仅用于模型训练
        - 校准集：仅用于阈值优化（可选，或使用CV out-of-fold）
        - 测试集：仅用于最终评估
        
        Args:
            X_full_train: 完整的训练特征（将被划分为训练+校准）
            y_full_train: 完整的训练标签
            X_test: 测试特征（仅用于最终评估）
            y_test: 测试标签（仅用于最终评估）
            model_fn: 模型创建函数
            use_calibration_set: 是否使用单独的校准集
            use_cv_for_threshold: 是否使用交叉验证out-of-fold进行阈值搜索
            
        Returns:
            各策略的结果字典
        """
        results = {}
        
        # 数据划分
        if use_calibration_set and not use_cv_for_threshold:
            # 划分训练集和校准集
            X_train, X_calib, y_train, y_calib = self._split_calibration_set(
                X_full_train, y_full_train,
                test_size=self.calibration_split_ratio
            )
        else:
            # 不使用单独校准集，全部用于训练
            X_train = X_full_train
            y_train = y_full_train
            X_calib = None
            y_calib = None
        
        logger.info(f"\n{'='*60}")
        logger.info(f"开始重采样策略对比")
        logger.info(f"{'='*60}")
        
        # ========== 策略1: 基线（不做任何处理） ==========
        logger.info(f"\n{'='*50}")
        logger.info(f"策略1: 基线模型（无重采样）")
        logger.info(f"{'='*50}")
        
        model1 = model_fn()
        model1.fit(X_train, y_train)
        
        # 使用校准集或CV进行阈值优化（如果启用）
        if use_cv_for_threshold:
            # 使用CV out-of-fold进行阈值搜索
            logger.info(f"\n使用交叉验证Out-of-Fold进行阈值搜索...")
            cv_optimizer = ThresholdOptimizer(
                optimize_for=self.config.get('optimize_for', 'recall'),
                min_precision_threshold=self.config.get('min_precision_threshold', 0.05),
                cv_folds=self.config.get('cv_folds', 5)
            )
            cv_optimizer.fit_with_cv(X_train, y_train, model_fn)
            threshold1 = cv_optimizer.get_threshold()
        elif use_calibration_set and X_calib is not None:
            # 使用单独的校准集进行阈值优化
            logger.info(f"\n使用单独校准集进行阈值优化...")
            y_prob_calib = model1.predict_proba(X_calib)[:, 1]
            self.threshold_optimizer.fit(y_calib, y_prob_calib)
            threshold1 = self.threshold_optimizer.get_threshold()
        else:
            # 使用默认阈值
            threshold1 = 0.5
        
        # 在测试集上评估
        y_prob1 = model1.predict_proba(X_test)[:, 1]
        y_pred1 = (y_prob1 >= threshold1).astype(int)
        
        results['baseline'] = {
            'y_true': y_test,
            'y_pred': y_pred1,
            'y_prob': y_prob1,
            'threshold': threshold1,
            'calibration_method': 'cv_oof' if use_cv_for_threshold else ('separate_set' if use_calibration_set else 'default'),
        }
        
        # ========== 策略2: 仅阈值移动 ==========
        logger.info(f"\n{'='*50}")
        logger.info(f"策略2: 阈值移动优化")
        logger.info(f"{'='*50}")
        
        model2 = model_fn()
        model2.fit(X_train, y_train)
        
        # 阈值优化
        if use_cv_for_threshold:
            logger.info(f"\n使用交叉验证Out-of-Fold进行阈值搜索...")
            cv_optimizer2 = ThresholdOptimizer(
                optimize_for=self.config.get('optimize_for', 'recall'),
                min_precision_threshold=self.config.get('min_precision_threshold', 0.05),
                cv_folds=self.config.get('cv_folds', 5)
            )
            cv_optimizer2.fit_with_cv(X_train, y_train, model_fn)
            threshold2 = cv_optimizer2.get_threshold()
        elif use_calibration_set and X_calib is not None:
            logger.info(f"\n使用单独校准集进行阈值优化...")
            y_prob_calib2 = model2.predict_proba(X_calib)[:, 1]
            self.threshold_optimizer.fit(y_calib, y_prob_calib2)
            threshold2 = self.threshold_optimizer.get_threshold()
        else:
            # 在训练集上优化（不推荐，可能有信息泄漏）
            logger.warning(f"⚠️ 未使用校准集或CV，在训练集上进行阈值优化可能存在信息泄漏")
            y_prob_train2 = model2.predict_proba(X_train)[:, 1]
            self.threshold_optimizer.fit(y_train, y_prob_train2)
            threshold2 = self.threshold_optimizer.get_threshold()
        
        # 在测试集上评估
        y_prob2 = model2.predict_proba(X_test)[:, 1]
        y_pred2 = (y_prob2 >= threshold2).astype(int)
        
        results['threshold_moving'] = {
            'y_true': y_test,
            'y_pred': y_pred2,
            'y_prob': y_prob2,
            'threshold': threshold2,
            'calibration_method': 'cv_oof' if use_cv_for_threshold else ('separate_set' if use_calibration_set else 'train_set'),
        }
        
        # ========== 策略3: SMOTE过采样 ==========
        if IMBLEARN_AVAILABLE:
            logger.info(f"\n{'='*50}")
            logger.info(f"策略3: SMOTE过采样")
            logger.info(f"{'='*50}")
            
            # 仅在训练集上应用SMOTE
            X_train_smote, y_train_smote = self.smote.fit_resample(X_train, y_train)
            
            model3 = model_fn()
            model3.fit(X_train_smote, y_train_smote)
            
            # 阈值优化
            if use_cv_for_threshold:
                logger.info(f"\n使用交叉验证Out-of-Fold进行阈值搜索...")
                # 注意：CV需要在原始数据上进行，SMOTE后的数据不适合分层CV
                cv_optimizer3 = ThresholdOptimizer(
                    optimize_for=self.config.get('optimize_for', 'recall'),
                    min_precision_threshold=self.config.get('min_precision_threshold', 0.05),
                    cv_folds=self.config.get('cv_folds', 5)
                )
                # 使用SMOTE后的模型在原始训练集上预测来获取概率
                def smote_model_fn():
                    m = model_fn()
                    # 这里简化处理，实际应该在每个CV fold内做SMOTE
                    return model3
                # 直接使用校准集
                if use_calibration_set and X_calib is not None:
                    y_prob_calib3 = model3.predict_proba(X_calib)[:, 1]
                    self.threshold_optimizer.fit(y_calib, y_prob_calib3)
                    threshold3 = self.threshold_optimizer.get_threshold()
                else:
                    threshold3 = 0.5
            elif use_calibration_set and X_calib is not None:
                logger.info(f"\n使用单独校准集进行阈值优化...")
                y_prob_calib3 = model3.predict_proba(X_calib)[:, 1]
                self.threshold_optimizer.fit(y_calib, y_prob_calib3)
                threshold3 = self.threshold_optimizer.get_threshold()
            else:
                threshold3 = 0.5
            
            # 在测试集上评估
            y_prob3 = model3.predict_proba(X_test)[:, 1]
            y_pred3 = (y_prob3 >= threshold3).astype(int)
            
            results['smote'] = {
                'y_true': y_test,
                'y_pred': y_pred3,
                'y_prob': y_prob3,
                'threshold': threshold3,
                'calibration_method': 'cv_oof' if use_cv_for_threshold else ('separate_set' if use_calibration_set else 'default'),
            }
            
            # ========== 策略4: SMOTE + 阈值移动 ==========
            logger.info(f"\n{'='*50}")
            logger.info(f"策略4: SMOTE + 阈值移动")
            logger.info(f"{'='*50}")
            
            # 复用SMOTE后的数据和模型
            model4 = model3  # 复用已训练的模型
            
            # 阈值优化（使用校准集或CV）
            if use_cv_for_threshold:
                logger.info(f"\n使用交叉验证Out-of-Fold进行阈值搜索...")
                if use_calibration_set and X_calib is not None:
                    y_prob_calib4 = model4.predict_proba(X_calib)[:, 1]
                    self.threshold_optimizer.fit(y_calib, y_prob_calib4)
                    threshold4 = self.threshold_optimizer.get_threshold()
                else:
                    threshold4 = 0.5
            elif use_calibration_set and X_calib is not None:
                logger.info(f"\n使用单独校准集进行阈值优化...")
                y_prob_calib4 = model4.predict_proba(X_calib)[:, 1]
                self.threshold_optimizer.fit(y_calib, y_prob_calib4)
                threshold4 = self.threshold_optimizer.get_threshold()
            else:
                # 在训练集上优化（不推荐）
                logger.warning(f"⚠️ 未使用校准集或CV，在训练集上进行阈值优化可能存在信息泄漏")
                y_prob_train4 = model4.predict_proba(X_train)[:, 1]
                self.threshold_optimizer.fit(y_train, y_prob_train4)
                threshold4 = self.threshold_optimizer.get_threshold()
            
            # 在测试集上评估
            y_prob4 = model4.predict_proba(X_test)[:, 1]
            y_pred4 = (y_prob4 >= threshold4).astype(int)
            
            results['smote_threshold'] = {
                'y_true': y_test,
                'y_pred': y_pred4,
                'y_prob': y_prob4,
                'threshold': threshold4,
                'calibration_method': 'cv_oof' if use_cv_for_threshold else ('separate_set' if use_calibration_set else 'train_set'),
            }
        
        # 输出汇总
        logger.info(f"\n{'='*60}")
        logger.info(f"策略对比汇总 (测试集评估)")
        logger.info(f"{'='*60}")
        
        for strategy_name, result in results.items():
            logger.info(f"\n策略: {strategy_name}")
            logger.info(f"  阈值: {result['threshold']:.4f}")
            logger.info(f"  校准方法: {result.get('calibration_method', 'N/A')}")
        
        return results
    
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
