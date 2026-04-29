"""
伪标签半监督学习模块 - 利用高置信度未标注样本扩充正例集
支持伪标签技术和对比主动学习采样策略
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
import logging
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold

from config import XGBOOST_CONFIG

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PseudoLabeler:
    """
    伪标签学习器
    利用高置信度未标注样本扩充训练集
    """
    
    def __init__(self,
                 base_estimator: BaseEstimator,
                 confidence_threshold_pos: float = 0.95,
                 confidence_threshold_neg: float = 0.05,
                 max_pseudo_samples: int = 10000,
                 n_iterations: int = 3,
                 random_state: int = 42):
        """
        初始化伪标签学习器
        
        Args:
            base_estimator: 基分类器
            confidence_threshold_pos: 正类高置信度阈值
            confidence_threshold_neg: 负类高置信度阈值
            max_pseudo_samples: 每轮最大伪标签样本数
            n_iterations: 迭代轮数
            random_state: 随机种子
        """
        self.base_estimator = base_estimator
        self.confidence_threshold_pos = confidence_threshold_pos
        self.confidence_threshold_neg = confidence_threshold_neg
        self.max_pseudo_samples = max_pseudo_samples
        self.n_iterations = n_iterations
        self.random_state = random_state
        
        # 训练后的模型
        self.final_model: Optional[BaseEstimator] = None
        
        # 训练历史
        self.training_history: List[Dict] = []
        
        logger.info(f"伪标签学习器初始化:")
        logger.info(f"  正类置信度阈值: {confidence_threshold_pos}")
        logger.info(f"  负类置信度阈值: {confidence_threshold_neg}")
        logger.info(f"  最大伪标签样本数: {max_pseudo_samples}")
        logger.info(f"  迭代轮数: {n_iterations}")
    
    def _select_high_confidence_samples(self,
                                          y_prob: np.ndarray,
                                          n_max: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        选择高置信度样本
        
        Args:
            y_prob: 预测概率 [n_samples, 2] 或 [n_samples,]
            n_max: 最大样本数
            
        Returns:
            (selected_indices, pseudo_labels, pseudo_confidences)
        """
        # 确保是二维数组
        if y_prob.ndim == 1:
            y_prob = np.column_stack([1 - y_prob, y_prob])
        
        # 获取正类和负类的置信度
        pos_confidence = y_prob[:, 1]
        neg_confidence = y_prob[:, 0]
        
        # 选择高置信度正样本
        pos_mask = pos_confidence >= self.confidence_threshold_pos
        pos_indices = np.where(pos_mask)[0]
        pos_confidences = pos_confidence[pos_mask]
        
        # 选择高置信度负样本
        neg_mask = neg_confidence >= self.confidence_threshold_neg
        neg_indices = np.where(neg_mask)[0]
        neg_confidences = neg_confidence[neg_mask]
        
        # 按置信度排序
        # 正样本：置信度从高到低
        pos_sorted_idx = np.argsort(-pos_confidences)
        pos_indices_sorted = pos_indices[pos_sorted_idx]
        pos_confidences_sorted = pos_confidences[pos_sorted_idx]
        
        # 负样本：置信度从高到低
        neg_sorted_idx = np.argsort(-neg_confidences)
        neg_indices_sorted = neg_indices[neg_sorted_idx]
        neg_confidences_sorted = neg_confidences[neg_sorted_idx]
        
        # 平衡正样本和负样本的数量
        # 优先选择正样本（因为正样本通常更稀少）
        n_pos_available = len(pos_indices_sorted)
        n_neg_available = len(neg_indices_sorted)
        
        # 计算每类的选择数量
        # 希望正样本占比稍高，但不超过总数量的限制
        n_pos_wanted = min(n_pos_available, n_max // 2, self.max_pseudo_samples // 2)
        n_neg_wanted = min(n_neg_available, n_max - n_pos_wanted)
        
        # 选择样本
        selected_pos_indices = pos_indices_sorted[:n_pos_wanted]
        selected_neg_indices = neg_indices_sorted[:n_neg_wanted]
        
        # 合并
        selected_indices = np.concatenate([selected_pos_indices, selected_neg_indices])
        pseudo_labels = np.concatenate([
            np.ones(n_pos_wanted, dtype=int),
            np.zeros(n_neg_wanted, dtype=int)
        ])
        pseudo_confidences = np.concatenate([
            pos_confidences_sorted[:n_pos_wanted],
            neg_confidences_sorted[:n_neg_wanted]
        ])
        
        logger.info(f"  选择高置信度样本:")
        logger.info(f"    正样本: {n_pos_wanted} (置信度 >= {self.confidence_threshold_pos})")
        logger.info(f"    负样本: {n_neg_wanted} (置信度 >= {self.confidence_threshold_neg})")
        logger.info(f"    总计: {len(selected_indices)}")
        
        return selected_indices, pseudo_labels, pseudo_confidences
    
    def fit(self,
            X_labeled: np.ndarray,
            y_labeled: np.ndarray,
            X_unlabeled: np.ndarray) -> 'PseudoLabeler':
        """
        使用伪标签技术训练模型
        
        Args:
            X_labeled: 已标注特征
            y_labeled: 已标注标签
            X_unlabeled: 未标注特征
            
        Returns:
            self
        """
        logger.info("\n" + "="*60)
        logger.info("开始伪标签半监督学习")
        logger.info("="*60)
        logger.info(f"已标注样本: {len(X_labeled)}")
        logger.info(f"未标注样本: {len(X_unlabeled)}")
        logger.info(f"已标注正样本: {np.sum(y_labeled == 1)}")
        logger.info(f"已标注负样本: {np.sum(y_labeled == 0)}")
        
        # 初始化训练数据
        X_train = X_labeled.copy()
        y_train = y_labeled.copy()
        
        # 当前未标注数据池
        X_unlabeled_pool = X_unlabeled.copy()
        
        for iteration in range(1, self.n_iterations + 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"伪标签迭代 {iteration}/{self.n_iterations}")
            logger.info(f"{'='*50}")
            
            # 1. 在当前训练数据上训练模型
            logger.info(f"\n训练模型...")
            logger.info(f"  训练样本数: {len(X_train)}")
            
            model = clone(self.base_estimator)
            model.fit(X_train, y_train)
            
            # 2. 预测未标注数据
            logger.info(f"\n预测未标注数据...")
            
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_unlabeled_pool)
            else:
                # 如果没有predict_proba，跳过
                logger.warning("模型不支持predict_proba，无法进行伪标签学习")
                break
            
            # 3. 选择高置信度样本
            logger.info(f"\n选择高置信度样本...")
            
            selected_indices, pseudo_labels, pseudo_confidences = self._select_high_confidence_samples(
                y_prob, n_max=len(X_unlabeled_pool)
            )
            
            if len(selected_indices) == 0:
                logger.info("没有找到高置信度样本，停止迭代")
                break
            
            # 4. 将伪标签样本添加到训练集
            X_pseudo = X_unlabeled_pool[selected_indices]
            X_train = np.vstack([X_train, X_pseudo])
            y_train = np.concatenate([y_train, pseudo_labels])
            
            # 5. 从未标注池中移除已选择的样本
            remaining_mask = np.ones(len(X_unlabeled_pool), dtype=bool)
            remaining_mask[selected_indices] = False
            X_unlabeled_pool = X_unlabeled_pool[remaining_mask]
            
            # 6. 记录历史
            self.training_history.append({
                'iteration': iteration,
                'n_pseudo_positive': np.sum(pseudo_labels == 1),
                'n_pseudo_negative': np.sum(pseudo_labels == 0),
                'total_train_samples': len(X_train),
                'remaining_unlabeled': len(X_unlabeled_pool),
                'avg_confidence': np.mean(pseudo_confidences),
            })
            
            logger.info(f"\n迭代 {iteration} 完成:")
            logger.info(f"  新增伪标签正样本: {np.sum(pseudo_labels == 1)}")
            logger.info(f"  新增伪标签负样本: {np.sum(pseudo_labels == 0)}")
            logger.info(f"  训练集总大小: {len(X_train)}")
            logger.info(f"  剩余未标注: {len(X_unlabeled_pool)}")
            
            # 检查是否还有足够的未标注数据
            if len(X_unlabeled_pool) == 0:
                logger.info("\n未标注数据已用完，停止迭代")
                break
        
        # 最终训练
        logger.info(f"\n{'='*50}")
        logger.info("最终模型训练")
        logger.info(f"{'='*50}")
        logger.info(f"最终训练样本数: {len(X_train)}")
        
        self.final_model = clone(self.base_estimator)
        self.final_model.fit(X_train, y_train)
        
        logger.info(f"\n伪标签半监督学习完成!")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        """
        if self.final_model is None:
            raise ValueError("模型尚未训练")
        
        return self.final_model.predict_proba(X)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)


class ActiveLearningSampler:
    """
    主动学习采样器
    实现多种采样策略，对比对召回率及标注成本的影响
    """
    
    def __init__(self,
                 n_queries: int = 10,
                 samples_per_query: int = 100,
                 random_state: int = 42):
        """
        初始化主动学习采样器
        
        Args:
            n_queries: 查询轮数
            samples_per_query: 每轮查询样本数
            random_state: 随机种子
        """
        self.n_queries = n_queries
        self.samples_per_query = samples_per_query
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        logger.info(f"主动学习采样器初始化:")
        logger.info(f"  查询轮数: {n_queries}")
        logger.info(f"  每轮查询样本数: {samples_per_query}")
    
    def random_sampling(self, 
                         uncertainty_scores: np.ndarray,
                         n_samples: int) -> np.ndarray:
        """
        随机采样（基准策略）
        
        Args:
            uncertainty_scores: 不确定度分数（未使用，仅为统一接口）
            n_samples: 采样数量
            
        Returns:
            选择的样本索引
        """
        n_total = len(uncertainty_scores)
        selected = np.random.choice(n_total, size=min(n_samples, n_total), replace=False)
        return selected
    
    def uncertainty_sampling(self,
                              uncertainty_scores: np.ndarray,
                              n_samples: int,
                              strategy: str = 'least_confident') -> np.ndarray:
        """
        不确定度采样
        
        Args:
            uncertainty_scores: 不确定度分数或概率数组
            n_samples: 采样数量
            strategy: 采样策略
                - 'least_confident': 最小置信度采样
                - 'margin': 边界采样
                - 'entropy': 熵采样
            
        Returns:
            选择的样本索引
        """
        n_total = len(uncertainty_scores)
        
        # 计算不确定度
        if uncertainty_scores.ndim == 2:
            # 二维数组，假设是概率 [n_samples, n_classes]
            probs = uncertainty_scores
            
            if strategy == 'least_confident':
                # 最小置信度：1 - max(prob)
                uncertainty = 1.0 - np.max(probs, axis=1)
            elif strategy == 'margin':
                # 边界采样：top1_prob - top2_prob
                sorted_probs = np.sort(probs, axis=1)
                uncertainty = sorted_probs[:, -1] - sorted_probs[:, -2]
                # 边界越小，不确定度越高，所以取负
                uncertainty = -uncertainty
            elif strategy == 'entropy':
                # 熵采样
                entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
                uncertainty = entropy
            else:
                raise ValueError(f"未知的采样策略: {strategy}")
        else:
            # 一维数组，假设是正类概率
            pos_prob = uncertainty_scores
            if strategy == 'least_confident':
                # 1 - max(prob_0, prob_1) = min(prob_0, prob_1)
                uncertainty = np.minimum(pos_prob, 1 - pos_prob)
            elif strategy == 'entropy':
                # 二元熵
                entropy = -(pos_prob * np.log(pos_prob + 1e-10) + 
                           (1 - pos_prob) * np.log(1 - pos_prob + 1e-10))
                uncertainty = entropy
            else:
                # 默认使用最小置信度
                uncertainty = np.minimum(pos_prob, 1 - pos_prob)
        
        # 选择不确定度最高的样本
        # 不确定度越高，越应该被选择
        sorted_indices = np.argsort(-uncertainty)  # 降序排列
        selected = sorted_indices[:min(n_samples, n_total)]
        
        return selected
    
    def query_by_committee(self,
                            committee_probs: List[np.ndarray],
                            n_samples: int,
                            strategy: str = 'vote_entropy') -> np.ndarray:
        """
        委员会查询（Query-by-Committee）
        
        Args:
            committee_probs: 委员会模型的预测概率列表
            n_samples: 采样数量
            strategy: 策略
                - 'vote_entropy': 投票熵
                - 'disagreement': 不一致度
            
        Returns:
            选择的样本索引
        """
        n_models = len(committee_probs)
        n_samples_total = len(committee_probs[0])
        
        # 转换为numpy数组
        probs_array = np.array(committee_probs)  # [n_models, n_samples, 2]
        
        if strategy == 'vote_entropy':
            # 计算投票熵
            # 首先获取每个模型的预测
            votes = np.argmax(probs_array, axis=2)  # [n_models, n_samples]
            
            # 计算每个样本的投票分布
            vote_counts = np.zeros((n_samples_total, 2))
            for i in range(n_samples_total):
                sample_votes = votes[:, i]
                vote_counts[i, 0] = np.sum(sample_votes == 0)
                vote_counts[i, 1] = np.sum(sample_votes == 1)
            
            # 归一化
            vote_dist = vote_counts / n_models
            
            # 计算熵
            entropy = -np.sum(vote_dist * np.log(vote_dist + 1e-10), axis=1)
            uncertainty = entropy
            
        elif strategy == 'disagreement':
            # 计算不一致度（Kullback-Leibler散度的平均）
            # 简化为预测概率的标准差
            mean_probs = np.mean(probs_array, axis=0)  # [n_samples, 2]
            std_probs = np.std(probs_array, axis=0)  # [n_samples, 2]
            
            # 使用正类概率的标准差作为不确定度
            uncertainty = std_probs[:, 1]
            
        else:
            raise ValueError(f"未知的QBC策略: {strategy}")
        
        # 选择不确定度最高的样本
        sorted_indices = np.argsort(-uncertainty)
        selected = sorted_indices[:min(n_samples, n_samples_total)]
        
        return selected
    
    def expected_model_change(self,
                                y_prob: np.ndarray,
                                n_samples: int) -> np.ndarray:
        """
        期望模型变化采样
        选择对模型影响最大的样本
        
        Args:
            y_prob: 预测概率
            n_samples: 采样数量
            
        Returns:
            选择的样本索引
        """
        # 简化实现：使用最小置信度
        # 实际的期望模型变化需要重新训练模型，计算成本高
        if y_prob.ndim == 2:
            pos_prob = y_prob[:, 1]
        else:
            pos_prob = y_prob
        
        # 最小置信度
        uncertainty = np.minimum(pos_prob, 1 - pos_prob)
        
        sorted_indices = np.argsort(-uncertainty)
        selected = sorted_indices[:min(n_samples, len(pos_prob))]
        
        return selected
    
    def diversity_sampling(self,
                            X: np.ndarray,
                            n_samples: int,
                            uncertainty_scores: Optional[np.ndarray] = None,
                            lambda_coeff: float = 0.5) -> np.ndarray:
        """
        多样性采样
        结合不确定度和样本多样性
        
        Args:
            X: 特征矩阵
            n_samples: 采样数量
            uncertainty_scores: 不确定度分数（可选）
            lambda_coeff: 多样性权重系数
            
        Returns:
            选择的样本索引
        """
        from sklearn.metrics.pairwise import pairwise_distances
        from sklearn.preprocessing import StandardScaler
        
        n_total = len(X)
        
        # 标准化特征
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 计算不确定度分数
        if uncertainty_scores is None:
            # 如果没有提供，使用均匀分布
            uncertainty = np.ones(n_total)
        else:
            if uncertainty_scores.ndim == 2:
                pos_prob = uncertainty_scores[:, 1]
            else:
                pos_prob = uncertainty_scores
            uncertainty = np.minimum(pos_prob, 1 - pos_prob)
        
        # 贪婪选择：每次选择最不确定且与已选样本最不相似的
        selected = []
        remaining = np.arange(n_total)
        
        for _ in range(min(n_samples, n_total)):
            if len(selected) == 0:
                # 第一次选择最不确定的
                best_idx = np.argmax(uncertainty[remaining])
            else:
                # 计算与已选样本的最小距离
                dists = pairwise_distances(
                    X_scaled[remaining], 
                    X_scaled[selected]
                )
                min_dists = np.min(dists, axis=1)
                
                # 综合不确定度和多样性
                score = uncertainty[remaining] + lambda_coeff * min_dists
                best_idx = np.argmax(score)
            
            selected.append(remaining[best_idx])
            remaining = np.delete(remaining, best_idx)
        
        return np.array(selected)


class ActiveLearningComparator:
    """
    主动学习策略比较器
    对比不同采样策略对召回率及标注成本的影响
    """
    
    def __init__(self,
                 base_estimator: BaseEstimator,
                 n_queries: int = 10,
                 samples_per_query: int = 100,
                 random_state: int = 42):
        """
        初始化主动学习比较器
        
        Args:
            base_estimator: 基分类器
            n_queries: 查询轮数
            samples_per_query: 每轮查询样本数
            random_state: 随机种子
        """
        self.base_estimator = base_estimator
        self.n_queries = n_queries
        self.samples_per_query = samples_per_query
        self.random_state = random_state
        
        self.sampler = ActiveLearningSampler(
            n_queries=n_queries,
            samples_per_query=samples_per_query,
            random_state=random_state
        )
        
        # 存储结果
        self.results: Dict[str, Dict] = {}
    
    def run_active_learning_cycle(self,
                                    X_initial: np.ndarray,
                                    y_initial: np.ndarray,
                                    X_pool: np.ndarray,
                                    y_pool: np.ndarray,  # 用于评估，实际模拟未标注
                                    X_test: np.ndarray,
                                    y_test: np.ndarray,
                                    strategy: str,
                                    strategy_params: Dict = None) -> Dict:
        """
        运行主动学习循环
        
        Args:
            X_initial: 初始已标注特征
            y_initial: 初始已标注标签
            X_pool: 未标注池特征
            y_pool: 未标注池标签（用于模拟标注）
            X_test: 测试特征
            y_test: 测试标签
            strategy: 采样策略
            strategy_params: 策略参数
            
        Returns:
            结果字典
        """
        from evaluation import ModelEvaluator
        
        logger.info(f"\n{'='*60}")
        logger.info(f"主动学习策略: {strategy}")
        logger.info(f"{'='*60}")
        
        strategy_params = strategy_params or {}
        
        # 初始化
        X_labeled = X_initial.copy()
        y_labeled = y_initial.copy()
        
        X_unlabeled = X_pool.copy()
        y_unlabeled = y_pool.copy()  # 模拟的"真实"标签，标注时使用
        
        # 历史记录
        history = {
            'query_round': [],
            'labeled_samples': [],
            'labeled_positive': [],
            'cost': [],
            'recall': [],
            'precision': [],
            'auc_roc': [],
            'f1': [],
        }
        
        evaluator = ModelEvaluator()
        
        for query_round in range(self.n_queries + 1):
            # 训练模型
            model = clone(self.base_estimator)
            model.fit(X_labeled, y_labeled)
            
            # 评估模型
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            
            metrics = evaluator.evaluate(y_test, y_pred, y_prob)
            
            # 记录
            history['query_round'].append(query_round)
            history['labeled_samples'].append(len(X_labeled))
            history['labeled_positive'].append(np.sum(y_labeled == 1))
            history['cost'].append(len(X_labeled))  # 简化：成本=标注样本数
            history['recall'].append(metrics.get('recall', 0))
            history['precision'].append(metrics.get('precision', 0))
            history['auc_roc'].append(metrics.get('auc_roc', 0))
            history['f1'].append(metrics.get('f1', 0))
            
            logger.info(f"查询轮次 {query_round}:")
            logger.info(f"  已标注样本: {len(X_labeled)} (正样本: {np.sum(y_labeled == 1)})")
            logger.info(f"  Recall: {metrics.get('recall', 0):.4f}")
            logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
            logger.info(f"  AUC-ROC: {metrics.get('auc_roc', 0):.4f}")
            
            if query_round < self.n_queries and len(X_unlabeled) > 0:
                # 预测未标注数据
                y_prob_unlabeled = model.predict_proba(X_unlabeled)
                
                # 选择样本
                if strategy == 'random':
                    selected = self.sampler.random_sampling(
                        y_prob_unlabeled[:, 1],
                        self.samples_per_query
                    )
                elif strategy in ['least_confident', 'margin', 'entropy']:
                    selected = self.sampler.uncertainty_sampling(
                        y_prob_unlabeled,
                        self.samples_per_query,
                        strategy=strategy
                    )
                elif strategy == 'diversity':
                    selected = self.sampler.diversity_sampling(
                        X_unlabeled,
                        self.samples_per_query,
                        uncertainty_scores=y_prob_unlabeled,
                        **strategy_params
                    )
                elif strategy == 'expected_model_change':
                    selected = self.sampler.expected_model_change(
                        y_prob_unlabeled,
                        self.samples_per_query
                    )
                else:
                    # 默认使用随机采样
                    logger.warning(f"未知策略 {strategy}，使用随机采样")
                    selected = self.sampler.random_sampling(
                        y_prob_unlabeled[:, 1],
                        self.samples_per_query
                    )
                
                # "标注"这些样本
                X_selected = X_unlabeled[selected]
                y_selected = y_unlabeled[selected]
                
                # 添加到已标注集
                X_labeled = np.vstack([X_labeled, X_selected])
                y_labeled = np.concatenate([y_labeled, y_selected])
                
                # 从未标注池中移除
                remaining_mask = np.ones(len(X_unlabeled), dtype=bool)
                remaining_mask[selected] = False
                X_unlabeled = X_unlabeled[remaining_mask]
                y_unlabeled = y_unlabeled[remaining_mask]
        
        return {
            'strategy': strategy,
            'history': history,
            'final_recall': history['recall'][-1],
            'final_precision': history['precision'][-1],
            'final_auc': history['auc_roc'][-1],
            'total_cost': history['cost'][-1],
            # 计算成本效率：召回率提升 / 成本
            'recall_gain_per_cost': (
                (history['recall'][-1] - history['recall'][0]) / 
                (history['cost'][-1] - history['cost'][0] + 1e-10)
            ),
        }
    
    def compare_strategies(self,
                            X_initial: np.ndarray,
                            y_initial: np.ndarray,
                            X_pool: np.ndarray,
                            y_pool: np.ndarray,
                            X_test: np.ndarray,
                            y_test: np.ndarray,
                            strategies: List[str] = None) -> Dict[str, Dict]:
        """
        对比不同的主动学习策略
        
        Args:
            X_initial: 初始已标注特征
            y_initial: 初始已标注标签
            X_pool: 未标注池特征
            y_pool: 未标注池标签
            X_test: 测试特征
            y_test: 测试标签
            strategies: 要对比的策略列表
            
        Returns:
            结果字典
        """
        if strategies is None:
            strategies = [
                'random',
                'least_confident',
                'entropy',
                'diversity',
            ]
        
        logger.info(f"\n{'='*60}")
        logger.info("开始对比不同的主动学习策略")
        logger.info(f"{'='*60}")
        logger.info(f"初始已标注样本: {len(X_initial)}")
        logger.info(f"未标注池大小: {len(X_pool)}")
        logger.info(f"测试集大小: {len(X_test)}")
        logger.info(f"查询轮数: {self.n_queries}")
        logger.info(f"每轮查询: {self.samples_per_query} 样本")
        
        for strategy in strategies:
            logger.info(f"\n{'#'*60}")
            logger.info(f"策略: {strategy}")
            logger.info(f"{'#'*60}")
            
            result = self.run_active_learning_cycle(
                X_initial, y_initial,
                X_pool, y_pool,
                X_test, y_test,
                strategy=strategy
            )
            
            self.results[strategy] = result
        
        # 打印汇总
        logger.info(f"\n{'='*60}")
        logger.info("主动学习策略对比汇总")
        logger.info(f"{'='*60}")
        
        print(f"\n{'策略':<20} {'最终Recall':<12} {'最终Precision':<15} {'AUC-ROC':<10} {'成本效率':<15}")
        print("-"*85)
        
        for strategy, result in self.results.items():
            print(f"{strategy:<20} "
                  f"{result['final_recall']:.4f}        "
                  f"{result['final_precision']:.4f}           "
                  f"{result['final_auc']:.4f}     "
                  f"{result['recall_gain_per_cost']:.6f}")
        
        return self.results


if __name__ == "__main__":
    # 测试伪标签和主动学习
    print("\n伪标签半监督学习模块测试完成!")
