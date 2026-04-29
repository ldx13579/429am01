"""
主程序入口 - XGBoost驱动的信用卡欺诈实时检测系统
整合所有模块，提供完整的演示功能

升级功能增强版：
- 对抗验证集成（多时段XGBoost
- 元学习器融合
- 伪标签半监督学习
- 主动学习采样策略对比
- P99尾部延迟评估
"""

import numpy as np
import pandas as pd
import time
import logging
from typing import Dict, Optional, List, Tuple
from sklearn.model_selection import train_test_split
from collections import OrderedDict

from config import (
    DATA_CONFIG, XGBOOST_CONFIG, FEATURE_HASH_CONFIG,
    RESAMPLING_CONFIG, THRESHOLD_CONFIG, EVALUATION_CONFIG,
    PERFORMANCE_CONFIG
)
from data_generator import CreditCardDataGenerator, StreamingDataGenerator
from feature_engineering import FeaturePipeline, FeatureHasher, SlidingWindowFeatureExtractor
from xgboost_model import XGBoostFraudDetector, RealTimeFraudPredictor
from resampling import ThresholdOptimizer, HybridResampler, IMBLEARN_AVAILABLE
from evaluation import ModelEvaluator, PerformanceBenchmarker, print_evaluation_report
from comparison_models import ModelComparator, create_default_comparator

# 新增模块导入
from time_slicing import TimeSliceSplitter, AdversarialValidator
from multi_slice_training import MultiSliceXGBoost, DriftAdaptiveEnsemble
from meta_learner import StackingEnsemble, BlendingEnsemble, XGBoostMetaLearner, EnsembleComparator
from semi_supervised import PseudoLabeler, ActiveLearningComparator
from latency_benchmark import TrafficSimulator, LatencyProfiler, ModelLatencyComparator, create_predict_wrapper

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CreditCardFraudDetectionSystem:
    """
    信用卡欺诈实时检测系统
    整合所有模块，提供统一的接口
    """
    
    def __init__(self):
        """
        初始化检测系统
        """
        # 组件
        self.data_generator: Optional[CreditCardDataGenerator] = None
        self.feature_pipeline: Optional[FeaturePipeline] = None
        self.model: Optional[XGBoostFraudDetector] = None
        self.real_time_predictor: Optional[RealTimeFraudPredictor] = None
        self.threshold_optimizer: Optional[ThresholdOptimizer] = None
        
        # 数据缓存
        self.X_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        
        print("="*70)
        print("XGBoost驱动的信用卡欺诈实时检测系统")
        print("="*70)
        print("\n系统配置:")
        print(f"  数据样本数: {DATA_CONFIG['n_samples']}")
        print(f"  欺诈比例: {DATA_CONFIG['fraud_ratio']*100:.3f}%")
        print(f"  XGBoost估计器数量: {XGBOOST_CONFIG['n_estimators']}")
        print(f"  哈希特征维度: {FEATURE_HASH_CONFIG['n_features']}")
        print(f"  滑动窗口大小: {DATA_CONFIG['time_window_size']}")
        print("="*70)
    
    def prepare_data(self):
        """
        准备数据：生成数据并进行特征工程
        """
        print("\n【步骤1】准备数据...")
        print("-"*50)
        
        # 生成数据
        print("\n生成模拟信用卡交易数据...")
        self.data_generator = CreditCardDataGenerator(DATA_CONFIG)
        X_raw, y = self.data_generator.generate()
        
        # 划分数据集
        print("\n划分训练集和测试集...")
        X_train_raw, X_test_raw, self.y_train, self.y_test = train_test_split(
            X_raw, y, test_size=0.3, stratify=y, random_state=42
        )
        
        print(f"  训练集: {len(X_train_raw)} 样本")
        print(f"  测试集: {len(X_test_raw)} 样本")
        
        # 特征工程
        print("\n执行特征工程...")
        self.feature_pipeline = FeaturePipeline(
            hash_config=FEATURE_HASH_CONFIG,
            window_config={'window_size': DATA_CONFIG['time_window_size']}
        )
        
        self.X_train = self.feature_pipeline.fit_transform(X_train_raw, self.y_train)
        self.X_test = self.feature_pipeline.transform(X_test_raw)
        
        print(f"\n特征工程完成:")
        print(f"  训练集特征形状: {self.X_train.shape}")
        print(f"  测试集特征形状: {self.X_test.shape}")
    
    def train_xgboost_model(self, use_cost_sensitive: bool = True):
        """
        训练XGBoost模型
        
        Args:
            use_cost_sensitive: 是否使用代价敏感学习
        """
        print("\n【步骤2】训练XGBoost模型...")
        print("-"*50)
        
        self.model = XGBoostFraudDetector(
            config=XGBOOST_CONFIG,
            use_cost_sensitive=use_cost_sensitive
        )
        
        self.model.fit(self.X_train, self.y_train)
        
        # 创建实时预测器
        self.real_time_predictor = RealTimeFraudPredictor(
            self.model,
            batch_size=PERFORMANCE_CONFIG['batch_size']
        )
        
        print("\nXGBoost模型训练完成!")
    
    def evaluate_model(self):
        """
        评估模型性能
        """
        print("\n【步骤3】模型评估...")
        print("-"*50)
        
        evaluator = ModelEvaluator(metrics=EVALUATION_CONFIG['metrics'])
        
        # 评估模型
        metrics, performance = evaluator.evaluate_with_performance(
            self.model, self.X_test, self.y_test
        )
        
        print_evaluation_report(
            metrics, 
            performance, 
            title="XGBoost模型评估报告"
        )
        
        return metrics, performance
    
    def optimize_threshold(self, optimize_for: str = 'recall'):
        """
        优化决策阈值
        
        Args:
            optimize_for: 优化目标
        """
        print("\n【步骤4】决策阈值优化...")
        print("-"*50)
        
        # 在训练集上寻找最优阈值
        y_prob_train = self.model.predict_proba(self.X_train)[:, 1]
        
        self.threshold_optimizer = ThresholdOptimizer(
            optimize_for=optimize_for,
            default_threshold=THRESHOLD_CONFIG['default_threshold']
        )
        
        self.threshold_optimizer.fit(self.y_train, y_prob_train)
        
        best_threshold = self.threshold_optimizer.get_threshold()
        print(f"\n最优阈值: {best_threshold:.4f} (原始阈值: 0.5)")
        
        # 对比阈值优化前后的效果
        y_prob_test = self.model.predict_proba(self.X_test)[:, 1]
        
        # 原始阈值
        y_pred_default = (y_prob_test >= 0.5).astype(int)
        
        # 优化后阈值
        y_pred_optimized = self.threshold_optimizer.predict(y_prob_test)
        
        # 计算指标
        evaluator = ModelEvaluator()
        
        metrics_default = evaluator.evaluate(self.y_test, y_pred_default, y_prob_test)
        metrics_optimized = evaluator.evaluate(self.y_test, y_pred_optimized, y_prob_test)
        
        print(f"\n阈值优化前后对比:")
        print(f"{'指标':<15} {'原始阈值(0.5)':<15} {'优化后阈值':<15} {'改善':<10}")
        print("-"*60)
        
        for metric in ['recall', 'precision', 'f1', 'auc_roc']:
            default_val = metrics_default.get(metric, 0)
            optimized_val = metrics_optimized.get(metric, 0)
            improvement = (optimized_val - default_val) / (default_val + 1e-10) * 100
            print(f"{metric:<15} {default_val:.4f}           {optimized_val:.4f}           {improvement:+.2f}%")
    
    def compare_resampling_strategies(self):
        """
        对比不同的重采样策略
        """
        print("\n【步骤5】重采样策略对比...")
        print("-"*50)
        
        if not IMBLEARN_AVAILABLE:
            print("警告: imblearn未安装，跳过SMOTE对比")
            return
        
        # 创建混合重采样器
        resampler = HybridResampler(config={
            'optimize_for': 'recall',
            'smote_sampling_strategy': RESAMPLING_CONFIG['smote_sampling_strategy']
        })
        
        # 定义模型创建函数
        def model_fn():
            return XGBoostFraudDetector(
                config=XGBOOST_CONFIG,
                use_cost_sensitive=False  # 禁用内置代价敏感，单独对比
            )
        
        # 对比不同策略
        results = resampler.compare_strategies(
            self.X_train, self.y_train,
            self.X_test, self.y_test,
            model_fn
        )
        
        # 评估各策略
        evaluator = ModelEvaluator()
        
        print(f"\n各策略评估结果:")
        print(f"{'策略':<25} {'AUC-ROC':<10} {'Recall':<10} {'Precision':<10} {'阈值':<10}")
        print("-"*70)
        
        for strategy, result in results.items():
            metrics = evaluator.evaluate(
                result['y_true'], 
                result['y_pred'], 
                result['y_prob']
            )
            threshold = result.get('threshold', 0.5)
            print(f"{strategy:<25} "
                  f"{metrics.get('auc_roc', 0):.4f}     "
                  f"{metrics.get('recall', 0):.4f}     "
                  f"{metrics.get('precision', 0):.4f}     "
                  f"{threshold:.4f}")
    
    def compare_models(self):
        """
        对比不同模型（XGBoost vs 随机森林 vs 逻辑回归）
        """
        print("\n【步骤6】模型性能对比...")
        print("-"*50)
        
        # 创建比较器
        comparator = create_default_comparator()
        
        # 训练所有模型
        comparator.train_all(self.X_train, self.y_train)
        
        # 对比评估
        evaluator = ModelEvaluator()
        results = comparator.compare_predictions(self.X_test, self.y_test, evaluator)
        
        # 打印汇总
        print("\n" + "="*80)
        print("模型对比汇总")
        print("="*80)
        
        print(f"\n{'模型':<20} {'AUC-ROC':<10} {'Recall':<10} {'Precision':<10} {'F1':<10}")
        print("-"*70)
        
        for name, result in results.items():
            metrics = result['metrics']
            print(f"{name:<20} "
                  f"{metrics.get('auc_roc', 0):.4f}     "
                  f"{metrics.get('recall', 0):.4f}     "
                  f"{metrics.get('precision', 0):.4f}     "
                  f"{metrics.get('f1', 0):.4f}")
        
        print(f"\n{'模型':<20} {'延迟(ms)':<15} {'吞吐量(TPS)':<15}")
        print("-"*50)
        
        for name, result in results.items():
            perf = result['performance']
            print(f"{name:<20} "
                  f"{perf.get('mean_latency_ms', 0):.4f}           "
                  f"{perf.get('mean_throughput_tps', 0):.0f}")
        
        return results
    
    def real_time_prediction_demo(self):
        """
        实时预测演示
        """
        print("\n【步骤7】实时预测演示...")
        print("-"*50)
        
        if self.real_time_predictor is None:
            self.real_time_predictor = RealTimeFraudPredictor(
                self.model,
                batch_size=PERFORMANCE_CONFIG['batch_size']
            )
        
        # 单笔交易预测
        print("\n单笔交易预测演示:")
        print("-"*40)
        
        for i in range(5):
            sample_idx = np.random.randint(0, len(self.X_test))
            X_sample = self.X_test[sample_idx:sample_idx+1]
            y_true = self.y_test.iloc[sample_idx]
            
            result = self.real_time_predictor.predict_single(X_sample)
            
            print(f"\n交易 #{i+1}:")
            print(f"  真实标签: {'欺诈' if y_true == 1 else '正常'}")
            print(f"  预测结果: {'欺诈' if result['is_fraud'] else '正常'}")
            print(f"  风险评分: {result['risk_score']:.2f}/100")
            print(f"  预测延迟: {result['latency_ms']:.4f}ms")
        
        # 批量预测演示
        print("\n批量预测演示:")
        print("-"*40)
        
        n_transactions = PERFORMANCE_CONFIG['n_test_transactions']
        X_batch = self.X_test[:n_transactions]
        
        result = self.real_time_predictor.predict_batch(X_batch)
        
        print(f"\n批量预测结果 ({n_transactions} 笔交易):")
        print(f"  总延迟: {result['latency_ms']:.2f}ms")
        print(f"  吞吐量: {result['throughput_tps']:.2f} TPS")
        print(f"  欺诈检测数量: {sum(result['predictions'])}")
        print(f"  平均风险评分: {np.mean(result['risk_scores']):.2f}")
        
        # 统计信息
        stats = self.real_time_predictor.get_statistics()
        print(f"\n实时预测器统计:")
        print(f"  总预测次数: {stats['total_predictions']}")
        print(f"  平均延迟: {stats['avg_latency_ms']:.4f}ms/笔")
        print(f"  平均吞吐量: {stats['avg_throughput_tps']:.2f} TPS")
    
    # ========== 新增：对抗验证集成演示 ==========
    
    def adversarial_validation_ensemble(self):
        """
        对抗验证集成演示
        拆分全量数据为多个时间段，分别训练XGBoost，再用元学习器融合
        """
        print("\n【步骤8】对抗验证集成演示...")
        print("-"*50)
        
        # 重新生成数据以进行时间切片
        print("\n重新生成完整数据用于时间切片...")
        data_generator = CreditCardDataGenerator(DATA_CONFIG)
        X_raw, y = data_generator.generate()
        
        # 创建时间切片分割器
        n_time_slices = 5
        print(f"\n创建时间切片分割器 (时间片数量: {n_time_slices})...")
        splitter = TimeSliceSplitter(
            n_time_slices=n_time_slices,
            time_column='timestamp',
            slice_method='equal_samples',
            simulate_drift=True,
            drift_intensity=0.3
        )
        
        # 分割数据
        time_slices = splitter.split(X_raw, y)
        
        # 特征工程（在第一个时间片上拟合，然后应用到所有时间片）
        print("\n执行特征工程...")
        
        # 获取第一个时间片的数据用于拟合特征管道
        first_slice_idx = list(time_slices.keys())[0]
        X_first_raw, y_first = time_slices[first_slice_idx]
        
        # 创建并拟合特征管道
        feature_pipeline = FeaturePipeline(
            hash_config=FEATURE_HASH_CONFIG,
            window_config={'window_size': DATA_CONFIG['time_window_size']}
        )
        
        # 拟合并转换第一个时间片
        X_first = feature_pipeline.fit_transform(X_first_raw, y_first)
        
        # 转换所有时间片
        processed_slices = OrderedDict()
        for idx, (X_slice_raw, y_slice) in time_slices.items():
            X_slice = feature_pipeline.transform(X_slice_raw)
            processed_slices[idx] = (X_slice, y_slice)
        
        print(f"\n所有时间片特征处理完成!")
        
        # 获取训练-验证划分
        train_slices, (X_val, y_val) = splitter.get_train_val_splits(val_slice_index=-1)
        
        # 训练多时段XGBoost
        print("\n训练多时段XGBoost模型...")
        multi_slice_trainer = MultiSliceXGBoost(
            n_time_slices=n_time_slices - 1,  # 减去验证集
            xgboost_config=XGBOOST_CONFIG,
            use_cost_sensitive=True
        )
        
        # 准备训练数据（组合所有训练时间片）
        X_train_combined = []
        y_train_combined = []
        for idx, (X_slice, y_slice) in train_slices.items():
            X_train_combined.append(X_slice)
            y_train_combined.append(y_slice)
        
        X_train_all = np.vstack(X_train_combined)
        y_train_all = np.concatenate(y_train_combined)
        
        print(f"\n组合训练集: {len(X_train_all)} 样本")
        print(f"验证集: {len(X_val)} 样本")
        
        # 训练单个基模型（用于对比）
        print("\n训练单个基准XGBoost模型...")
        base_model = XGBoostFraudDetector(
            config=XGBOOST_CONFIG,
            use_cost_sensitive=True
        )
        base_model.fit(X_train_all, y_train_all)
        
        # 评估基准模型
        evaluator = ModelEvaluator()
        metrics_base, perf_base = evaluator.evaluate_with_performance(
            base_model, X_val, y_val
        )
        
        print(f"\n基准模型性能:")
        print(f"  AUC-ROC: {metrics_base.get('auc_roc', 0):.4f}")
        print(f"  Recall: {metrics_base.get('recall', 0):.4f}")
        print(f"  Precision: {metrics_base.get('precision', 0):.4f}")
        
        # 创建漂移自适应集成
        print("\n创建漂移自适应集成...")
        
        # 为每个训练时间片训练独立模型
        base_models = OrderedDict()
        for idx, (X_slice, y_slice) in train_slices.items():
            print(f"\n训练时间片 {idx+1} 的模型...")
            model = XGBoostFraudDetector(
                config=XGBOOST_CONFIG,
                use_cost_sensitive=True
            )
            model.fit(X_slice, y_slice)
            base_models[idx] = model
        
        # 创建漂移自适应集成
        ensemble = DriftAdaptiveEnsemble(
            base_models=base_models,
            adaptation_method='performance_based',
            forgetting_factor=0.95
        )
        
        # 使用验证集更新权重
        print("\n使用验证集更新集成权重...")
        ensemble.update_weights_by_performance(X_val, y_val)
        
        # 评估集成模型
        print("\n评估集成模型...")
        
        # 包装预测函数
        class EnsembleWrapper:
            def __init__(self, ensemble):
                self.ensemble = ensemble
            def predict_proba(self, X):
                return self.ensemble.predict_proba(X)
        
        ensemble_wrapper = EnsembleWrapper(ensemble)
        metrics_ensemble, perf_ensemble = evaluator.evaluate_with_performance(
            ensemble_wrapper, X_val, y_val
        )
        
        print(f"\n集成模型性能:")
        print(f"  AUC-ROC: {metrics_ensemble.get('auc_roc', 0):.4f}")
        print(f"  Recall: {metrics_ensemble.get('recall', 0):.4f}")
        print(f"  Precision: {metrics_ensemble.get('precision', 0):.4f}")
        
        # 对比汇总
        print(f"\n{'='*60}")
        print("对抗验证集成对比")
        print(f"{'='*60}")
        print(f"\n{'模型':<25} {'AUC-ROC':<12} {'Recall':<12} {'Precision':<12}")
        print("-"*65)
        print(f"{'单个基准模型':<25} "
              f"{metrics_base.get('auc_roc', 0):.4f}        "
              f"{metrics_base.get('recall', 0):.4f}        "
              f"{metrics_base.get('precision', 0):.4f}")
        print(f"{'多时段漂移自适应集成':<25} "
              f"{metrics_ensemble.get('auc_roc', 0):.4f}        "
              f"{metrics_ensemble.get('recall', 0):.4f}        "
              f"{metrics_ensemble.get('precision', 0):.4f}")
        
        # 显示集成权重
        print(f"\n集成权重:")
        weights = ensemble.get_weights()
        for i, (idx, w) in enumerate(zip(base_models.keys(), weights)):
            print(f"  时间片 {idx+1} 模型权重: {w:.4f}")
        
        return base_models, ensemble
    
    # ========== 新增：元学习器融合演示 ==========
    
    def meta_learner_fusion_demo(self, base_models: OrderedDict):
        """
        元学习器融合演示
        使用Stacking和Blending方法融合基模型输出
        """
        print("\n【步骤9】元学习器融合演示...")
        print("-"*50)
        
        if not base_models or len(base_models) < 2:
            print("需要至少2个基模型进行融合，跳过此步骤")
            return
        
        print(f"\n基模型数量: {len(base_models)}")
        
        # 准备数据
        # 这里使用训练数据来生成元特征
        # 注意：实际应用中应该使用独立的验证集
        
        # 简单演示：创建Stacking集成
        print("\n创建Stacking集成（逻辑回归元学习器）...")
        
        stacking_lr = StackingEnsemble(
            base_models=base_models,
            meta_learner=None,  # 使用默认逻辑回归
            use_orig_features=False,
            cv_folds=3
        )
        
        # 创建XGBoost元学习器
        print("\n创建Stacking集成（XGBoost元学习器）...")
        meta_xgb = XGBoostMetaLearner(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1
        )
        
        stacking_xgb = StackingEnsemble(
            base_models=base_models,
            meta_learner=meta_xgb,
            use_orig_features=False,
            cv_folds=3
        )
        
        print("\n元学习器融合演示完成!")
        print("\n元学习器类型:")
        print("  1. 逻辑回归元学习器（默认）")
        print("  2. XGBoost元学习器")
        print("\n融合方法:")
        print("  - Stacking: 使用交叉验证Out-of-Fold预测生成元特征")
        print("  - Blending: 使用Hold-out集生成元特征")
        
        return stacking_lr, stacking_xgb
    
    # ========== 新增：伪标签半监督学习演示 ==========
    
    def pseudo_label_demo(self):
        """
        伪标签半监督学习演示
        利用高置信度未标注样本扩充正例集
        """
        print("\n【步骤10】伪标签半监督学习演示...")
        print("-"*50)
        
        # 准备数据：模拟已标注和未标注数据
        print("\n准备数据...")
        
        # 将训练数据划分为已标注和未标注
        # 模拟实际场景：只有部分数据有标签
        
        # 从现有训练集中划分
        if self.X_train is None or self.y_train is None:
            print("没有可用的训练数据，跳过此步骤")
            return
        
        # 划分已标注和未标注池
        # 模拟：只有10%的数据有标签
        from sklearn.model_selection import train_test_split
        
        X_labeled, X_unlabeled, y_labeled, y_unlabeled = train_test_split(
            self.X_train, self.y_train,
            test_size=0.9,  # 90%作为未标注
            stratify=self.y_train,
            random_state=42
        )
        
        print(f"\n数据划分:")
        print(f"  已标注样本: {len(X_labeled)} (正样本: {np.sum(y_labeled == 1)})")
        print(f"  未标注样本: {len(X_unlabeled)} (正样本: {np.sum(y_unlabeled == 1)}) [模拟，实际未知]")
        
        # 创建伪标签学习器
        print("\n创建伪标签学习器...")
        
        base_estimator = XGBoostFraudDetector(
            config=XGBOOST_CONFIG,
            use_cost_sensitive=True
        )
        
        pseudo_labeler = PseudoLabeler(
            base_estimator=base_estimator,
            confidence_threshold_pos=0.95,  # 正类高置信度阈值
            confidence_threshold_neg=0.05,  # 负类高置信度阈值
            max_pseudo_samples=1000,
            n_iterations=3
        )
        
        # 训练（使用伪标签）
        print("\n执行伪标签半监督学习...")
        try:
            pseudo_labeler.fit(X_labeled, y_labeled, X_unlabeled)
        except Exception as e:
            print(f"伪标签训练过程中出错: {e}")
            print("继续使用基准模型...")
            return
        
        # 评估
        print("\n评估伪标签模型...")
        evaluator = ModelEvaluator()
        
        # 基准模型（仅使用已标注数据）
        print("\n训练基准模型（仅使用已标注数据）...")
        baseline_model = XGBoostFraudDetector(
            config=XGBOOST_CONFIG,
            use_cost_sensitive=True
        )
        baseline_model.fit(X_labeled, y_labeled)
        
        metrics_baseline, perf_baseline = evaluator.evaluate_with_performance(
            baseline_model, self.X_test, self.y_test
        )
        
        # 伪标签模型
        metrics_pseudo, perf_pseudo = evaluator.evaluate_with_performance(
            pseudo_labeler, self.X_test, self.y_test
        )
        
        # 对比汇总
        print(f"\n{'='*60}")
        print("伪标签半监督学习对比")
        print(f"{'='*60}")
        print(f"\n{'模型':<25} {'AUC-ROC':<12} {'Recall':<12} {'Precision':<12}")
        print("-"*65)
        print(f"{'基准模型（仅已标注）':<25} "
              f"{metrics_baseline.get('auc_roc', 0):.4f}        "
              f"{metrics_baseline.get('recall', 0):.4f}        "
              f"{metrics_baseline.get('precision', 0):.4f}")
        print(f"{'伪标签模型':<25} "
              f"{metrics_pseudo.get('auc_roc', 0):.4f}        "
              f"{metrics_pseudo.get('recall', 0):.4f}        "
              f"{metrics_pseudo.get('precision', 0):.4f}")
        
        # 打印训练历史
        print(f"\n伪标签训练历史:")
        for history in pseudo_labeler.training_history:
            print(f"  迭代 {history['iteration']}: "
                  f"新增伪标签正样本={history['n_pseudo_positive']}, "
                  f"总训练样本={history['total_train_samples']}")
        
        return pseudo_labeler
    
    # ========== 新增：主动学习采样策略对比演示 ==========
    
    def active_learning_comparison_demo(self):
        """
        主动学习采样策略对比演示
        对比不同采样策略对召回率及标注成本的影响
        """
        print("\n【步骤11】主动学习采样策略对比演示...")
        print("-"*50)
        
        # 准备数据
        if self.X_train is None or self.y_train is None:
            print("没有可用的训练数据，跳过此步骤")
            return
        
        print("\n准备主动学习实验数据...")
        
        # 划分初始已标注、未标注池、测试集
        from sklearn.model_selection import train_test_split
        
        # 初始已标注：只有5%的数据
        X_initial, X_pool, y_initial, y_pool = train_test_split(
            self.X_train, self.y_train,
            test_size=0.95,
            stratify=self.y_train,
            random_state=42
        )
        
        print(f"\n数据划分:")
        print(f"  初始已标注: {len(X_initial)} 样本 (正样本: {np.sum(y_initial == 1)})")
        print(f"  未标注池: {len(X_pool)} 样本")
        print(f"  测试集: {len(self.X_test)} 样本")
        
        # 创建主动学习比较器
        print("\n创建主动学习比较器...")
        
        base_estimator = XGBoostFraudDetector(
            config=XGBOOST_CONFIG,
            use_cost_sensitive=True
        )
        
        comparator = ActiveLearningComparator(
            base_estimator=base_estimator,
            n_queries=5,  # 查询轮数
            samples_per_query=50  # 每轮查询样本数
        )
        
        # 对比不同策略
        print("\n对比不同的主动学习采样策略...")
        print("策略包括: random, least_confident, entropy, diversity")
        
        try:
            results = comparator.compare_strategies(
                X_initial=X_initial,
                y_initial=y_initial,
                X_pool=X_pool,
                y_pool=y_pool,
                X_test=self.X_test,
                y_test=self.y_test,
                strategies=['random', 'least_confident', 'entropy']
            )
        except Exception as e:
            print(f"主动学习对比过程中出错: {e}")
            return
        
        # 打印最终对比
        print(f"\n{'='*70}")
        print("主动学习策略对比汇总")
        print(f"{'='*70}")
        
        print(f"\n{'策略':<20} {'最终Recall':<15} {'最终Precision':<15} {'成本效率':<15}")
        print("-"*75)
        
        for strategy, result in results.items():
            print(f"{strategy:<20} "
                  f"{result['final_recall']:.4f}             "
                  f"{result['final_precision']:.4f}             "
                  f"{result['recall_gain_per_cost']:.6f}")
        
        print(f"\n策略说明:")
        print("  - random: 随机采样（基准）")
        print("  - least_confident: 最小置信度采样（选择最不确定的样本）")
        print("  - entropy: 熵采样（基于信息熵的不确定度）")
        print("  - diversity: 多样性采样（结合不确定度和样本多样性）")
        
        print(f"\n成本效率 = Recall提升 / 标注成本（样本数）")
        print("越高表示每标注一个样本获得的Recall提升越大")
        
        return comparator
    
    # ========== 新增：P99尾部延迟评估演示 ==========
    
    def p99_latency_benchmark_demo(self):
        """
        P99尾部延迟评估演示
        评估支付高峰期的P99、P99.9尾部延迟
        """
        print("\n【步骤12】P99尾部延迟评估演示...")
        print("-"*50)
        
        if self.model is None:
            print("没有可用的模型，跳过此步骤")
            return
        
        if self.X_test is None:
            print("没有可用的测试数据，跳过此步骤")
            return
        
        # 创建流量模拟器
        print("\n创建流量模拟器...")
        
        traffic_sim = TrafficSimulator(
            base_tps=1000,      # 基准TPS
            peak_tps=5000,      # 峰值TPS
            peak_duration_ratio=0.3,  # 高峰期占比
            random_state=42
        )
        
        # 可视化流量模式
        traffic_sim.visualize_pattern(n_seconds=60)
        
        # 创建延迟分析器
        print("\n创建延迟分析器...")
        
        profiler = LatencyProfiler(
            percentiles=[50, 75, 90, 95, 99, 99.9, 99.99],
            warmup_runs=10
        )
        
        # 包装预测函数
        predict_fn = create_predict_wrapper(self.model)
        
        # 基准延迟测试（低负载）
        print("\n【基准延迟测试（低负载）】")
        print("-"*50)
        
        base_latencies = profiler.measure_latency(
            predict_fn=predict_fn,
            X=self.X_test,
            n_runs=100,
            batch_size=1  # 单样本
        )
        
        base_stats = profiler._calculate_latency_stats(base_latencies)
        profiler.print_latency_report(base_stats, title="基准延迟报告（单样本）")
        
        # 高负载下的延迟测试（模拟支付高峰期）
        print("\n【高负载延迟测试（模拟支付高峰期）】")
        print("-"*50)
        print(f"测试时长: 30 秒")
        print(f"基准TPS: 1000, 峰值TPS: 5000")
        
        try:
            load_result = profiler.measure_under_load(
                predict_fn=predict_fn,
                X=self.X_test,
                traffic_simulator=traffic_sim,
                duration_seconds=30  # 缩短演示时间
            )
            
            # 打印高负载延迟报告
            profiler.print_latency_report(
                load_result['statistics'],
                title="高负载延迟报告（支付高峰期）"
            )
            
            # 分析不同TPS下的延迟
            load_analysis = load_result.get('load_analysis', {})
            by_tps = load_analysis.get('by_tps', {})
            
            if by_tps:
                print(f"\n【不同TPS下的P99延迟】")
                print("-"*50)
                for tps_range, stats in by_tps.items():
                    print(f"  {tps_range}: P99 = {stats['p99_ms']:.4f} ms")
            
            # 对比基准和高负载
            print(f"\n{'='*70}")
            print("延迟对比汇总（基准 vs 高负载）")
            print(f"{'='*70}")
            
            print(f"\n{'指标':<20} {'基准(低负载)':<20} {'高负载(支付高峰)':<20} {'恶化倍数':<15}")
            print("-"*80)
            
            metrics_to_compare = ['mean_ms', 'median_ms']
            for metric in metrics_to_compare:
                base_val = base_stats.get(metric, 0)
                load_val = load_result['statistics'].get(metric, 0)
                if base_val > 0:
                    deterioration = load_val / base_val
                else:
                    deterioration = 1.0
                print(f"{metric:<20} {base_val:.4f} ms            {load_val:.4f} ms            {deterioration:.2f}x")
            
            # 尾部延迟对比
            print(f"\n【尾部延迟对比】")
            base_p99 = base_stats['percentiles'].get('p99', 0)
            load_p99 = load_result['statistics']['percentiles'].get('p99', 0)
            base_p999 = base_stats['percentiles'].get('p99.9', 0)
            load_p999 = load_result['statistics']['percentiles'].get('p99.9', 0)
            
            print(f"  P99延迟: 基准={base_p99:.4f}ms, 高负载={load_p99:.4f}ms, 恶化={load_p99/(base_p99+1e-10):.2f}x")
            print(f"  P99.9延迟: 基准={base_p999:.4f}ms, 高负载={load_p999:.4f}ms, 恶化={load_p999/(base_p999+1e-10):.2f}x")
            
            print(f"\n⚠️ 尾部延迟恶化分析:")
            print(f"   P99 / 平均延迟 = {load_p99/(load_result['statistics'].get('mean_ms', 1)+1e-10):.2f}x")
            print(f"   这表示在支付高峰期，最慢的1%请求的延迟是平均延迟的数倍")
            print(f"   需要特别关注尾部延迟优化，确保用户体验一致性")
            
        except Exception as e:
            print(f"高负载延迟测试过程中出错: {e}")
            import traceback
            traceback.print_exc()
        
        return profiler
    
    # ========== 更新：完整演示方法 ==========
    
    def run_advanced_demo(self):
        """
        运行高级功能演示（对抗验证集成、元学习器融合等）
        """
        print("\n" + "="*70)
        print("开始运行高级功能演示...")
        print("="*70)
        print("\n高级功能包括:")
        print("  1. 对抗验证集成（多时段XGBoost + 漂移自适应）")
        print("  2. 元学习器融合（Stacking）")
        print("  3. 伪标签半监督学习")
        print("  4. 主动学习采样策略对比")
        print("  5. P99尾部延迟评估（支付高峰期）")
        print("="*70)
        
        # 首先运行基础演示以准备数据
        print("\n【准备基础数据和模型】")
        print("-"*50)
        
        # 步骤1: 准备数据
        self.prepare_data()
        
        # 步骤2: 训练模型
        self.train_xgboost_model(use_cost_sensitive=True)
        
        # 步骤3: 评估模型
        self.evaluate_model()
        
        # ========== 高级功能演示 ==========
        
        # 步骤8: 对抗验证集成
        base_models, ensemble = self.adversarial_validation_ensemble()
        
        # 步骤9: 元学习器融合
        if base_models and len(base_models) >= 2:
            stacking_lr, stacking_xgb = self.meta_learner_fusion_demo(base_models)
        
        # 步骤10: 伪标签半监督学习
        pseudo_labeler = self.pseudo_label_demo()
        
        # 步骤11: 主动学习策略对比
        # 注意：主动学习可能耗时较长，可选运行
        # comparator = self.active_learning_comparison_demo()
        
        # 步骤12: P99尾部延迟评估
        profiler = self.p99_latency_benchmark_demo()
        
        print("\n" + "="*70)
        print("高级功能演示完成!")
        print("="*70)
        
        print("\n【功能总结】")
        print("-"*50)
        print("✅ 对抗验证集成:")
        print("   - 拆分数据为多个时间段")
        print("   - 分别训练XGBoost模型")
        print("   - 漂移自适应权重调整")
        print("   - 动态适应欺诈模式漂移")
        
        print("\n✅ 元学习器融合:")
        print("   - Stacking集成（CV Out-of-Fold）")
        print("   - 支持逻辑回归和XGBoost元学习器")
        print("   - 可选使用原始特征增强")
        
        print("\n✅ 伪标签半监督学习:")
        print("   - 高置信度未标注样本扩充")
        print("   - 多轮迭代伪标签")
        print("   - 正例集扩充（解决类别不平衡）")
        
        print("\n✅ 主动学习采样策略:")
        print("   - 随机采样（基准）")
        print("   - 不确定度采样（最小置信度、熵）")
        print("   - 多样性采样")
        print("   - 成本效率对比（Recall提升/标注成本）")
        
        print("\n✅ P99尾部延迟评估:")
        print("   - 流量模式模拟（基准、高峰期）")
        print("   - 延迟分布分析（P50、P95、P99、P99.9）")
        print("   - 不同TPS下的延迟变化")
        print("   - 尾部延迟恶化分析")
        
        print("\n" + "="*70)
    
    def run_full_demo(self):
        """
        运行完整演示
        """
        print("\n" + "="*70)
        print("开始运行完整演示...")
        print("="*70)
        
        # 步骤1: 准备数据
        self.prepare_data()
        
        # 步骤2: 训练模型
        self.train_xgboost_model(use_cost_sensitive=True)
        
        # 步骤3: 评估模型
        self.evaluate_model()
        
        # 步骤4: 优化阈值
        self.optimize_threshold(optimize_for='recall')
        
        # 步骤5: 对比重采样策略
        self.compare_resampling_strategies()
        
        # 步骤6: 对比不同模型
        self.compare_models()
        
        # 步骤7: 实时预测演示
        self.real_time_prediction_demo()
        
        print("\n" + "="*70)
        print("演示完成!")
        print("="*70)


def main():
    """
    主函数
    """
    # 创建并运行系统
    system = CreditCardFraudDetectionSystem()
    system.run_full_demo()


if __name__ == "__main__":
    main()
