"""
主程序入口 - XGBoost驱动的信用卡欺诈实时检测系统
整合所有模块，提供完整的演示功能
"""

import numpy as np
import time
from typing import Dict, Optional
from sklearn.model_selection import train_test_split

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
