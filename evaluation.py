"""
模型评估模块 - AUC、精确率、召回率、TPS等指标
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any, Callable
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, 
    f1_score, accuracy_score, confusion_matrix,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import StratifiedKFold


class ModelEvaluator:
    """
    模型评估器
    计算各类分类指标和性能指标
    """
    
    def __init__(self, metrics: List[str] = None):
        """
        初始化模型评估器
        
        Args:
            metrics: 要计算的指标列表
        """
        self.metrics = metrics or ['auc', 'precision', 'recall', 'f1', 'accuracy']
        self.performance_history: List[Dict] = []
        
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_prob: 预测概率（正类）
            
        Returns:
            指标字典
        """
        results = {}
        
        # 确保数组是numpy数组
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        # 基础分类指标
        if 'accuracy' in self.metrics:
            results['accuracy'] = accuracy_score(y_true, y_pred)
        
        if 'precision' in self.metrics:
            results['precision'] = precision_score(y_true, y_pred, zero_division=0)
        
        if 'recall' in self.metrics:
            results['recall'] = recall_score(y_true, y_pred, zero_division=0)
        
        if 'f1' in self.metrics:
            results['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC指标（需要概率）
        if 'auc' in self.metrics and y_prob is not None:
            try:
                results['auc_roc'] = roc_auc_score(y_true, y_prob)
            except:
                results['auc_roc'] = 0.0
            
            try:
                results['auc_pr'] = average_precision_score(y_true, y_prob)
            except:
                results['auc_pr'] = 0.0
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            results['tn'] = tn
            results['fp'] = fp
            results['fn'] = fn
            results['tp'] = tp
            
            # 特异性 (True Negative Rate)
            results['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            
            # 假正率
            results['fpr'] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            
            # 假负率
            results['fnr'] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        return results
    
    def evaluate_with_performance(self, model: Any, X: np.ndarray, 
                                   y_true: np.ndarray, 
                                   n_runs: int = 5) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        同时评估指标和性能
        
        Args:
            model: 模型（需要有predict_proba方法）
            X: 特征矩阵
            y_true: 真实标签
            n_runs: 运行次数（取平均值）
            
        Returns:
            (metrics_dict, performance_dict)
        """
        all_metrics = []
        all_latencies = []
        all_throughputs = []
        
        n_samples = len(X)
        
        for run in range(n_runs):
            # 测量预测时间
            start_time = time.time()
            
            # 预测
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X)[:, 1]
            else:
                y_prob = model.predict(X)
            
            y_pred = (y_prob >= 0.5).astype(int)
            
            pred_time = time.time() - start_time
            
            # 计算指标
            metrics = self.evaluate(y_true, y_pred, y_prob)
            all_metrics.append(metrics)
            
            # 计算性能
            latency_ms = (pred_time / n_samples) * 1000  # 单样本延迟（毫秒）
            throughput_tps = n_samples / pred_time if pred_time > 0 else 0  # 吞吐量
            
            all_latencies.append(latency_ms)
            all_throughputs.append(throughput_tps)
        
        # 取平均值
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        performance = {
            'mean_latency_ms': np.mean(all_latencies),
            'median_latency_ms': np.median(all_latencies),
            'std_latency_ms': np.std(all_latencies),
            'mean_throughput_tps': np.mean(all_throughputs),
            'median_throughput_tps': np.median(all_throughputs),
            'n_samples': n_samples,
        }
        
        return avg_metrics, performance
    
    def cross_validate(self, model_fn: Callable, X: np.ndarray, y: np.ndarray,
                       cv_folds: int = 5, shuffle: bool = True) -> Dict[str, List[float]]:
        """
        交叉验证评估
        
        Args:
            model_fn: 模型创建函数
            X: 特征矩阵
            y: 标签
            cv_folds: 折数
            shuffle: 是否打乱
            
        Returns:
            各折的指标结果
        """
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=shuffle, random_state=42)
        
        fold_results: Dict[str, List[float]] = {
            'auc_roc': [], 'auc_pr': [], 'precision': [], 
            'recall': [], 'f1': [], 'accuracy': []
        }
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            print(f"\nFold {fold}/{cv_folds}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # 创建并训练模型
            model = model_fn()
            model.fit(X_train, y_train)
            
            # 预测
            y_prob = model.predict_proba(X_val)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            
            # 计算指标
            metrics = self.evaluate(y_val, y_pred, y_prob)
            
            # 保存结果
            for key in fold_results.keys():
                if key in metrics:
                    fold_results[key].append(metrics[key])
            
            print(f"  AUC-ROC: {metrics.get('auc_roc', 0):.4f}")
            print(f"  Recall: {metrics.get('recall', 0):.4f}")
            print(f"  Precision: {metrics.get('precision', 0):.4f}")
        
        # 打印汇总
        print("\n" + "="*50)
        print("交叉验证汇总:")
        print("="*50)
        for metric, values in fold_results.items():
            if values:
                print(f"  {metric}: {np.mean(values):.4f} (±{np.std(values):.4f})")
        
        return fold_results


class PerformanceBenchmarker:
    """
    性能基准测试器
    测量延迟、吞吐量等性能指标
    """
    
    def __init__(self, batch_sizes: List[int] = None):
        """
        初始化性能基准测试器
        
        Args:
            batch_sizes: 测试的批量大小列表
        """
        self.batch_sizes = batch_sizes or [1, 10, 100, 1000, 5000, 10000]
        self.results: List[Dict] = []
        
    def benchmark_model(self, model: Any, X: np.ndarray, 
                        n_warmup_runs: int = 3, 
                        n_test_runs: int = 5) -> Dict:
        """
        基准测试单个模型
        
        Args:
            model: 模型
            X: 测试数据
            n_warmup_runs: 预热运行次数
            n_test_runs: 测试运行次数
            
        Returns:
            基准测试结果
        """
        n_samples = len(X)
        results = {
            'n_samples': n_samples,
            'batch_sizes': {},
        }
        
        for batch_size in self.batch_sizes:
            if batch_size > n_samples:
                continue
            
            # 取一个批次的数据
            X_batch = X[:batch_size]
            
            # 预热
            for _ in range(n_warmup_runs):
                _ = model.predict_proba(X_batch)
            
            # 正式测试
            latencies = []
            throughputs = []
            
            for _ in range(n_test_runs):
                start_time = time.time()
                _ = model.predict_proba(X_batch)
                elapsed = time.time() - start_time
                
                latency_ms = elapsed * 1000
                throughput = batch_size / elapsed if elapsed > 0 else 0
                
                latencies.append(latency_ms)
                throughputs.append(throughput)
            
            results['batch_sizes'][batch_size] = {
                'mean_latency_ms': np.mean(latencies),
                'median_latency_ms': np.median(latencies),
                'p99_latency_ms': np.percentile(latencies, 99),
                'std_latency_ms': np.std(latencies),
                'mean_throughput_tps': np.mean(throughputs),
                'median_throughput_tps': np.median(throughputs),
            }
        
        return results
    
    def compare_models(self, models: Dict[str, Any], 
                       X: np.ndarray, 
                       batch_size: int = 1000) -> Dict:
        """
        对比多个模型的性能
        
        Args:
            models: 模型字典 {model_name: model_instance}
            X: 测试数据
            batch_size: 批量大小
            
        Returns:
            对比结果
        """
        comparison = {}
        X_batch = X[:batch_size]
        
        for name, model in models.items():
            print(f"\n测试模型: {name}")
            
            # 预热
            for _ in range(3):
                _ = model.predict_proba(X_batch)
            
            # 测试
            latencies = []
            throughputs = []
            
            for _ in range(5):
                start_time = time.time()
                _ = model.predict_proba(X_batch)
                elapsed = time.time() - start_time
                
                latency_ms = elapsed * 1000
                throughput = batch_size / elapsed if elapsed > 0 else 0
                
                latencies.append(latency_ms)
                throughputs.append(throughput)
            
            comparison[name] = {
                'mean_latency_ms': np.mean(latencies),
                'median_latency_ms': np.median(latencies),
                'p99_latency_ms': np.percentile(latencies, 99),
                'std_latency_ms': np.std(latencies),
                'mean_throughput_tps': np.mean(throughputs),
            }
            
            print(f"  平均延迟: {comparison[name]['mean_latency_ms']:.2f}ms")
            print(f"  P99延迟: {comparison[name]['p99_latency_ms']:.2f}ms")
            print(f"  平均吞吐量: {comparison[name]['mean_throughput_tps']:.2f} TPS")
        
        return comparison


def print_evaluation_report(metrics: Dict[str, float], 
                           performance: Optional[Dict] = None,
                           title: str = "评估报告"):
    """
    打印格式化的评估报告
    
    Args:
        metrics: 指标字典
        performance: 性能字典（可选）
        title: 报告标题
    """
    print("\n" + "="*60)
    print(title)
    print("="*60)
    
    print("\n【分类指标】")
    print("-"*40)
    
    # 排序显示重要指标
    key_metrics = ['auc_roc', 'auc_pr', 'recall', 'precision', 'f1', 'accuracy']
    for metric in key_metrics:
        if metric in metrics:
            print(f"  {metric.upper():<12}: {metrics[metric]:.4f}")
    
    # 混淆矩阵相关
    if 'tp' in metrics:
        print("\n【混淆矩阵】")
        print("-"*40)
        print(f"  TP (真正例): {metrics['tp']}")
        print(f"  TN (真负例): {metrics['tn']}")
        print(f"  FP (假正例): {metrics['fp']}")
        print(f"  FN (假负例): {metrics['fn']}")
        print(f"\n  特异性 (TNR): {metrics.get('specificity', 0):.4f}")
        print(f"  假正率 (FPR): {metrics.get('fpr', 0):.4f}")
        print(f"  假负率 (FNR): {metrics.get('fnr', 0):.4f}")
    
    if performance:
        print("\n【性能指标】")
        print("-"*40)
        print(f"  平均延迟: {performance.get('mean_latency_ms', 0):.2f} ms/样本")
        print(f"  中位数延迟: {performance.get('median_latency_ms', 0):.2f} ms/样本")
        print(f"  延迟标准差: {performance.get('std_latency_ms', 0):.2f} ms")
        print(f"  平均吞吐量: {performance.get('mean_throughput_tps', 0):.2f} TPS")
        print(f"  测试样本数: {performance.get('n_samples', 0)}")
    
    print("="*60)


if __name__ == "__main__":
    # 测试评估模块
    from data_generator import CreditCardDataGenerator
    from feature_engineering import FeaturePipeline
    from xgboost_model import XGBoostFraudDetector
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
    
    # 训练模型
    model = XGBoostFraudDetector(use_cost_sensitive=True)
    model.fit(X_train, y_train)
    
    # 评估
    evaluator = ModelEvaluator()
    metrics, performance = evaluator.evaluate_with_performance(model, X_test, y_test)
    
    print_evaluation_report(metrics, performance, title="模型评估报告")
