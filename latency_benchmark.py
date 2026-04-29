"""
P99尾部延迟评估模块 - 评估支付高峰期的延迟性能
专注于高负载场景下的尾部延迟（P95, P99, P99.9）
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
import logging
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrafficSimulator:
    """
    流量模拟器
    模拟支付高峰期的不同流量模式
    """
    
    def __init__(self,
                 base_tps: int = 1000,
                 peak_tps: int = 5000,
                 peak_duration_ratio: float = 0.3,
                 random_state: int = 42):
        """
        初始化流量模拟器
        
        Args:
            base_tps: 基准每秒事务数
            peak_tps: 峰值每秒事务数
            peak_duration_ratio: 高峰期占比
            random_state: 随机种子
        """
        self.base_tps = base_tps
        self.peak_tps = peak_tps
        self.peak_duration_ratio = peak_duration_ratio
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        logger.info(f"流量模拟器初始化:")
        logger.info(f"  基准TPS: {base_tps}")
        logger.info(f"  峰值TPS: {peak_tps}")
        logger.info(f"  高峰期占比: {peak_duration_ratio*100:.0f}%")
    
    def generate_traffic_pattern(self,
                                   n_seconds: int = 60) -> np.ndarray:
        """
        生成流量模式
        
        Args:
            n_seconds: 模拟秒数
            
        Returns:
            每秒的TPS数组
        """
        tps_pattern = np.ones(n_seconds) * self.base_tps
        
        # 计算高峰期时间点
        n_peak_seconds = int(n_seconds * self.peak_duration_ratio)
        peak_start = int(n_seconds * 0.3)  # 高峰期从30%的时间开始
        
        # 生成平滑的峰值（正弦曲线）
        for i in range(n_peak_seconds):
            t = i / n_peak_seconds
            # 正弦曲线，从0到pi
            sine_factor = np.sin(t * np.pi)
            # 从base_tps平滑过渡到peak_tps
            tps_pattern[peak_start + i] = (
                self.base_tps + 
                (self.peak_tps - self.base_tps) * sine_factor
            )
        
        # 添加一些随机波动
        noise = np.random.normal(0, self.base_tps * 0.1, n_seconds)
        tps_pattern = np.maximum(tps_pattern + noise, self.base_tps * 0.5)
        
        return tps_pattern
    
    def generate_batch_pattern(self,
                                n_seconds: int = 60,
                                batch_size: int = 100) -> List[Dict]:
        """
        生成批处理模式的流量
        
        Args:
            n_seconds: 模拟秒数
            batch_size: 批大小
            
        Returns:
            批处理计划列表
        """
        tps_pattern = self.generate_traffic_pattern(n_seconds)
        
        batch_plan = []
        current_time = 0.0
        
        for second in range(n_seconds):
            tps = tps_pattern[second]
            n_batches = int(np.ceil(tps / batch_size))
            
            # 计算每批的时间间隔
            if n_batches > 0:
                interval = 1.0 / n_batches
            else:
                interval = 1.0
            
            for batch_idx in range(n_batches):
                actual_batch_size = min(
                    batch_size,
                    int(tps - batch_idx * batch_size)
                )
                if actual_batch_size <= 0:
                    continue
                
                batch_plan.append({
                    'time': current_time + batch_idx * interval,
                    'batch_size': actual_batch_size,
                    'tps': tps,
                    'second': second,
                })
            
            current_time += 1.0
        
        return batch_plan
    
    def visualize_pattern(self, n_seconds: int = 60):
        """
        可视化流量模式（仅打印摘要）
        """
        tps_pattern = self.generate_traffic_pattern(n_seconds)
        
        logger.info(f"\n流量模式摘要 ({n_seconds}秒):")
        logger.info(f"  平均TPS: {np.mean(tps_pattern):.0f}")
        logger.info(f"  峰值TPS: {np.max(tps_pattern):.0f}")
        logger.info(f"  谷值TPS: {np.min(tps_pattern):.0f}")
        logger.info(f"  TPS标准差: {np.std(tps_pattern):.0f}")


class LatencyProfiler:
    """
    延迟分析器
    测量和分析延迟分布，特别是尾部延迟
    """
    
    def __init__(self,
                 percentiles: List[float] = None,
                 warmup_runs: int = 10):
        """
        初始化延迟分析器
        
        Args:
            percentiles: 要计算的百分位数列表
            warmup_runs: 预热运行次数
        """
        self.percentiles = percentiles or [50, 75, 90, 95, 99, 99.9, 99.99]
        self.warmup_runs = warmup_runs
        
        # 存储延迟数据
        self.latency_history: List[float] = []
        self.batch_latency_history: List[Dict] = []
        
        logger.info(f"延迟分析器初始化:")
        logger.info(f"  百分位数: {self.percentiles}")
        logger.info(f"  预热次数: {warmup_runs}")
    
    def measure_latency(self,
                         predict_fn: Callable,
                         X: np.ndarray,
                         n_runs: int = 100,
                         batch_size: Optional[int] = None) -> List[float]:
        """
        测量预测延迟
        
        Args:
            predict_fn: 预测函数
            X: 输入特征
            n_runs: 运行次数
            batch_size: 批大小（如果为None则使用单样本）
            
        Returns:
            延迟列表（毫秒）
        """
        latencies = []
        
        # 预热
        logger.info(f"\n预热阶段 ({self.warmup_runs}次)...")
        for _ in range(self.warmup_runs):
            if batch_size:
                # 批量预测
                batch = X[:min(batch_size, len(X))]
                _ = predict_fn(batch)
            else:
                # 单样本预测
                sample = X[:1]
                _ = predict_fn(sample)
        
        # 正式测量
        logger.info(f"正式测量阶段 ({n_runs}次)...")
        
        for i in range(n_runs):
            if batch_size:
                # 批量预测
                start_idx = (i * batch_size) % len(X)
                end_idx = min(start_idx + batch_size, len(X))
                batch = X[start_idx:end_idx]
                
                start_time = time.perf_counter()
                _ = predict_fn(batch)
                elapsed = time.perf_counter() - start_time
                
                # 记录每样本延迟
                latency_per_sample = elapsed * 1000 / len(batch)
                latencies.append(latency_per_sample)
                
                # 记录批量延迟
                self.batch_latency_history.append({
                    'batch_size': len(batch),
                    'total_latency_ms': elapsed * 1000,
                    'latency_per_sample_ms': latency_per_sample,
                })
            else:
                # 单样本预测
                sample_idx = i % len(X)
                sample = X[sample_idx:sample_idx+1]
                
                start_time = time.perf_counter()
                _ = predict_fn(sample)
                elapsed = time.perf_counter() - start_time
                
                latency_ms = elapsed * 1000
                latencies.append(latency_ms)
        
        self.latency_history.extend(latencies)
        
        logger.info(f"  测量完成: {len(latencies)} 个样本")
        
        return latencies
    
    def measure_under_load(self,
                            predict_fn: Callable,
                            X: np.ndarray,
                            traffic_simulator: TrafficSimulator,
                            duration_seconds: int = 60) -> Dict:
        """
        在负载下测量延迟
        
        Args:
            predict_fn: 预测函数
            X: 输入特征
            traffic_simulator: 流量模拟器
            duration_seconds: 持续时间（秒）
            
        Returns:
            性能结果字典
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"高负载场景延迟测试")
        logger.info(f"{'='*60}")
        logger.info(f"测试时长: {duration_seconds} 秒")
        
        # 生成流量模式
        batch_plan = traffic_simulator.generate_batch_pattern(duration_seconds)
        
        # 存储所有延迟
        all_latencies = []
        all_batch_latencies = []
        
        # 模拟流量
        logger.info(f"\n开始模拟流量...")
        logger.info(f"  总批次数: {len(batch_plan)}")
        
        start_time = time.time()
        
        for batch_info in batch_plan:
            batch_size = batch_info['batch_size']
            
            # 准备批次数据
            start_idx = np.random.randint(0, len(X) - batch_size + 1)
            X_batch = X[start_idx:start_idx + batch_size]
            
            # 测量延迟
            batch_start = time.perf_counter()
            _ = predict_fn(X_batch)
            batch_elapsed = time.perf_counter() - batch_start
            
            # 记录
            batch_latency_ms = batch_elapsed * 1000
            latency_per_sample_ms = batch_latency_ms / batch_size
            
            # 每个样本的延迟
            for _ in range(batch_size):
                all_latencies.append(latency_per_sample_ms)
            
            all_batch_latencies.append({
                'batch_size': batch_size,
                'batch_latency_ms': batch_latency_ms,
                'latency_per_sample_ms': latency_per_sample_ms,
                'tps': batch_info['tps'],
                'second': batch_info['second'],
            })
        
        total_time = time.time() - start_time
        
        logger.info(f"\n测试完成!")
        logger.info(f"  实际耗时: {total_time:.2f} 秒")
        logger.info(f"  总样本数: {len(all_latencies)}")
        logger.info(f"  总批次数: {len(all_batch_latencies)}")
        
        # 计算统计信息
        stats = self._calculate_latency_stats(all_latencies)
        
        # 分析不同负载下的延迟
        load_analysis = self._analyze_latency_under_load(all_batch_latencies)
        
        return {
            'latencies': all_latencies,
            'batch_latencies': all_batch_latencies,
            'statistics': stats,
            'load_analysis': load_analysis,
            'total_time': total_time,
        }
    
    def _calculate_latency_stats(self, latencies: List[float]) -> Dict:
        """
        计算延迟统计信息
        
        Args:
            latencies: 延迟列表（毫秒）
            
        Returns:
            统计信息字典
        """
        if not latencies:
            return {}
        
        latencies_array = np.array(latencies)
        
        stats = {
            'count': len(latencies),
            'mean_ms': np.mean(latencies_array),
            'median_ms': np.median(latencies_array),
            'std_ms': np.std(latencies_array),
            'min_ms': np.min(latencies_array),
            'max_ms': np.max(latencies_array),
            'percentiles': {},
        }
        
        # 计算百分位数
        for p in self.percentiles:
            stats['percentiles'][f'p{p}'] = np.percentile(latencies_array, p)
        
        return stats
    
    def _analyze_latency_under_load(self,
                                       batch_latencies: List[Dict]) -> Dict:
        """
        分析不同负载下的延迟
        
        Args:
            batch_latencies: 批量延迟列表
            
        Returns:
            负载分析字典
        """
        if not batch_latencies:
            return {}
        
        # 按TPS分组
        tps_groups = defaultdict(list)
        for bl in batch_latencies:
            tps_bucket = int(bl['tps'] / 500) * 500  # 每500 TPS为一个桶
            tps_groups[tps_bucket].append(bl['latency_per_sample_ms'])
        
        # 分析每个TPS桶的延迟
        tps_analysis = {}
        for tps_bucket in sorted(tps_groups.keys()):
            latencies = tps_groups[tps_bucket]
            tps_analysis[f'{tps_bucket}-{tps_bucket+500} TPS'] = {
                'count': len(latencies),
                'mean_ms': np.mean(latencies),
                'median_ms': np.median(latencies),
                'p99_ms': np.percentile(latencies, 99),
            }
        
        return {
            'by_tps': tps_analysis,
            'correlation': self._calculate_tps_latency_correlation(batch_latencies),
        }
    
    def _calculate_tps_latency_correlation(self,
                                             batch_latencies: List[Dict]) -> float:
        """
        计算TPS和延迟之间的相关性
        
        Args:
            batch_latencies: 批量延迟列表
            
        Returns:
            相关系数
        """
        if len(batch_latencies) < 2:
            return 0.0
        
        tps_values = [bl['tps'] for bl in batch_latencies]
        latency_values = [bl['latency_per_sample_ms'] for bl in batch_latencies]
        
        # 计算皮尔逊相关系数
        correlation = np.corrcoef(tps_values, latency_values)[0, 1]
        
        return correlation if not np.isnan(correlation) else 0.0
    
    def print_latency_report(self, stats: Dict, title: str = "延迟报告"):
        """
        打印延迟报告
        
        Args:
            stats: 统计信息
            title: 报告标题
        """
        print(f"\n{'='*60}")
        print(title)
        print(f"{'='*60}")
        
        print(f"\n【基本统计】")
        print(f"{'  样本数:':<20} {stats.get('count', 0):,}")
        print(f"{'  平均延迟:':<20} {stats.get('mean_ms', 0):.4f} ms")
        print(f"{'  中位数延迟:':<20} {stats.get('median_ms', 0):.4f} ms")
        print(f"{'  延迟标准差:':<20} {stats.get('std_ms', 0):.4f} ms")
        print(f"{'  最小延迟:':<20} {stats.get('min_ms', 0):.4f} ms")
        print(f"{'  最大延迟:':<20} {stats.get('max_ms', 0):.4f} ms")
        
        print(f"\n【尾部延迟（重点关注）】")
        percentiles = stats.get('percentiles', {})
        for p in sorted(percentiles.keys(), key=lambda x: float(x[1:])):
            p_value = float(p[1:])
            if p_value >= 90:  # 只显示高百分位数
                print(f"  {p.upper():<10}: {percentiles[p]:.4f} ms")
        
        # 强调P99
        p99 = percentiles.get('p99', 0)
        p999 = percentiles.get('p99.9', 0)
        mean = stats.get('mean_ms', 0)
        
        if mean > 0:
            print(f"\n【延迟恶化分析】")
            print(f"  P99 / 平均延迟: {p99/mean:.2f}x")
            print(f"  P99.9 / 平均延迟: {p999/mean:.2f}x")
        
        print(f"{'='*60}")


class ModelLatencyComparator:
    """
    模型延迟比较器
    对比不同模型在高负载下的延迟性能
    """
    
    def __init__(self,
                 percentiles: List[float] = None,
                 warmup_runs: int = 10):
        """
        初始化模型延迟比较器
        
        Args:
            percentiles: 百分位数列表
            warmup_runs: 预热次数
        """
        self.percentiles = percentiles or [50, 75, 90, 95, 99, 99.9]
        self.warmup_runs = warmup_runs
        
        self.results: Dict[str, Dict] = {}
    
    def compare_models(self,
                        models: Dict[str, Callable],
                        X: np.ndarray,
                        traffic_simulator: TrafficSimulator,
                        duration_seconds: int = 30) -> Dict[str, Dict]:
        """
        比较不同模型的延迟
        
        Args:
            models: 模型字典 {name: predict_fn}
            X: 输入特征
            traffic_simulator: 流量模拟器
            duration_seconds: 测试时长
            
        Returns:
            结果字典
        """
        logger.info(f"\n{'='*60}")
        logger.info("模型延迟对比测试")
        logger.info(f"{'='*60}")
        logger.info(f"参与对比的模型: {list(models.keys())}")
        logger.info(f"测试时长: {duration_seconds} 秒/模型")
        
        for model_name, predict_fn in models.items():
            logger.info(f"\n{'#'*60}")
            logger.info(f"测试模型: {model_name}")
            logger.info(f"{'#'*60}")
            
            profiler = LatencyProfiler(
                percentiles=self.percentiles,
                warmup_runs=self.warmup_runs
            )
            
            # 在高负载下测试
            result = profiler.measure_under_load(
                predict_fn=predict_fn,
                X=X,
                traffic_simulator=traffic_simulator,
                duration_seconds=duration_seconds
            )
            
            self.results[model_name] = result
            
            # 打印报告
            profiler.print_latency_report(
                result['statistics'],
                title=f"{model_name} 延迟报告"
            )
        
        # 打印对比汇总
        self._print_comparison_summary()
        
        return self.results
    
    def _print_comparison_summary(self):
        """
        打印对比汇总
        """
        if not self.results:
            return
        
        print(f"\n{'='*80}")
        print("模型延迟对比汇总（重点关注尾部延迟）")
        print(f"{'='*80}")
        
        # 准备表头
        headers = ['模型', '平均延迟(ms)', '中位数(ms)', 'P95(ms)', 'P99(ms)', 'P99.9(ms)']
        print(f"\n{'':<20} {'平均':<12} {'中位数':<12} {'P95':<12} {'P99':<12} {'P99.9':<12}")
        print("-"*80)
        
        for model_name, result in self.results.items():
            stats = result.get('statistics', {})
            percentiles = stats.get('percentiles', {})
            
            print(f"{model_name:<20} "
                  f"{stats.get('mean_ms', 0):.4f}        "
                  f"{stats.get('median_ms', 0):.4f}        "
                  f"{percentiles.get('p95', 0):.4f}        "
                  f"{percentiles.get('p99', 0):.4f}        "
                  f"{percentiles.get('p99.9', 0):.4f}")
        
        # 分析P99延迟恶化
        print(f"\n【P99延迟恶化分析（P99/平均延迟）】")
        print("-"*50)
        
        for model_name, result in self.results.items():
            stats = result.get('statistics', {})
            percentiles = stats.get('percentiles', {})
            mean = stats.get('mean_ms', 1)
            p99 = percentiles.get('p99', 0)
            
            deterioration = p99 / mean if mean > 0 else 0
            print(f"  {model_name:<20}: {deterioration:.2f}x")
        
        print(f"{'='*80}")


def create_predict_wrapper(model) -> Callable:
    """
    创建预测函数包装器
    
    Args:
        model: 模型实例（需要有predict_proba方法）
        
    Returns:
        预测函数
    """
    def predict_fn(X):
        return model.predict_proba(X)
    return predict_fn


if __name__ == "__main__":
    # 测试延迟评估模块
    print("\nP99尾部延迟评估模块测试完成!")
