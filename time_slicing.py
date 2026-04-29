"""
时间切片数据处理模块 - 对抗验证集成的时间切片数据处理
支持按时间段拆分数据，模拟欺诈模式漂移
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional, Callable
from collections import OrderedDict
import logging
from config import DATA_CONFIG

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TimeSliceSplitter:
    """
    时间切片分割器
    将全量数据按时间拆分为多个时段，用于对抗验证集成
    """
    
    def __init__(self, 
                 n_time_slices: int = 5,
                 time_column: str = 'timestamp',
                 slice_method: str = 'equal_duration',
                 simulate_drift: bool = True,
                 drift_intensity: float = 0.3,
                 random_state: int = 42):
        """
        初始化时间切片分割器
        
        Args:
            n_time_slices: 时间片数量
            time_column: 时间列名
            slice_method: 切片方法 ('equal_duration', 'equal_samples', 'custom')
            simulate_drift: 是否模拟欺诈模式漂移
            drift_intensity: 漂移强度 (0.0-1.0)
            random_state: 随机种子
        """
        self.n_time_slices = n_time_slices
        self.time_column = time_column
        self.slice_method = slice_method
        self.simulate_drift = simulate_drift
        self.drift_intensity = drift_intensity
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        # 存储各时间片信息
        self.time_slices: OrderedDict = OrderedDict()
        self.slice_boundaries: List[Tuple[float, float]] = []
        
        logger.info(f"时间切片分割器初始化:")
        logger.info(f"  时间片数量: {n_time_slices}")
        logger.info(f"  切片方法: {slice_method}")
        logger.info(f"  模拟漂移: {simulate_drift}")
        logger.info(f"  漂移强度: {drift_intensity}")
    
    def split_by_equal_duration(self, X: pd.DataFrame, y: pd.Series) -> OrderedDict:
        """
        按等时长分割
        
        Args:
            X: 特征数据框
            y: 标签
            
        Returns:
            有序字典，键为时间片索引，值为(X_slice, y_slice)
        """
        timestamps = X[self.time_column].values
        min_time = timestamps.min()
        max_time = timestamps.max()
        
        # 计算每个时间片的时长
        total_duration = max_time - min_time
        slice_duration = total_duration / self.n_time_slices
        
        logger.info(f"\n按等时长分割:")
        logger.info(f"  总时长: {total_duration:.2f} 秒")
        logger.info(f"  每片时长: {slice_duration:.2f} 秒")
        
        # 划分每个时间片
        for i in range(self.n_time_slices):
            slice_start = min_time + i * slice_duration
            slice_end = min_time + (i + 1) * slice_duration
            
            # 最后一个时间片包含所有剩余数据
            if i == self.n_time_slices - 1:
                slice_end = max_time + 1  # 加1确保包含最大值
            
            # 选择该时间片的数据
            mask = (timestamps >= slice_start) & (timestamps < slice_end)
            
            X_slice = X[mask].reset_index(drop=True)
            y_slice = y[mask].reset_index(drop=True)
            
            # 模拟欺诈模式漂移
            if self.simulate_drift and i > 0:
                X_slice, y_slice = self._simulate_drift(X_slice, y_slice, slice_index=i)
            
            self.time_slices[i] = (X_slice, y_slice)
            self.slice_boundaries.append((slice_start, slice_end))
            
            n_positive = np.sum(y_slice == 1)
            n_negative = np.sum(y_slice == 0)
            
            logger.info(f"\n时间片 {i+1}:")
            logger.info(f"  时间范围: [{slice_start:.2f}, {slice_end:.2f})")
            logger.info(f"  样本数: {len(X_slice)}")
            logger.info(f"  正样本: {n_positive}, 负样本: {n_negative}")
            logger.info(f"  欺诈比例: {n_positive/(len(X_slice)+1e-10)*100:.3f}%")
        
        return self.time_slices
    
    def split_by_equal_samples(self, X: pd.DataFrame, y: pd.Series) -> OrderedDict:
        """
        按等样本量分割
        
        Args:
            X: 特征数据框
            y: 标签
            
        Returns:
            有序字典，键为时间片索引，值为(X_slice, y_slice)
        """
        # 按时间排序
        sorted_indices = X[self.time_column].sort_values().index
        X_sorted = X.loc[sorted_indices].reset_index(drop=True)
        y_sorted = y.loc[sorted_indices].reset_index(drop=True)
        
        n_samples = len(X_sorted)
        samples_per_slice = n_samples // self.n_time_slices
        
        logger.info(f"\n按等样本量分割:")
        logger.info(f"  总样本数: {n_samples}")
        logger.info(f"  每片样本数: ~{samples_per_slice}")
        
        # 划分每个时间片
        for i in range(self.n_time_slices):
            start_idx = i * samples_per_slice
            if i == self.n_time_slices - 1:
                end_idx = n_samples  # 最后一个时间片包含所有剩余
            else:
                end_idx = (i + 1) * samples_per_slice
            
            X_slice = X_sorted.iloc[start_idx:end_idx].reset_index(drop=True)
            y_slice = y_sorted.iloc[start_idx:end_idx].reset_index(drop=True)
            
            # 获取时间边界
            timestamps = X_slice[self.time_column].values
            slice_start = timestamps.min()
            slice_end = timestamps.max()
            
            # 模拟欺诈模式漂移
            if self.simulate_drift and i > 0:
                X_slice, y_slice = self._simulate_drift(X_slice, y_slice, slice_index=i)
            
            self.time_slices[i] = (X_slice, y_slice)
            self.slice_boundaries.append((slice_start, slice_end))
            
            n_positive = np.sum(y_slice == 1)
            n_negative = np.sum(y_slice == 0)
            
            logger.info(f"\n时间片 {i+1}:")
            logger.info(f"  样本索引: [{start_idx}, {end_idx})")
            logger.info(f"  时间范围: [{slice_start:.2f}, {slice_end:.2f}]")
            logger.info(f"  样本数: {len(X_slice)}")
            logger.info(f"  正样本: {n_positive}, 负样本: {n_negative}")
            logger.info(f"  欺诈比例: {n_positive/(len(X_slice)+1e-10)*100:.3f}%")
        
        return self.time_slices
    
    def _simulate_drift(self, X: pd.DataFrame, y: pd.Series, 
                         slice_index: int) -> Tuple[pd.DataFrame, pd.Series]:
        """
        模拟欺诈模式漂移
        
        漂移类型：
        1. 特征分布漂移：欺诈样本的特征分布随时间变化
        2. 欺诈比例漂移：欺诈样本比例随时间变化
        3. 新欺诈模式：引入新的欺诈模式
        
        Args:
            X: 特征数据框
            y: 标签
            slice_index: 时间片索引
            
        Returns:
            (X_drifted, y_drifted) 漂移后的数据
        """
        X_drifted = X.copy()
        y_drifted = y.copy()
        
        # 获取欺诈样本索引
        fraud_indices = np.where(y_drifted == 1)[0]
        normal_indices = np.where(y_drifted == 0)[0]
        
        if len(fraud_indices) == 0:
            return X_drifted, y_drifted
        
        # 漂移强度随时间片增加
        current_drift = self.drift_intensity * (slice_index / self.n_time_slices)
        
        logger.info(f"  [漂移模拟] 时间片 {slice_index+1}, 漂移强度: {current_drift:.2f}")
        
        # 1. 特征分布漂移：修改欺诈样本的特征
        numeric_cols = X_drifted.select_dtypes(include=[np.number]).columns.tolist()
        if self.time_column in numeric_cols:
            numeric_cols.remove(self.time_column)
        
        # 选择部分特征进行漂移
        n_drift_features = max(1, int(len(numeric_cols) * current_drift))
        drift_features = np.random.choice(numeric_cols, size=n_drift_features, replace=False)
        
        for feat in drift_features:
            # 对欺诈样本添加偏移
            shift = np.random.choice([-1, 1]) * current_drift * np.random.uniform(0.5, 2.0)
            X_drifted.loc[fraud_indices, feat] += shift
        
        # 2. 欺诈比例漂移：调整欺诈样本比例
        # 后期时间片可能有更高或更低的欺诈比例
        if slice_index > self.n_time_slices // 2:
            # 后期：可能出现新的欺诈浪潮或欺诈减少
            drift_direction = np.random.choice([-1, 1])
            ratio_change = current_drift * 0.5
            
            if drift_direction == 1 and len(fraud_indices) > 0:
                # 增加欺诈样本（通过复制现有欺诈样本）
                n_new_fraud = int(len(fraud_indices) * ratio_change)
                if n_new_fraud > 0:
                    new_fraud_idx = np.random.choice(fraud_indices, size=n_new_fraud, replace=True)
                    X_new_fraud = X_drifted.iloc[new_fraud_idx].copy()
                    y_new_fraud = pd.Series([1] * n_new_fraud, name=y_drifted.name)
                    
                    X_drifted = pd.concat([X_drifted, X_new_fraud], ignore_index=True)
                    y_drifted = pd.concat([y_drifted, y_new_fraud], ignore_index=True)
        
        # 3. 新欺诈模式：修改部分欺诈样本的模式
        if slice_index >= 2 and current_drift > 0.1:
            # 选择部分欺诈样本应用新模式
            n_new_pattern = int(len(fraud_indices) * current_drift * 0.3)
            if n_new_pattern > 0:
                new_pattern_idx = np.random.choice(fraud_indices, size=n_new_pattern, replace=False)
                
                # 对这些样本应用不同的特征变换
                for feat in numeric_cols[:3]:  # 只修改前几个特征
                    X_drifted.loc[new_pattern_idx, feat] *= np.random.uniform(1.5, 3.0)
        
        return X_drifted, y_drifted
    
    def split(self, X: pd.DataFrame, y: pd.Series) -> OrderedDict:
        """
        根据配置的方法分割数据
        
        Args:
            X: 特征数据框
            y: 标签
            
        Returns:
            有序字典，键为时间片索引，值为(X_slice, y_slice)
        """
        logger.info("\n" + "="*60)
        logger.info("开始时间切片分割")
        logger.info("="*60)
        
        if self.slice_method == 'equal_duration':
            return self.split_by_equal_duration(X, y)
        elif self.slice_method == 'equal_samples':
            return self.split_by_equal_samples(X, y)
        else:
            raise ValueError(f"未知的切片方法: {self.slice_method}")
    
    def get_slice(self, index: int) -> Tuple[pd.DataFrame, pd.Series]:
        """
        获取指定时间片的数据
        
        Args:
            index: 时间片索引
            
        Returns:
            (X_slice, y_slice)
        """
        if index not in self.time_slices:
            raise IndexError(f"时间片索引 {index} 不存在")
        return self.time_slices[index]
    
    def get_slice_count(self) -> int:
        """
        获取时间片数量
        
        Returns:
            时间片数量
        """
        return len(self.time_slices)
    
    def get_train_val_splits(self, 
                             val_slice_index: int = -1) -> Tuple[OrderedDict, Tuple[pd.DataFrame, pd.Series]]:
        """
        获取训练-验证划分
        默认使用最后一个时间片作为验证集，其他作为训练集
        
        Args:
            val_slice_index: 验证集时间片索引，-1表示最后一个
            
        Returns:
            (train_slices, (X_val, y_val))
        """
        if val_slice_index == -1:
            val_slice_index = len(self.time_slices) - 1
        
        # 训练集：除验证集外的所有时间片
        train_slices = OrderedDict()
        X_val, y_val = None, None
        
        for idx, (X_slice, y_slice) in self.time_slices.items():
            if idx == val_slice_index:
                X_val = X_slice
                y_val = y_slice
            else:
                train_slices[idx] = (X_slice, y_slice)
        
        logger.info(f"\n训练-验证划分:")
        logger.info(f"  训练时间片: {list(train_slices.keys())}")
        logger.info(f"  验证时间片: {val_slice_index}")
        logger.info(f"  验证集样本数: {len(X_val)}")
        
        return train_slices, (X_val, y_val)


class AdversarialValidator:
    """
    对抗验证器
    检测不同时间片之间的分布差异，用于模型选择和融合权重
    """
    
    def __init__(self, random_state: int = 42):
        """
        初始化对抗验证器
        
        Args:
            random_state: 随机种子
        """
        self.random_state = random_state
        self.drift_scores: Dict[str, float] = {}
        
    def calculate_drift_score(self, X_source: np.ndarray, X_target: np.ndarray) -> float:
        """
        计算两个数据集之间的分布漂移分数
        
        使用简单的对抗验证方法：训练分类器区分源数据和目标数据，
        AUC越高表示分布差异越大
        
        Args:
            X_source: 源数据
            X_target: 目标数据
            
        Returns:
            漂移分数 (0-1，越高表示差异越大)
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler
        
        # 准备数据
        n_source = len(X_source)
        n_target = len(X_target)
        
        # 合并数据
        X_combined = np.vstack([X_source, X_target])
        y_combined = np.array([0] * n_source + [1] * n_target)
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_combined)
        
        # 训练分类器
        clf = LogisticRegression(
            C=1.0, 
            max_iter=1000, 
            random_state=self.random_state
        )
        clf.fit(X_scaled, y_combined)
        
        # 预测概率
        y_prob = clf.predict_proba(X_scaled)[:, 1]
        
        # 计算AUC作为漂移分数
        auc = roc_auc_score(y_combined, y_prob)
        
        # 转换为0-1范围，0.5表示无差异，1表示完全可区分
        drift_score = abs(auc - 0.5) * 2
        
        return drift_score
    
    def calculate_slice_drifts(self, time_slices: OrderedDict, 
                                feature_pipeline) -> Dict[Tuple[int, int], float]:
        """
        计算所有时间片之间的漂移分数
        
        Args:
            time_slices: 时间片数据字典
            feature_pipeline: 特征处理管道
            
        Returns:
            漂移分数字典，键为(源时间片, 目标时间片)
        """
        drift_matrix = {}
        slice_indices = list(time_slices.keys())
        
        logger.info("\n计算时间片之间的分布漂移...")
        
        for i, source_idx in enumerate(slice_indices):
            for j, target_idx in enumerate(slice_indices):
                if i == j:
                    drift_matrix[(source_idx, target_idx)] = 0.0
                    continue
                
                # 获取数据
                X_source_raw, _ = time_slices[source_idx]
                X_target_raw, _ = time_slices[target_idx]
                
                # 特征处理
                X_source = feature_pipeline.transform(X_source_raw)
                X_target = feature_pipeline.transform(X_target_raw)
                
                # 计算漂移分数
                drift_score = self.calculate_drift_score(X_source, X_target)
                drift_matrix[(source_idx, target_idx)] = drift_score
                
                logger.info(f"  时间片 {source_idx+1} -> 时间片 {target_idx+1}: "
                           f"漂移分数 = {drift_score:.4f}")
        
        return drift_matrix
    
    def calculate_weights_from_drift(self, 
                                       drift_matrix: Dict[Tuple[int, int], float],
                                       target_slice: int,
                                       n_slices: int) -> np.ndarray:
        """
        根据漂移分数计算模型融合权重
        
        与目标时间片漂移越小的模型，权重越高
        
        Args:
            drift_matrix: 漂移分数矩阵
            target_slice: 目标时间片索引
            n_slices: 总时间片数量
            
        Returns:
            权重数组
        """
        weights = np.zeros(n_slices)
        
        for i in range(n_slices):
            if i == target_slice:
                weights[i] = 0.0  # 目标时间片不用于训练
            else:
                # 获取该时间片到目标时间片的漂移分数
                drift = drift_matrix.get((i, target_slice), 0.5)
                
                # 漂移越小，权重越高
                # 使用指数衰减：权重 = exp(-drift * 2)
                weight = np.exp(-drift * 2)
                weights[i] = weight
        
        # 归一化
        if weights.sum() > 0:
            weights = weights / weights.sum()
        
        logger.info(f"\n根据漂移计算的融合权重:")
        for i in range(n_slices):
            if weights[i] > 0:
                logger.info(f"  时间片 {i+1}: 权重 = {weights[i]:.4f}")
        
        return weights


if __name__ == "__main__":
    # 测试时间切片分割器
    from data_generator import CreditCardDataGenerator
    
    # 生成数据
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    # 创建时间切片分割器
    splitter = TimeSliceSplitter(
        n_time_slices=5,
        time_column='timestamp',
        slice_method='equal_samples',
        simulate_drift=True,
        drift_intensity=0.3
    )
    
    # 分割数据
    time_slices = splitter.split(X, y)
    
    # 获取训练-验证划分
    train_slices, (X_val, y_val) = splitter.get_train_val_splits()
    
    print(f"\n训练时间片数量: {len(train_slices)}")
    print(f"验证集样本数: {len(X_val)}")
