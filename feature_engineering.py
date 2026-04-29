"""
特征工程模块 - 滑动窗口特征提取和特征哈希
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from collections import deque
from config import FEATURE_HASH_CONFIG, DATA_CONFIG


class FeatureHasher:
    """
    特征哈希变换器
    使用哈希技巧压缩高维类别变量
    """
    
    def __init__(self, n_features: int = 64, alternate_sign: bool = True):
        """
        初始化特征哈希变换器
        
        Args:
            n_features: 哈希后的特征维度
            alternate_sign: 是否使用交替符号减少碰撞
        """
        self.n_features = n_features
        self.alternate_sign = alternate_sign
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureHasher':
        """
        拟合（特征哈希不需要拟合，直接返回）
        
        Args:
            X: 输入数据
            y: 标签（可选）
            
        Returns:
            self
        """
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        变换数据
        
        Args:
            X: 输入数据
            
        Returns:
            哈希后的特征矩阵
        """
        n_samples = len(X)
        result = np.zeros((n_samples, self.n_features), dtype=np.float64)
        
        for col_idx, col_name in enumerate(X.columns):
            values = X[col_name].values
            
            for sample_idx, val in enumerate(values):
                # 计算哈希值
                hash_val = hash(f"{col_name}={val}")
                
                # 确定桶索引
                bucket = hash_val % self.n_features
                if bucket < 0:
                    bucket += self.n_features
                
                # 交替符号（减少哈希碰撞的影响）
                if self.alternate_sign:
                    sign = 1 if hash_val >= 0 else -1
                    result[sample_idx, bucket] += sign
                else:
                    result[sample_idx, bucket] += 1
        
        return result
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """
        拟合并变换
        
        Args:
            X: 输入数据
            y: 标签（可选）
            
        Returns:
            哈希后的特征矩阵
        """
        return self.fit(X, y).transform(X)


class SlidingWindowFeatureExtractor:
    """
    滑动窗口特征提取器
    提取短期交易模式特征
    """
    
    def __init__(self, window_size: int = 100, features: List[str] = None):
        """
        初始化滑动窗口特征提取器
        
        Args:
            window_size: 滑动窗口大小
            features: 需要提取统计特征的列名列表
        """
        self.window_size = window_size
        self.features = features or ['amount']
        
        # 滑动窗口缓冲区
        self.buffers: Dict[str, deque] = {
            feat: deque(maxlen=window_size) for feat in self.features
        }
        self.transaction_history: deque = deque(maxlen=window_size)
        
    def reset(self):
        """
        重置滑动窗口
        """
        for feat in self.buffers:
            self.buffers[feat].clear()
        self.transaction_history.clear()
        
    def add_transaction(self, transaction: pd.Series) -> Dict[str, float]:
        """
        添加一笔交易并提取特征
        
        Args:
            transaction: 单笔交易数据
            
        Returns:
            滑动窗口特征字典
        """
        features = {}
        
        # 更新各特征的缓冲区
        for feat in self.features:
            if feat in transaction:
                val = transaction[feat]
                self.buffers[feat].append(val)
                
                # 计算统计特征（如果缓冲区足够大）
                if len(self.buffers[feat]) > 0:
                    buffer_array = np.array(self.buffers[feat])
                    features[f'{feat}_window_mean'] = np.mean(buffer_array)
                    features[f'{feat}_window_std'] = np.std(buffer_array)
                    features[f'{feat}_window_min'] = np.min(buffer_array)
                    features[f'{feat}_window_max'] = np.max(buffer_array)
                    features[f'{feat}_window_median'] = np.median(buffer_array)
                    
                    # 当前值与窗口统计的比较
                    if len(self.buffers[feat]) > 1:
                        features[f'{feat}_z_score'] = (val - np.mean(buffer_array)) / (np.std(buffer_array) + 1e-8)
                        features[f'{feat}_ratio_to_mean'] = val / (np.mean(buffer_array) + 1e-8)
        
        # 交易频率特征
        self.transaction_history.append(transaction.get('timestamp', 0))
        if len(self.transaction_history) > 1:
            timestamps = np.array(self.transaction_history)
            time_diffs = np.diff(timestamps)
            
            features['transaction_frequency'] = len(self.transaction_history) / (timestamps[-1] - timestamps[0] + 1e-8)
            features['mean_time_between'] = np.mean(time_diffs) if len(time_diffs) > 0 else 0
            features['recent_time_diff'] = time_diffs[-1] if len(time_diffs) > 0 else 0
        
        # 窗口填充比例
        for feat in self.features:
            features[f'{feat}_window_fill_ratio'] = len(self.buffers[feat]) / self.window_size
        
        return features
    
    def extract_batch_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        批量提取滑动窗口特征
        
        Args:
            X: 交易数据框
            
        Returns:
            包含滑动窗口特征的数据框
        """
        self.reset()
        
        all_features = []
        
        for idx, row in X.iterrows():
            features = self.add_transaction(row)
            all_features.append(features)
        
        # 转换为DataFrame
        result_df = pd.DataFrame(all_features)
        
        # 填充缺失值
        result_df = result_df.fillna(0)
        
        print(f"滑动窗口特征提取完成，生成 {result_df.shape[1]} 个新特征")
        
        return result_df


class FeaturePipeline:
    """
    特征工程管道
    整合特征哈希和滑动窗口特征
    """
    
    def __init__(self, 
                 hash_config: dict = FEATURE_HASH_CONFIG,
                 window_config: dict = None):
        """
        初始化特征管道
        
        Args:
            hash_config: 特征哈希配置
            window_config: 滑动窗口配置
        """
        self.hash_config = hash_config
        self.window_config = window_config or {'window_size': DATA_CONFIG['time_window_size']}
        
        self.hasher = FeatureHasher(
            n_features=hash_config['n_features'],
            alternate_sign=hash_config['alternate_sign']
        )
        
        self.window_extractor = SlidingWindowFeatureExtractor(
            window_size=self.window_config['window_size'],
            features=['amount', 'hour']
        )
        
        # 存储列名信息
        self.categorical_columns: List[str] = []
        self.numerical_columns: List[str] = []
        
    def _identify_column_types(self, X: pd.DataFrame):
        """
        识别列类型（数值型/类别型）
        
        Args:
            X: 输入数据
        """
        self.categorical_columns = []
        self.numerical_columns = []
        
        for col in X.columns:
            # 识别类别特征（通常是整数类型且基数较大）
            if 'merchant_id' in col or 'transaction_type' in col or 'category' in col:
                self.categorical_columns.append(col)
            elif col in ['hour', 'day_of_week']:
                self.categorical_columns.append(col)
            elif col not in ['timestamp']:
                self.numerical_columns.append(col)
        
        print(f"识别到 {len(self.categorical_columns)} 个类别特征, {len(self.numerical_columns)} 个数值特征")
        
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """
        拟合并变换特征
        
        Args:
            X: 输入数据
            y: 标签（可选）
            
        Returns:
            变换后的特征矩阵
        """
        # 识别列类型
        self._identify_column_types(X)
        
        # 1. 处理数值特征
        numerical_features = X[self.numerical_columns].values
        
        # 2. 处理类别特征（特征哈希）
        if self.categorical_columns:
            categorical_hash = self.hasher.fit_transform(X[self.categorical_columns])
        else:
            categorical_hash = np.zeros((len(X), 0))
        
        # 3. 提取滑动窗口特征
        window_features_df = self.window_extractor.extract_batch_features(X)
        window_features = window_features_df.values
        
        # 4. 合并所有特征
        all_features = [numerical_features]
        if categorical_hash.shape[1] > 0:
            all_features.append(categorical_hash)
        if window_features.shape[1] > 0:
            all_features.append(window_features)
        
        result = np.hstack(all_features)
        
        print(f"特征工程完成，总特征数: {result.shape[1]}")
        print(f"  - 数值特征: {numerical_features.shape[1]}")
        print(f"  - 哈希特征: {categorical_hash.shape[1]}")
        print(f"  - 窗口特征: {window_features.shape[1]}")
        
        return result
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        变换特征（用于测试数据）
        
        Args:
            X: 输入数据
            
        Returns:
            变换后的特征矩阵
        """
        # 1. 处理数值特征
        numerical_features = X[self.numerical_columns].values
        
        # 2. 处理类别特征（特征哈希）
        if self.categorical_columns:
            categorical_hash = self.hasher.transform(X[self.categorical_columns])
        else:
            categorical_hash = np.zeros((len(X), 0))
        
        # 3. 提取滑动窗口特征
        window_features_df = self.window_extractor.extract_batch_features(X)
        window_features = window_features_df.values
        
        # 4. 合并所有特征
        all_features = [numerical_features]
        if categorical_hash.shape[1] > 0:
            all_features.append(categorical_hash)
        if window_features.shape[1] > 0:
            all_features.append(window_features)
        
        return np.hstack(all_features)


if __name__ == "__main__":
    # 测试特征工程模块
    from data_generator import CreditCardDataGenerator
    
    # 生成测试数据
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    # 测试特征管道
    pipeline = FeaturePipeline()
    X_transformed = pipeline.fit_transform(X, y)
    
    print(f"\n原始数据形状: {X.shape}")
    print(f"变换后数据形状: {X_transformed.shape}")
