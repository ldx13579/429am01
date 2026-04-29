"""
数据生成器模块 - 生成模拟的极度不平衡信用卡交易数据
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from config import DATA_CONFIG


class CreditCardDataGenerator:
    """
    信用卡交易数据生成器
    模拟极度不平衡的欺诈检测数据
    """
    
    def __init__(self, config: dict = DATA_CONFIG):
        """
        初始化数据生成器
        
        Args:
            config: 数据配置字典
        """
        self.config = config
        self.random_state = config['random_state']
        np.random.seed(self.random_state)
        
    def generate(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        生成模拟的信用卡交易数据
        
        Returns:
            X: 特征数据框
            y: 标签序列（0=正常，1=欺诈）
        """
        n_samples = self.config['n_samples']
        fraud_ratio = self.config['fraud_ratio']
        n_features = self.config['n_features']
        n_categorical = self.config['n_categorical_features']
        
        # 计算样本数量
        n_normal = int(n_samples * (1 - fraud_ratio))
        n_fraud = n_samples - n_normal
        
        # 生成正常交易数据
        X_normal = self._generate_normal_transactions(n_normal, n_features)
        y_normal = np.zeros(n_normal, dtype=int)
        
        # 生成欺诈交易数据
        X_fraud = self._generate_fraud_transactions(n_fraud, n_features)
        y_fraud = np.ones(n_fraud, dtype=int)
        
        # 合并数据
        X = pd.concat([X_normal, X_fraud], ignore_index=True)
        y = pd.Series(np.concatenate([y_normal, y_fraud]), name='is_fraud')
        
        # 添加类别特征
        if n_categorical > 0:
            X = self._add_categorical_features(X, n_categorical)
        
        # 添加时间戳和交易金额
        X = self._add_temporal_features(X)
        
        # 打乱数据
        shuffle_idx = np.random.permutation(len(X))
        X = X.iloc[shuffle_idx].reset_index(drop=True)
        y = y.iloc[shuffle_idx].reset_index(drop=True)
        
        print(f"数据生成完成:")
        print(f"  总样本数: {len(X)}")
        print(f"  正常样本: {n_normal} ({(1-fraud_ratio)*100:.2f}%)")
        print(f"  欺诈样本: {n_fraud} ({fraud_ratio*100:.3f}%)")
        print(f"  特征数量: {X.shape[1]}")
        
        return X, y
    
    def _generate_normal_transactions(self, n_samples: int, n_features: int) -> pd.DataFrame:
        """
        生成正常交易数据（多变量正态分布）
        
        Args:
            n_samples: 样本数量
            n_features: 特征数量
            
        Returns:
            正常交易特征数据框
        """
        # 生成相关矩阵
        corr_matrix = self._generate_correlation_matrix(n_features)
        
        # 使用Cholesky分解生成相关数据
        L = np.linalg.cholesky(corr_matrix)
        X = np.random.randn(n_samples, n_features) @ L
        
        # 转换为DataFrame
        columns = [f'V{i+1}' for i in range(n_features)]
        return pd.DataFrame(X, columns=columns)
    
    def _generate_fraud_transactions(self, n_samples: int, n_features: int) -> pd.DataFrame:
        """
        生成欺诈交易数据（不同的分布模式）
        
        Args:
            n_samples: 样本数量
            n_features: 特征数量
            
        Returns:
            欺诈交易特征数据框
        """
        # 欺诈交易有不同的分布特征
        # 某些特征会有明显的偏移
        X = np.random.randn(n_samples, n_features)
        
        # 对特定特征添加偏移（模拟欺诈模式）
        shift_features = np.random.choice(n_features, size=n_features//3, replace=False)
        for feat in shift_features:
            X[:, feat] += np.random.choice([-2, 2]) * np.random.uniform(0.5, 1.5)
        
        # 添加一些异常值
        outliers_idx = np.random.choice(n_samples, size=n_samples//10, replace=False)
        X[outliers_idx] *= 3
        
        columns = [f'V{i+1}' for i in range(n_features)]
        return pd.DataFrame(X, columns=columns)
    
    def _generate_correlation_matrix(self, n_features: int) -> np.ndarray:
        """
        生成相关矩阵（模拟真实交易数据的特征相关性）
        
        Args:
            n_features: 特征数量
            
        Returns:
            相关矩阵
        """
        # 创建随机相关矩阵
        A = np.random.rand(n_features, n_features)
        A = (A + A.T) / 2  # 对称
        np.fill_diagonal(A, 1.0)  # 对角线为1
        
        # 确保正定性
        eig_vals = np.linalg.eigvalsh(A)
        min_eig = eig_vals.min()
        if min_eig < 0:
            A += np.eye(n_features) * (abs(min_eig) + 0.1)
        
        return A
    
    def _add_categorical_features(self, X: pd.DataFrame, n_categorical: int) -> pd.DataFrame:
        """
        添加高维类别特征
        
        Args:
            X: 原始特征数据框
            n_categorical: 类别特征数量
            
        Returns:
            添加了类别特征的数据框
        """
        cardinality = self.config['categorical_cardinality']
        
        for i in range(n_categorical):
            # 生成具有不同频率分布的类别值
            if i == 0:
                # 商户ID：长尾分布
                X[f'merchant_id_{i+1}'] = self._generate_long_tail_categories(len(X), cardinality)
            elif i == 1:
                # 交易类型：少数类别占多数
                X[f'transaction_type_{i+1}'] = self._generate_biased_categories(len(X), cardinality)
            else:
                # 其他类别：均匀分布
                X[f'category_{i+1}'] = np.random.randint(0, cardinality, size=len(X))
        
        return X
    
    def _generate_long_tail_categories(self, n_samples: int, cardinality: int) -> np.ndarray:
        """
        生成长尾分布的类别值
        
        Args:
            n_samples: 样本数量
            cardinality: 类别数量
            
        Returns:
            类别数组
        """
        # 使用Zipf分布模拟长尾
        zipf_alpha = 1.5
        categories = np.random.zipf(zipf_alpha, size=n_samples) - 1
        
        # 限制在cardinality范围内
        categories = np.clip(categories, 0, cardinality - 1)
        return categories
    
    def _generate_biased_categories(self, n_samples: int, cardinality: int) -> np.ndarray:
        """
        生成有偏分布的类别值（少数类别占多数）
        
        Args:
            n_samples: 样本数量
            cardinality: 类别数量
            
        Returns:
            类别数组
        """
        n_dominant = min(5, cardinality)
        dominant_probs = [0.3, 0.25, 0.2, 0.15, 0.05][:n_dominant]
        dominant_probs = np.array(dominant_probs) / sum(dominant_probs)
        
        remaining_probs = np.ones(cardinality - n_dominant) * (0.05 / (cardinality - n_dominant))
        all_probs = np.concatenate([dominant_probs, remaining_probs])
        
        categories = np.random.choice(cardinality, size=n_samples, p=all_probs)
        return categories
    
    def _add_temporal_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        添加时间特征和交易金额
        
        Args:
            X: 原始特征数据框
            
        Returns:
            添加了时间特征的数据框
        """
        n_samples = len(X)
        
        # 时间戳（秒级）
        timestamps = np.sort(np.random.uniform(0, 3600*24*7, size=n_samples))
        X['timestamp'] = timestamps
        
        # 交易金额（对数正态分布）
        X['amount'] = np.exp(np.random.normal(4, 1.5, size=n_samples))
        
        # 时间特征（小时、星期）
        X['hour'] = (timestamps / 3600).astype(int) % 24
        X['day_of_week'] = (timestamps / 3600 / 24).astype(int) % 7
        
        return X


class StreamingDataGenerator:
    """
    流式数据生成器
    模拟实时交易数据流
    """
    
    def __init__(self, base_data: Tuple[pd.DataFrame, pd.Series], 
                 batch_size: int = 1000, config: dict = DATA_CONFIG):
        """
        初始化流式数据生成器
        
        Args:
            base_data: 基础数据（X, y）
            batch_size: 每批次数据量
            config: 配置字典
        """
        self.X, self.y = base_data
        self.batch_size = batch_size
        self.config = config
        self.current_index = 0
        
    def __iter__(self):
        return self
    
    def __next__(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        获取下一批数据
        
        Returns:
            (X_batch, y_batch) 数据批次
        """
        if self.current_index >= len(self.X):
            self.current_index = 0
            raise StopIteration
        
        end_idx = min(self.current_index + self.batch_size, len(self.X))
        X_batch = self.X.iloc[self.current_index:end_idx].reset_index(drop=True)
        y_batch = self.y.iloc[self.current_index:end_idx].reset_index(drop=True)
        
        self.current_index = end_idx
        return X_batch, y_batch
    
    def get_batch(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        获取一批数据（非迭代器方式）
        
        Returns:
            (X_batch, y_batch) 数据批次
        """
        try:
            return self.__next__()
        except StopIteration:
            return self.__next__()


if __name__ == "__main__":
    # 测试数据生成器
    generator = CreditCardDataGenerator()
    X, y = generator.generate()
    
    print("\n数据前5行:")
    print(X.head())
    
    print("\n标签分布:")
    print(y.value_counts())
