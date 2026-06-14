"""
负载预测模块 - 数据预处理
从Prometheus读取时序负载数据，完成异常值剔除、缺失值插值、数据归一化、时序样本构建与数据集划分
"""
import numpy as np
import pandas as pd
import requests
import logging
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """负载数据预处理器"""

    def __init__(self, prometheus_url: str = "http://prometheus:9090"):
        self.prometheus_url = prometheus_url
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaler_fitted = False

    def fetch_metrics_range(
        self,
        query: str,
        start_time: str,
        end_time: str,
        step: str = "15s",
    ) -> pd.DataFrame:
        """从Prometheus API获取范围查询数据，返回DataFrame"""
        url = f"{self.prometheus_url}/api/v1/query_range"
        params = {
            "query": query,
            "start": start_time,
            "end": end_time,
            "step": step,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "success":
                logger.error("查询失败: %s", data.get("error"))
                return pd.DataFrame()

            result = data.get("data", {}).get("result", [])
            if not result:
                return pd.DataFrame()

            # 将Prometheus返回的时序数据转为DataFrame
            records = []
            for series in result:
                labels = series.get("metric", {})
                values = series.get("values", [])
                for ts, val in values:
                    records.append({
                        "timestamp": pd.to_datetime(float(ts), unit="s"),
                        "value": float(val),
                        **labels,
                    })
            df = pd.DataFrame(records)
            return df
        except Exception as e:
            logger.error("获取指标数据异常: %s", e)
            return pd.DataFrame()

    def remove_outliers(
        self,
        df: pd.DataFrame,
        column: str = "value",
        method: str = "iqr",
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        """异常值剔除，支持IQR和Z-Score方法"""
        if df.empty or column not in df.columns:
            return df

        df_clean = df.copy()

        if method == "iqr":
            Q1 = df_clean[column].quantile(0.25)
            Q3 = df_clean[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_clean = df_clean[
                (df_clean[column] >= lower_bound) & (df_clean[column] <= upper_bound)
            ]
        elif method == "zscore":
            mean = df_clean[column].mean()
            std = df_clean[column].std()
            if std > 0:
                z_scores = (df_clean[column] - mean).abs() / std
                df_clean = df_clean[z_scores <= threshold]

        removed = len(df) - len(df_clean)
        if removed > 0:
            logger.info("异常值剔除: 移除 %d 条记录 (方法=%s)", removed, method)
        return df_clean

    def interpolate_missing(
        self,
        df: pd.DataFrame,
        column: str = "value",
        method: str = "linear",
    ) -> pd.DataFrame:
        """缺失值插值"""
        if df.empty:
            return df

        df_filled = df.copy()
        missing_count = df_filled[column].isna().sum()
        if missing_count > 0:
            df_filled[column] = df_filled[column].interpolate(method=method)
            # 前后填充边界缺失值
            df_filled[column] = df_filled[column].fillna(method="bfill").fillna(method="ffill")
            logger.info("缺失值插值: 填充 %d 条记录 (方法=%s)", missing_count, method)
        return df_filled

    def normalize(
        self,
        data: np.ndarray,
        fit: bool = True,
        scaler_path: Optional[str] = None,
    ) -> np.ndarray:
        """数据归一化（MinMax缩放至[0,1]）"""
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)

        if fit:
            normalized = self.scaler.fit_transform(data)
            self.scaler_fitted = True
            if scaler_path:
                os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
                joblib.dump(self.scaler, scaler_path)
                logger.info("归一化模型已保存: %s", scaler_path)
        else:
            if not self.scaler_fitted and scaler_path and os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                self.scaler_fitted = True
            normalized = self.scaler.transform(data)

        return normalized

    def inverse_normalize(self, data: np.ndarray) -> np.ndarray:
        """反归一化"""
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
        return self.scaler.inverse_transform(data)

    def build_time_series_samples(
        self,
        data: np.ndarray,
        lookback: int = 60,
        horizon: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """构建时序样本，X为lookback窗口，y为horizon预测窗口"""
        X, y = [], []
        for i in range(len(data) - lookback - horizon + 1):
            X.append(data[i : i + lookback])
            y.append(data[i + lookback : i + lookback + horizon])
        return np.array(X), np.array(y)

    def split_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
    ) -> Dict[str, np.ndarray]:
        """划分训练集、验证集、测试集"""
        total = len(X)
        train_end = int(total * train_ratio)
        val_end = int(total * (train_ratio + val_ratio))

        return {
            "X_train": X[:train_end],
            "y_train": y[:train_end],
            "X_val": X[train_end:val_end],
            "y_val": y[train_end:val_end],
            "X_test": X[val_end:],
            "y_test": y[val_end:],
        }

    def preprocess_pipeline(
        self,
        query: str,
        start_time: str,
        end_time: str,
        step: str = "15s",
        lookback: int = 60,
        horizon: int = 10,
        outlier_method: str = "iqr",
        interpolate_method: str = "linear",
        scaler_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """完整数据预处理流水线"""
        # 1. 获取原始数据
        df = self.fetch_metrics_range(query, start_time, end_time, step)
        if df.empty:
            logger.error("未获取到数据")
            return {}

        # 2. 异常值剔除
        df = self.remove_outliers(df, method=outlier_method)

        # 3. 缺失值插值
        df = self.interpolate_missing(df, method=interpolate_method)

        # 4. 数据归一化
        values = df["value"].values
        normalized = self.normalize(values, fit=True, scaler_path=scaler_path)

        # 5. 构建时序样本
        X, y = self.build_time_series_samples(normalized, lookback, horizon)

        # 6. 划分数据集
        datasets = self.split_dataset(X, y)

        logger.info(
            "预处理完成: 训练集=%d, 验证集=%d, 测试集=%d",
            len(datasets["X_train"]),
            len(datasets["X_val"]),
            len(datasets["X_test"]),
        )
        return datasets
