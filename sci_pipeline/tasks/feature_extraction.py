import pandas as pd
import numpy as np
from typing import Any, Dict, Tuple
from ..task_base import TaskBase


class FeatureExtractionTask(TaskBase):
    def __init__(self, name: str, params: Dict[str, Any] = None):
        super().__init__(name, params)
        self.params.setdefault("stat_features", True)
        self.params.setdefault("polynomial_features", True)
        self.params.setdefault("poly_degree", 2)
        self.params.setdefault("rolling_features", False)
        self.params.setdefault("window_size", 5)

    def get_stages(self) -> list:
        return ["statistical_features", "polynomial_features", "interaction_features", "rolling_features"]

    def _stage_statistical_features(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        if input_data is None:
            input_data = pd.DataFrame(np.random.randn(1000, 5), columns=[f"col_{i}" for i in range(5)])
        df = input_data.copy()
        
        if not self.params["stat_features"]:
            return df, {"features_added": 0}
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        features_added = 0
        
        for col in numeric_cols:
            df[f"{col}_mean"] = df[col].mean()
            df[f"{col}_std"] = df[col].std()
            df[f"{col}_var"] = df[col].var()
            df[f"{col}_skew"] = df[col].skew()
            df[f"{col}_kurt"] = df[col].kurtosis()
            features_added += 5
        
        metrics = {
            "statistical_features_added": features_added,
            "total_columns": len(df.columns)
        }
        return df, metrics

    def _stage_polynomial_features(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()
        
        if not self.params["polynomial_features"]:
            return df, {"features_added": 0}
        
        degree = self.params["poly_degree"]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        features_added = 0
        
        for col in numeric_cols:
            for d in range(2, degree + 1):
                df[f"{col}_pow{d}"] = df[col] ** d
                features_added += 1
        
        metrics = {
            "polynomial_features_added": features_added,
            "polynomial_degree": degree,
            "total_columns": len(df.columns)
        }
        return df, metrics

    def _stage_interaction_features(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        features_added = 0
        
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                col1, col2 = numeric_cols[i], numeric_cols[j]
                df[f"{col1}_x_{col2}"] = df[col1] * df[col2]
                df[f"{col1}_plus_{col2}"] = df[col1] + df[col2]
                features_added += 2
        
        metrics = {
            "interaction_features_added": features_added,
            "total_columns": len(df.columns)
        }
        return df, metrics

    def _stage_rolling_features(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()
        
        if not self.params["rolling_features"]:
            return df, {"features_added": 0}
        
        window = self.params["window_size"]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        features_added = 0
        
        for col in numeric_cols:
            df[f"{col}_rolling_mean_{window}"] = df[col].rolling(window=window).mean()
            df[f"{col}_rolling_std_{window}"] = df[col].rolling(window=window).std()
            df[f"{col}_rolling_max_{window}"] = df[col].rolling(window=window).max()
            df[f"{col}_rolling_min_{window}"] = df[col].rolling(window=window).min()
            features_added += 4
        
        df = df.dropna()
        
        metrics = {
            "rolling_features_added": features_added,
            "window_size": window,
            "total_columns": len(df.columns),
            "final_rows": len(df)
        }
        return df, metrics
