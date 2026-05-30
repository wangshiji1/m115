import pandas as pd
import numpy as np
from typing import Any, Dict, Tuple
from ..task_base import TaskBase


class NumericalComputationTask(TaskBase):
    def __init__(self, name: str, params: Dict[str, Any] = None):
        super().__init__(name, params)
        self.params.setdefault("operations", ["sum", "mean", "std", "correlation"])
        self.params.setdefault("target_columns", None)
        self.params.setdefault("matrix_operations", True)

    def get_stages(self) -> list:
        return ["descriptive_stats", "correlation_analysis", "matrix_operations", "aggregation"]

    def _stage_descriptive_stats(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        if input_data is None:
            input_data = pd.DataFrame(np.random.randn(1000, 5), columns=[f"col_{i}" for i in range(5)])
        df = input_data.copy()
        target_cols = self.params["target_columns"] or df.select_dtypes(include=[np.number]).columns.tolist()
        
        stats = {}
        ops = self.params["operations"]
        
        for col in target_cols:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                col_stats = {}
                if "sum" in ops:
                    col_stats["sum"] = float(df[col].sum())
                if "mean" in ops:
                    col_stats["mean"] = float(df[col].mean())
                if "median" in ops:
                    col_stats["median"] = float(df[col].median())
                if "std" in ops:
                    col_stats["std"] = float(df[col].std())
                if "min" in ops:
                    col_stats["min"] = float(df[col].min())
                if "max" in ops:
                    col_stats["max"] = float(df[col].max())
                if col_stats:
                    stats[col] = col_stats
        
        metrics = {
            "columns_analyzed": len(stats),
            "operations_performed": [op for op in ops if op in ["sum", "mean", "median", "std", "min", "max"]]
        }
        return {"data": df, "stats": stats}, metrics

    def _stage_correlation_analysis(self, input_data: Dict) -> Tuple[Any, Dict]:
        df = input_data["data"]
        stats = input_data.get("stats", {})
        
        if "correlation" not in self.params["operations"]:
            return {"data": df, "stats": stats, "correlation": None}, {"correlation_computed": False}
        
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:
                    high_corr_pairs.append({
                        "col1": corr_matrix.columns[i],
                        "col2": corr_matrix.columns[j],
                        "correlation": float(corr_value)
                    })
        
        metrics = {
            "correlation_matrix_shape": corr_matrix.shape,
            "high_correlation_pairs": len(high_corr_pairs)
        }
        
        return {
            "data": df,
            "stats": stats,
            "correlation_matrix": corr_matrix.to_dict(),
            "high_correlation_pairs": high_corr_pairs
        }, metrics

    def _stage_matrix_operations(self, input_data: Dict) -> Tuple[Any, Dict]:
        df = input_data["data"]
        
        if not self.params["matrix_operations"]:
            return input_data, {"matrix_operations_performed": False}
        
        numeric_df = df.select_dtypes(include=[np.number]).values
        
        try:
            cov_matrix = np.cov(numeric_df, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
            
            sorted_indices = np.argsort(eigenvalues)[::-1]
            sorted_eigenvalues = eigenvalues[sorted_indices]
            
            explained_variance_ratio = sorted_eigenvalues / sorted_eigenvalues.sum()
            cumulative_variance = np.cumsum(explained_variance_ratio)
            
            metrics = {
                "covariance_matrix_shape": cov_matrix.shape,
                "eigenvalues_count": len(eigenvalues),
                "explained_variance_top3": explained_variance_ratio[:3].tolist(),
                "cumulative_variance_95pc": int(np.argmax(cumulative_variance >= 0.95) + 1)
            }
            
            input_data["pca_results"] = {
                "eigenvalues": sorted_eigenvalues.tolist(),
                "explained_variance_ratio": explained_variance_ratio.tolist(),
                "cumulative_variance": cumulative_variance.tolist()
            }
            
        except Exception as e:
            metrics = {"matrix_operations_error": str(e)}
        
        return input_data, metrics

    def _stage_aggregation(self, input_data: Dict) -> Tuple[Any, Dict]:
        df = input_data["data"]
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        aggregates = {}
        for col in numeric_cols:
            col_agg = {
                "total": float(df[col].sum()),
                "average": float(df[col].mean()),
                "range": float(df[col].max() - df[col].min())
            }
            aggregates[col] = col_agg
        
        input_data["aggregates"] = aggregates
        
        metrics = {
            "aggregated_columns": len(aggregates),
            "total_values_computed": len(aggregates) * 3
        }
        
        return input_data, metrics
