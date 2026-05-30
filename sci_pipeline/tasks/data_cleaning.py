import os
import pandas as pd
import numpy as np
from typing import Any, Dict, Tuple, Optional
from ..task_base import TaskBase
from ..hdf5_io import HDF5ChunkedReader, ChunkedCSVReader, detect_file_type, create_reader


class DataCleaningTask(TaskBase):
    def __init__(self, name: str, params: Dict[str, Any] = None):
        super().__init__(name, params)
        self.params.setdefault("drop_na", True)
        self.params.setdefault("drop_duplicates", True)
        self.params.setdefault("fill_method", "mean")
        self.params.setdefault("outlier_threshold", 3.0)
        self.params.setdefault("chunk_size", 10000)
        self.params.setdefault("max_memory_mb", 512)
        self.params.setdefault("streaming", False)
        self.params.setdefault("hdf5_key", None)
        self.params.setdefault("output_path", None)

    def get_stages(self) -> list:
        if self.params.get("streaming"):
            return ["load_data_streaming", "process_streaming", "save_streaming"]
        return ["load_data", "handle_missing", "remove_duplicates", "handle_outliers", "normalize"]

    def _stage_load_data(self, input_data: Any) -> Tuple[Any, Dict]:
        if isinstance(input_data, str):
            file_type = detect_file_type(input_data)

            if file_type == "hdf5":
                reader = HDF5ChunkedReader(
                    file_path=input_data,
                    chunk_size=self.params["chunk_size"],
                    max_memory_mb=self.params["max_memory_mb"],
                    key=self.params.get("hdf5_key")
                )
                df = reader.read_all_safe()
                load_mode = "hdf5_safe"

            elif file_type == "csv":
                file_size_mb = os.path.getsize(input_data) / (1024 * 1024)
                if file_size_mb > self.params["max_memory_mb"]:
                    reader = ChunkedCSVReader(
                        file_path=input_data,
                        chunk_size=self.params["chunk_size"],
                        max_memory_mb=self.params["max_memory_mb"]
                    )
                    chunks = list(reader.iter_chunks())
                    df = pd.concat(chunks, ignore_index=True)
                    load_mode = "csv_chunked"
                else:
                    df = pd.read_csv(input_data)
                    load_mode = "csv_direct"

            elif input_data.endswith(".xlsx"):
                df = pd.read_excel(input_data)
                load_mode = "excel"
            else:
                df = pd.DataFrame()
                load_mode = "empty"
        elif isinstance(input_data, pd.DataFrame):
            df = input_data
            load_mode = "dataframe"
        else:
            df = pd.DataFrame(np.random.randn(1000, 5), columns=[f"col_{i}" for i in range(5)])
            load_mode = "generated"

        mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

        metrics = {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": int(df.isna().sum().sum()),
            "memory_mb": round(mem_mb, 2),
            "load_mode": load_mode
        }
        return df, metrics

    def _stage_load_data_streaming(self, input_data: Any) -> Tuple[Any, Dict]:
        if not isinstance(input_data, str):
            return input_data, {"mode": "passthrough"}

        file_type = detect_file_type(input_data)
        reader = create_reader(
            file_path=input_data,
            chunk_size=self.params["chunk_size"],
            max_memory_mb=self.params["max_memory_mb"],
            key=self.params.get("hdf5_key")
        )

        total_rows = 0
        sample_chunk = None
        for chunk in reader.iter_chunks():
            total_rows += len(chunk)
            if sample_chunk is None:
                sample_chunk = chunk.head(10)

        metrics = {
            "mode": "streaming",
            "file_type": file_type,
            "total_rows_estimated": total_rows,
            "sample_columns": list(sample_chunk.columns) if sample_chunk is not None else []
        }
        return {"file_path": input_data, "reader_config": dict(self.params)}, metrics

    def _stage_process_streaming(self, input_data: Any) -> Tuple[Any, Dict]:
        if not isinstance(input_data, dict) or "file_path" not in input_data:
            return input_data, {"mode": "passthrough"}

        file_path = input_data["file_path"]
        reader = create_reader(
            file_path=file_path,
            chunk_size=self.params["chunk_size"],
            max_memory_mb=self.params["max_memory_mb"],
            key=input_data["reader_config"].get("hdf5_key")
        )

        total_processed = 0
        total_missing_filled = 0
        total_outliers = 0
        accumulated_chunks = []

        for chunk in reader.iter_chunks():
            chunk, m_filled, m_outliers = self._clean_chunk(chunk)
            total_processed += len(chunk)
            total_missing_filled += m_filled
            total_outliers += m_outliers
            accumulated_chunks.append(chunk)

        if accumulated_chunks:
            result_df = pd.concat(accumulated_chunks, ignore_index=True)
        else:
            result_df = pd.DataFrame()

        metrics = {
            "total_processed": total_processed,
            "missing_filled": total_missing_filled,
            "outliers_handled": total_outliers,
            "chunks_processed": len(accumulated_chunks)
        }
        return result_df, metrics

    def _clean_chunk(self, chunk: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
        missing_filled = 0

        initial_missing = chunk.isna().sum().sum()
        if self.params["drop_na"]:
            chunk = chunk.dropna(axis=0, how="all")
            chunk = chunk.dropna(axis=1, how="all")

        fill_method = self.params["fill_method"]
        if fill_method == "mean":
            chunk = chunk.fillna(chunk.mean(numeric_only=True))
        elif fill_method == "median":
            chunk = chunk.fillna(chunk.median(numeric_only=True))
        elif fill_method == "ffill":
            chunk = chunk.ffill()

        final_missing = chunk.isna().sum().sum()
        missing_filled = initial_missing - final_missing

        outliers_count = 0
        threshold = self.params["outlier_threshold"]
        for col in chunk.select_dtypes(include=[np.number]).columns:
            if chunk[col].std() > 0:
                z_scores = np.abs((chunk[col] - chunk[col].mean()) / chunk[col].std())
                outliers = z_scores > threshold
                outliers_count += outliers.sum()
                chunk.loc[outliers, col] = chunk[col].median()

        return chunk, int(missing_filled), int(outliers_count)

    def _stage_save_streaming(self, input_data: Any) -> Tuple[Any, Dict]:
        output_path = self.params.get("output_path")
        if output_path and isinstance(input_data, pd.DataFrame):
            file_type = detect_file_type(output_path)
            if file_type == "hdf5":
                input_data.to_hdf(output_path, key="/data", mode="w", format="table")
            elif file_type == "csv":
                input_data.to_csv(output_path, index=False)
            else:
                input_data.to_csv(output_path, index=False)
            metrics = {"saved_to": output_path, "rows": len(input_data)}
        elif isinstance(input_data, pd.DataFrame):
            metrics = {"mode": "in_memory", "rows": len(input_data)}
        else:
            metrics = {"mode": "passthrough"}
        return input_data, metrics

    def _stage_handle_missing(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()
        initial_missing = df.isna().sum().sum()

        if self.params["drop_na"]:
            df = df.dropna(axis=0, how="all")
            df = df.dropna(axis=1, how="all")

        fill_method = self.params["fill_method"]
        if fill_method == "mean":
            df = df.fillna(df.mean(numeric_only=True))
        elif fill_method == "median":
            df = df.fillna(df.median(numeric_only=True))
        elif fill_method == "ffill":
            df = df.ffill()

        final_missing = df.isna().sum().sum()

        metrics = {
            "initial_missing": initial_missing,
            "final_missing": final_missing,
            "filled_count": initial_missing - final_missing
        }
        return df, metrics

    def _stage_remove_duplicates(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()
        initial_rows = len(df)

        if self.params["drop_duplicates"]:
            df = df.drop_duplicates()

        metrics = {
            "initial_rows": initial_rows,
            "final_rows": len(df),
            "removed_duplicates": initial_rows - len(df)
        }
        return df, metrics

    def _stage_handle_outliers(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()
        threshold = self.params["outlier_threshold"]
        outliers_count = 0

        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].std() > 0:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > threshold
                outliers_count += outliers.sum()
                df.loc[outliers, col] = df[col].median()

        metrics = {
            "outliers_handled": int(outliers_count),
            "outlier_threshold": threshold
        }
        return df, metrics

    def _stage_normalize(self, input_data: pd.DataFrame) -> Tuple[Any, Dict]:
        df = input_data.copy()

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].min()) / (df[numeric_cols].max() - df[numeric_cols].min())

        metrics = {
            "normalized_columns": len(numeric_cols),
            "final_shape": df.shape
        }
        return df, metrics
