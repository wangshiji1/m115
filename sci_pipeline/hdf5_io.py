import os
import logging
from typing import Any, Dict, Iterator, List, Optional, Tuple, Callable
from contextlib import contextmanager

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class HDF5ChunkedReader:
    def __init__(
        self,
        file_path: str,
        chunk_size: int = 10000,
        key: Optional[str] = None,
        columns: Optional[List[str]] = None,
        where: Optional[str] = None,
        max_memory_mb: int = 512
    ):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.key = key
        self.columns = columns
        self.where = where
        self.max_memory_mb = max_memory_mb

    def _detect_key(self) -> str:
        try:
            with pd.HDFStore(self.file_path, mode="r") as store:
                keys = store.keys()
                if not keys:
                    raise ValueError(f"HDF5文件 {self.file_path} 中没有数据表")
                if self.key and self.key in keys:
                    return self.key
                if len(keys) == 1:
                    return keys[0]
                for k in keys:
                    if "/data" in k.lower() or "/table" in k.lower():
                        return k
                return keys[0]
        except Exception as e:
            raise ValueError(f"无法检测HDF5键: {e}")

    def _estimate_row_bytes(self, key: str) -> int:
        try:
            with pd.HDFStore(self.file_path, mode="r") as store:
                storer = store.get_storer(key)
                if hasattr(storer, "nrows") and storer.nrows > 0:
                    sample = store.select(key, stop=1)
                    row_bytes = sample.memory_usage(deep=True).sum()
                    return max(row_bytes, 1)
        except Exception:
            pass
        return 8 * 10

    def _auto_chunk_size(self, key: str) -> int:
        row_bytes = self._estimate_row_bytes(key)
        max_bytes = self.max_memory_mb * 1024 * 1024
        safe_bytes = int(max_bytes * 0.7)
        auto_chunk = max(1, safe_bytes // row_bytes)
        return min(self.chunk_size, auto_chunk)

    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        key = self._detect_key()
        chunk_size = self._auto_chunk_size(key)

        logger.info(
            f"HDF5分块读取: file={self.file_path}, key={key}, "
            f"chunk_size={chunk_size}"
        )

        kwargs = {"chunksize": chunk_size}
        if self.columns:
            kwargs["columns"] = self.columns
        if self.where:
            kwargs["where"] = self.where

        for chunk in pd.read_hdf(self.file_path, key=key, **kwargs):
            yield chunk

    def read_all_safe(self) -> pd.DataFrame:
        key = self._detect_key()
        try:
            with pd.HDFStore(self.file_path, mode="r") as store:
                storer = store.get_storer(key)
                total_rows = storer.nrows if hasattr(storer, "nrows") else None
        except Exception:
            total_rows = None

        if total_rows is not None:
            row_bytes = self._estimate_row_bytes(key)
            total_mb = (total_rows * row_bytes) / (1024 * 1024)
            if total_mb > self.max_memory_mb:
                logger.warning(
                    f"数据集预计 {total_mb:.1f}MB 超过内存限制 {self.max_memory_mb}MB, "
                    f"自动切换为分块处理模式"
                )
                chunks = []
                for chunk in self.iter_chunks():
                    chunks.append(chunk)
                return pd.concat(chunks, ignore_index=True)

        return pd.read_hdf(self.file_path, key=key)

    def process_chunks(
        self,
        process_fn: Callable[[pd.DataFrame], pd.DataFrame],
        output_path: Optional[str] = None,
        output_key: str = "/output"
    ) -> Dict[str, Any]:
        key = self._detect_key()
        chunk_size = self._auto_chunk_size(key)
        total_rows = 0
        total_chunks = 0
        first_write = True

        for chunk in self.iter_chunks():
            processed = process_fn(chunk)
            total_rows += len(processed)
            total_chunks += 1

            if output_path:
                with pd.HDFStore(output_path, mode="a") as store:
                    if first_write:
                        store.put(output_key, processed, format="table")
                        first_write = False
                    else:
                        store.append(output_key, processed, format="table")

        return {
            "total_rows": total_rows,
            "total_chunks": total_chunks,
            "chunk_size": chunk_size,
            "output_path": output_path
        }

    def get_info(self) -> Dict[str, Any]:
        info = {"file_path": self.file_path, "keys": []}
        try:
            with pd.HDFStore(self.file_path, mode="r") as store:
                for key in store.keys():
                    storer = store.get_storer(key)
                    key_info = {
                        "key": key,
                        "nrows": getattr(storer, "nrows", "unknown"),
                    }
                    try:
                        sample = store.select(key, stop=1)
                        key_info["columns"] = list(sample.columns)
                        key_info["dtypes"] = {c: str(sample[c].dtype) for c in sample.columns}
                    except Exception:
                        key_info["columns"] = []
                        key_info["dtypes"] = {}
                    info["keys"].append(key_info)
        except Exception as e:
            info["error"] = str(e)
        return info


class ChunkedCSVReader:
    def __init__(
        self,
        file_path: str,
        chunk_size: int = 10000,
        max_memory_mb: int = 512,
        **read_csv_kwargs
    ):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.max_memory_mb = max_memory_mb
        self.read_csv_kwargs = read_csv_kwargs

    def iter_chunks(self) -> Iterator[pd.DataFrame]:
        for chunk in pd.read_csv(self.file_path, chunksize=self.chunk_size, **self.read_csv_kwargs):
            yield chunk

    def process_chunks(
        self,
        process_fn: Callable[[pd.DataFrame], pd.DataFrame],
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        total_rows = 0
        total_chunks = 0
        first_write = True

        for chunk in self.iter_chunks():
            processed = process_fn(chunk)
            total_rows += len(processed)
            total_chunks += 1

            if output_path:
                processed.to_csv(
                    output_path,
                    mode="w" if first_write else "a",
                    header=first_write,
                    index=False
                )
                first_write = False

        return {
            "total_rows": total_rows,
            "total_chunks": total_chunks,
            "chunk_size": self.chunk_size,
            "output_path": output_path
        }


def detect_file_type(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    type_map = {
        ".h5": "hdf5",
        ".hdf5": "hdf5",
        ".hdf": "hdf5",
        ".csv": "csv",
        ".tsv": "csv",
        ".xlsx": "excel",
        ".xls": "excel",
        ".parquet": "parquet",
        ".feather": "feather"
    }
    return type_map.get(ext, "unknown")


def create_reader(
    file_path: str,
    chunk_size: int = 10000,
    max_memory_mb: int = 512,
    **kwargs
) -> Any:
    file_type = detect_file_type(file_path)
    if file_type == "hdf5":
        return HDF5ChunkedReader(
            file_path=file_path,
            chunk_size=chunk_size,
            max_memory_mb=max_memory_mb,
            key=kwargs.get("key"),
            columns=kwargs.get("columns"),
            where=kwargs.get("where")
        )
    elif file_type == "csv":
        return ChunkedCSVReader(
            file_path=file_path,
            chunk_size=chunk_size,
            max_memory_mb=max_memory_mb,
            **{k: v for k, v in kwargs.items() if k not in ("key", "columns", "where")}
        )
    else:
        raise ValueError(f"不支持的文件类型: {file_type} (文件: {file_path})")
