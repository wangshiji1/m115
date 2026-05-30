import logging
import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, List, Callable, Tuple, TYPE_CHECKING
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    from .logging_manager import ThreadSafeLogManager
    from .resource_limiter import ResourceLimiter


@dataclass
class RetryConfig:
    max_retries: int = 0
    retry_delay: float = 1.0
    retry_backoff_factor: float = 2.0
    retry_max_delay: float = 60.0
    retry_on_exceptions: List[str] = field(default_factory=lambda: ["Exception"])


@dataclass
class StageResult:
    stage_name: str
    success: bool
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    data: Any = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    retry_count: int = 0
    timeout_exceeded: bool = False


class TaskBase(ABC):
    def __init__(self, name: str, params: Dict[str, Any] = None):
        self.name = name
        self.params = params or {}
        self.logger = logging.getLogger(f"task.{name}")
        self.results: List[StageResult] = []
        self.current_stage = None
        self._log_manager = None
        self._resource_limiter = None
        self._retry_config = RetryConfig()
        self._stage_timeout: Optional[float] = None
        self._cancelled = False

        if "retry" in self.params:
            retry_cfg = self.params["retry"]
            self._retry_config = RetryConfig(
                max_retries=retry_cfg.get("max_retries", 0),
                retry_delay=retry_cfg.get("retry_delay", 1.0),
                retry_backoff_factor=retry_cfg.get("retry_backoff_factor", 2.0),
                retry_max_delay=retry_cfg.get("retry_max_delay", 60.0),
                retry_on_exceptions=retry_cfg.get("retry_on_exceptions", ["Exception"])
            )

        if "stage_timeout" in self.params:
            self._stage_timeout = float(self.params["stage_timeout"])

    def set_log_manager(self, log_manager: "ThreadSafeLogManager"):
        self._log_manager = log_manager
        self.logger = log_manager.get_task_logger(self.name)

    def set_resource_limiter(self, limiter: "ResourceLimiter"):
        self._resource_limiter = limiter

    def cancel(self):
        self._cancelled = True

    @abstractmethod
    def get_stages(self) -> List[str]:
        pass

    def _should_retry_exception(self, exc: Exception) -> bool:
        retry_on = self._retry_config.retry_on_exceptions
        if not retry_on:
            return True
        exc_type_name = type(exc).__name__
        for pattern in retry_on:
            if pattern == "Exception" or pattern == exc_type_name:
                return True
            try:
                cls = eval(pattern)
                if isinstance(exc, cls):
                    return True
            except Exception:
                pass
        return False

    def execute_stage(self, stage_name: str, input_data: Any = None) -> StageResult:
        self.current_stage = stage_name
        self._cancelled = False
        result = StageResult(
            stage_name=stage_name,
            success=False,
            start_time=time.time()
        )

        self.logger.info(f"开始执行阶段: {stage_name}")

        if self._resource_limiter:
            self._resource_limiter.acquire(self.name)
            self.logger.info(f"任务 {self.name} 获取资源配额")

        try:
            stage_method = getattr(self, f"_stage_{stage_name}", None)
            if stage_method is None:
                raise ValueError(f"未知阶段: {stage_name}")

            max_attempts = 1 + self._retry_config.max_retries
            last_error = None

            for attempt in range(max_attempts):
                if self._cancelled:
                    result.error = "任务已取消"
                    result.timeout_exceeded = True
                    break

                try:
                    if self._stage_timeout and self._stage_timeout > 0:
                        data, metrics = self._execute_with_timeout(stage_method, input_data)
                    else:
                        data, metrics = stage_method(input_data)

                    result.data = data
                    result.metrics = metrics
                    result.success = True
                    result.retry_count = attempt
                    last_error = None
                    break

                except Exception as e:
                    last_error = e
                    result.retry_count = attempt

                    if attempt < max_attempts - 1 and self._should_retry_exception(e):
                        delay = min(
                            self._retry_config.retry_delay * (self._retry_config.retry_backoff_factor ** attempt),
                            self._retry_config.retry_max_delay
                        )
                        self.logger.warning(
                            f"阶段 {stage_name} 第 {attempt + 1} 次执行失败: {e}, "
                            f"{delay:.1f}s 后重试 (剩余 {max_attempts - attempt - 1} 次)"
                        )
                        time.sleep(delay)
                    else:
                        self.logger.error(
                            f"阶段 {stage_name} 执行失败 (已重试 {attempt} 次): {e}"
                        )

            if last_error is not None and not result.success:
                result.error = str(last_error)

        except Exception as e:
            result.error = str(e)
            self.logger.error(f"阶段 {stage_name} 执行异常: {e}")
        finally:
            if self._resource_limiter:
                self._resource_limiter.release(self.name)

            result.end_time = time.time()
            result.duration = result.end_time - result.start_time
            self.results.append(result)

            if result.success:
                retry_info = f" (重试 {result.retry_count} 次)" if result.retry_count > 0 else ""
                self.logger.info(f"阶段 {stage_name} 执行完成, 耗时: {result.duration:.2f}s{retry_info}")
            else:
                self.logger.error(f"阶段 {stage_name} 执行失败: {result.error}")

        return result

    def _execute_with_timeout(
        self,
        stage_method: Callable,
        input_data: Any,
    ) -> Tuple[Any, Dict]:
        result_container = {}
        error_container = [None]

        def target():
            try:
                data, metrics = stage_method(input_data)
                result_container["data"] = data
                result_container["metrics"] = metrics
            except Exception as e:
                error_container[0] = e

        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        worker.join(timeout=self._stage_timeout)

        if worker.is_alive():
            raise TimeoutError(
                f"阶段执行超时 (阈值: {self._stage_timeout}s)"
            )

        if error_container[0] is not None:
            raise error_container[0]

        return result_container["data"], result_container["metrics"]

    def get_summary(self) -> Dict[str, Any]:
        total_duration = sum(r.duration for r in self.results)
        successful_stages = sum(1 for r in self.results if r.success)
        total_retries = sum(r.retry_count for r in self.results)
        timed_out_stages = sum(1 for r in self.results if r.timeout_exceeded)

        return {
            "task_name": self.name,
            "total_stages": len(self.results),
            "successful_stages": successful_stages,
            "failed_stages": len(self.results) - successful_stages,
            "total_duration": total_duration,
            "total_retries": total_retries,
            "timed_out_stages": timed_out_stages,
            "stage_details": [
                {
                    "name": r.stage_name,
                    "success": r.success,
                    "duration": r.duration,
                    "metrics": r.metrics,
                    "retry_count": r.retry_count,
                    "timeout_exceeded": r.timeout_exceeded,
                    "error": r.error
                }
                for r in self.results
            ]
        }
