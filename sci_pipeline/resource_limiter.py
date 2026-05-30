import logging
import os
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Any
from contextlib import contextmanager

import psutil

logger = logging.getLogger(__name__)


@dataclass
class ResourceLimits:
    max_cpu_percent: float = 0
    max_memory_mb: float = 0
    cpu_check_interval: float = 0.5


@dataclass
class TaskResourceConfig:
    task_name: str
    limits: ResourceLimits = field(default_factory=ResourceLimits)


@dataclass
class ResourceViolation:
    task_name: str
    resource_type: str
    current_value: float
    limit_value: float
    timestamp: float


class ResourceLimiter:
    def __init__(
        self,
        default_limits: Optional[ResourceLimits] = None,
        task_limits: Optional[Dict[str, ResourceLimits]] = None
    ):
        self.default_limits = default_limits
        self.task_limits: Dict[str, ResourceLimits] = task_limits or {}
        self._active_tasks: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._monitoring = False
        self._violations: List[ResourceViolation] = []

    def get_limits(self, task_name: str) -> Optional[ResourceLimits]:
        if task_name in self.task_limits:
            return self.task_limits[task_name]
        return self.default_limits

    def set_task_limits(self, task_name: str, limits: ResourceLimits):
        self.task_limits[task_name] = limits

    def acquire(self, task_name: str) -> bool:
        limits = self.get_limits(task_name)
        if not limits:
            with self._lock:
                self._active_tasks[task_name] = {
                    "start_time": time.time(),
                    "limits": limits,
                    "enforced": False
                }
            return True

        if limits.max_memory_mb > 0:
            current_process = psutil.Process(os.getpid())
            mem_info = current_process.memory_info()
            current_mb = mem_info.rss / (1024 * 1024)

            projected_mb = current_mb
            with self._lock:
                for name, info in self._active_tasks.items():
                    pass

            if limits.max_memory_mb > 0 and projected_mb > limits.max_memory_mb:
                logger.warning(
                    f"任务 {task_name} 内存配额不足: "
                    f"当前 {current_mb:.1f}MB, 上限 {limits.max_memory_mb:.1f}MB"
                )

        with self._lock:
            self._active_tasks[task_name] = {
                "start_time": time.time(),
                "limits": limits,
                "enforced": limits.max_cpu_percent > 0 or limits.max_memory_mb > 0
            }

        if self._active_tasks[task_name]["enforced"]:
            self._ensure_monitor_running()

        return True

    def release(self, task_name: str):
        with self._lock:
            if task_name in self._active_tasks:
                del self._active_tasks[task_name]

            if not self._active_tasks and self._monitoring:
                self._monitoring = False

    def _ensure_monitor_running(self):
        with self._lock:
            if self._monitoring:
                return
            self._monitoring = True

        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="ResourceMonitor"
        )
        self._monitor_thread.start()

    def _monitor_loop(self):
        while self._monitoring:
            try:
                self._check_resources()
            except Exception:
                pass
            time.sleep(0.5)

    def _check_resources(self):
        current_process = psutil.Process(os.getpid())
        mem_info = current_process.memory_info()
        current_mem_mb = mem_info.rss / (1024 * 1024)

        with self._lock:
            tasks_to_check = {
                name: info for name, info in self._active_tasks.items()
                if info.get("enforced", False)
            }

        for task_name, info in tasks_to_check.items():
            limits = info.get("limits")
            if not limits:
                continue

            if limits.max_memory_mb > 0 and current_mem_mb > limits.max_memory_mb:
                violation = ResourceViolation(
                    task_name=task_name,
                    resource_type="memory",
                    current_value=current_mem_mb,
                    limit_value=limits.max_memory_mb,
                    timestamp=time.time()
                )
                self._violations.append(violation)
                logger.warning(
                    f"资源超限警告: 任务 {task_name} 内存使用 {current_mem_mb:.1f}MB "
                    f"超过上限 {limits.max_memory_mb:.1f}MB"
                )

            if limits.max_cpu_percent > 0:
                cpu_percent = current_process.cpu_percent(interval=None)
                if cpu_percent > limits.max_cpu_percent:
                    violation = ResourceViolation(
                        task_name=task_name,
                        resource_type="cpu",
                        current_value=cpu_percent,
                        limit_value=limits.max_cpu_percent,
                        timestamp=time.time()
                    )
                    self._violations.append(violation)
                    logger.warning(
                        f"资源超限警告: 任务 {task_name} CPU使用 {cpu_percent:.1f}% "
                        f"超过上限 {limits.max_cpu_percent:.1f}%"
                    )

    def get_violations(self, task_name: Optional[str] = None) -> List[ResourceViolation]:
        if task_name:
            return [v for v in self._violations if v.task_name == task_name]
        return list(self._violations)

    def get_usage(self, task_name: str) -> Dict[str, Any]:
        current_process = psutil.Process(os.getpid())
        mem_info = current_process.memory_info()
        limits = self.get_limits(task_name)

        return {
            "memory_mb": mem_info.rss / (1024 * 1024),
            "cpu_percent": current_process.cpu_percent(interval=None),
            "limits": {
                "max_cpu_percent": limits.max_cpu_percent if limits else 0,
                "max_memory_mb": limits.max_memory_mb if limits else 0
            },
            "violations_count": len(self.get_violations(task_name))
        }

    def shutdown(self):
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2)
