import logging
import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable, Type
from datetime import datetime

from .config import PipelineConfig, TaskConfig
from .task_base import TaskBase
from .monitor import ResourceMonitor
from .report import ReportGenerator
from .logging_manager import ThreadSafeLogManager
from .resource_limiter import ResourceLimiter, ResourceLimits


@dataclass
class TaskExecutionResult:
    task_name: str
    success: bool
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    task_summary: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    resource_violations: int = 0


class Pipeline:
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self._log_manager = ThreadSafeLogManager(
            log_dir=self.config.log_dir,
            log_level=logging.DEBUG,
            console_level=logging.INFO
        )
        self.logger = self._log_manager.get_logger("pipeline")
        self.monitor = ResourceMonitor(self.config.monitor_interval)
        self.report_generator = ReportGenerator(self.config.report_dir)

        self._resource_limiter = self._build_resource_limiter()

        self.tasks: List[TaskBase] = []
        self.task_results: List[TaskExecutionResult] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

    def _build_resource_limiter(self) -> ResourceLimiter:
        default_limits = None
        if self.config.default_cpu_limit > 0 or self.config.default_memory_limit_mb > 0:
            default_limits = ResourceLimits(
                max_cpu_percent=self.config.default_cpu_limit,
                max_memory_mb=self.config.default_memory_limit_mb
            )

        task_limits: Dict[str, ResourceLimits] = {}
        for task_name, limits_cfg in self.config.task_resource_limits.items():
            task_limits[task_name] = ResourceLimits(
                max_cpu_percent=limits_cfg.get("max_cpu_percent", 0),
                max_memory_mb=limits_cfg.get("max_memory_mb", 0)
            )

        return ResourceLimiter(
            default_limits=default_limits,
            task_limits=task_limits
        )

    def add_task(self, task: TaskBase):
        task.set_log_manager(self._log_manager)
        task.set_resource_limiter(self._resource_limiter)

        if task.name not in self.config.task_resource_limits:
            task_limits_cfg = task.params.get("resource_limits")
            if task_limits_cfg:
                self._resource_limiter.set_task_limits(
                    task.name,
                    ResourceLimits(
                        max_cpu_percent=task_limits_cfg.get("max_cpu_percent", 0),
                        max_memory_mb=task_limits_cfg.get("max_memory_mb", 0)
                    )
                )

        self.tasks.append(task)
        self.logger.info(f"添加任务: {task.name}")

    def add_tasks_from_configs(self, task_configs: List[TaskConfig], task_factory: Dict[str, Type[TaskBase]]):
        for task_config in task_configs:
            task_type = task_config.params.get("task_type", "data_cleaning")
            task_class = task_factory.get(task_type)
            if task_class:
                task = task_class(task_config.name, task_config.params)
                self.add_task(task)
            else:
                self.logger.warning(f"未知任务类型: {task_type}")

    def shutdown(self):
        self._resource_limiter.shutdown()
        self._log_manager.shutdown()

    def _execute_single_task(self, task: TaskBase) -> TaskExecutionResult:
        result = TaskExecutionResult(
            task_name=task.name,
            success=False,
            start_time=time.time()
        )

        self.logger.info(f"开始执行任务: {task.name}")

        try:
            stages = task.get_stages()
            current_data = task.params.get("input_data")

            for stage in stages:
                stage_result = task.execute_stage(stage, current_data)
                if not stage_result.success:
                    raise Exception(f"阶段 {stage} 执行失败: {stage_result.error}")
                current_data = stage_result.data

            result.task_summary = task.get_summary()
            result.success = True

        except Exception as e:
            result.error = str(e)
            self.logger.error(f"任务 {task.name} 执行失败: {e}")
        finally:
            result.end_time = time.time()
            result.duration = result.end_time - result.start_time
            result.resource_violations = len(self._resource_limiter.get_violations(task.name))
            self.task_results.append(result)

            if result.success:
                self.logger.info(f"任务 {task.name} 执行完成, 耗时: {result.duration:.2f}s")
            else:
                self.logger.error(f"任务 {task.name} 执行失败: {result.error}")

        return result

    def run_sequential(self) -> List[TaskExecutionResult]:
        self.logger.info("开始顺序执行流水线")
        self.start_time = time.time()
        self.monitor.start()

        try:
            for task in self.tasks:
                self._execute_single_task(task)
        finally:
            self.end_time = time.time()
            self.monitor.stop()
            self._generate_report()

        return self.task_results

    def run_parallel(self, max_workers: Optional[int] = None) -> List[TaskExecutionResult]:
        max_workers = max_workers or self.config.max_parallel_tasks
        self.logger.info(f"开始并行执行流水线, 最大并行数: {max_workers}")

        self.start_time = time.time()
        self.monitor.start()

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(self._execute_single_task, task): task for task in self.tasks}

                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        future.result()
                    except Exception as e:
                        self.logger.error(f"任务 {task.name} 执行异常: {e}")
        finally:
            self.end_time = time.time()
            self.monitor.stop()
            self._generate_report()

        return self.task_results

    def run(self, parallel: bool = True) -> List[TaskExecutionResult]:
        if parallel:
            return self.run_parallel()
        else:
            return self.run_sequential()

    def _generate_report(self):
        total_duration = (self.end_time or time.time()) - (self.start_time or time.time())
        successful_tasks = sum(1 for r in self.task_results if r.success)
        total_retries = sum(
            r.task_summary.get("total_retries", 0) for r in self.task_results if r.task_summary
        )
        total_violations = sum(r.resource_violations for r in self.task_results)

        pipeline_summary = {
            "pipeline_name": self.config.name,
            "start_time": datetime.fromtimestamp(self.start_time or time.time()).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time or time.time()).isoformat(),
            "total_duration": total_duration,
            "total_tasks": len(self.task_results),
            "successful_tasks": successful_tasks,
            "failed_tasks": len(self.task_results) - successful_tasks,
            "total_retries": total_retries,
            "total_resource_violations": total_violations,
            "resource_usage": self.monitor.get_summary(),
            "resource_violations": [
                {
                    "task_name": v.task_name,
                    "resource_type": v.resource_type,
                    "current_value": round(v.current_value, 2),
                    "limit_value": round(v.limit_value, 2),
                    "timestamp": datetime.fromtimestamp(v.timestamp).isoformat()
                }
                for v in self._resource_limiter.get_violations()
            ],
            "task_results": [
                {
                    "task_name": r.task_name,
                    "success": r.success,
                    "duration": r.duration,
                    "summary": r.task_summary,
                    "error": r.error,
                    "resource_violations": r.resource_violations
                }
                for r in self.task_results
            ]
        }

        report_path = self.report_generator.generate(pipeline_summary)
        self.logger.info(f"任务报告已生成: {report_path}")

    def get_summary(self) -> Dict[str, Any]:
        total_duration = (self.end_time or time.time()) - (self.start_time or time.time())
        successful_tasks = sum(1 for r in self.task_results if r.success)

        return {
            "pipeline_name": self.config.name,
            "total_duration": total_duration,
            "total_tasks": len(self.tasks),
            "successful_tasks": successful_tasks,
            "failed_tasks": len(self.tasks) - successful_tasks,
            "resource_usage": self.monitor.get_summary()
        }
