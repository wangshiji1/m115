import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class PipelineConfig:
    name: str = "default_pipeline"
    max_parallel_tasks: int = 4
    log_dir: str = "logs"
    report_dir: str = "reports"
    output_dir: str = "output"
    monitor_interval: float = 1.0
    task_timeout: Optional[int] = None
    chunk_size: int = 10000
    max_memory_mb: int = 512
    default_cpu_limit: float = 0
    default_memory_limit_mb: float = 0
    task_resource_limits: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def __post_init__(self):
        for dir_path in [self.log_dir, self.report_dir, self.output_dir]:
            os.makedirs(dir_path, exist_ok=True)


@dataclass
class TaskConfig:
    name: str
    stages: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    input_data: Optional[str] = None
    output_prefix: str = ""
