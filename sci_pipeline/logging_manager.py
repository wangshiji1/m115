import logging
import logging.handlers
import os
import threading
import queue
from datetime import datetime
from typing import Optional, Dict


class ThreadSafeLogManager:
    _instance = None
    _lock = threading.Lock()
    _initialized = False

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance

    def __init__(
        self,
        log_dir: str = "logs",
        log_level: int = logging.DEBUG,
        console_level: int = logging.INFO,
        max_bytes: int = 50 * 1024 * 1024,
        backup_count: int = 5,
    ):
        if ThreadSafeLogManager._initialized:
            return
        ThreadSafeLogManager._initialized = True

        self.log_dir = log_dir
        self.log_level = log_level
        self.console_level = console_level
        self.max_bytes = max_bytes
        self.backup_count = backup_count

        os.makedirs(log_dir, exist_ok=True)

        self._log_queue = queue.Queue(-1)
        self._queue_listener = None
        self._task_loggers: Dict[str, logging.Logger] = {}
        self._task_lock = threading.Lock()

        self._pipeline_log_file = os.path.join(
            log_dir,
            f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )

        self._setup_queue_listener()

    def _setup_queue_listener(self):
        file_handler = logging.handlers.RotatingFileHandler(
            self._pipeline_log_file,
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding="utf-8"
        )
        file_handler.setLevel(self.log_level)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(self.console_level)

        formatter = logging.Formatter(
            "%(asctime)s - [%(threadName)s] - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self._queue_listener = logging.handlers.QueueListener(
            self._log_queue,
            file_handler,
            console_handler,
            respect_handler_level=True
        )
        self._queue_listener.start()

    def get_logger(self, name: str) -> logging.Logger:
        logger = logging.getLogger(name)
        logger.setLevel(self.log_level)
        logger.propagate = False

        if not any(isinstance(h, logging.handlers.QueueHandler) for h in logger.handlers):
            queue_handler = logging.handlers.QueueHandler(self._log_queue)
            logger.addHandler(queue_handler)

        return logger

    def get_task_logger(self, task_name: str) -> logging.Logger:
        with self._task_lock:
            if task_name not in self._task_loggers:
                logger = logging.getLogger(f"task.{task_name}")
                logger.setLevel(self.log_level)
                logger.propagate = False

                if not any(isinstance(h, logging.handlers.QueueHandler) for h in logger.handlers):
                    queue_handler = logging.handlers.QueueHandler(self._log_queue)
                    logger.addHandler(queue_handler)

                task_log_file = os.path.join(
                    self.log_dir,
                    f"task_{task_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
                )

                task_file_handler = logging.handlers.RotatingFileHandler(
                    task_log_file,
                    maxBytes=self.max_bytes,
                    backupCount=self.backup_count,
                    encoding="utf-8"
                )
                task_file_handler.setLevel(self.log_level)

                task_formatter = logging.Formatter(
                    "%(asctime)s - [%(threadName)s] - %(levelname)s - %(message)s"
                )
                task_file_handler.setFormatter(task_formatter)

                logger.addHandler(task_file_handler)

                self._task_loggers[task_name] = logger

            return self._task_loggers[task_name]

    def shutdown(self):
        if self._queue_listener:
            self._queue_listener.stop()
        ThreadSafeLogManager._initialized = False
        ThreadSafeLogManager._instance = None

    @property
    def pipeline_log_file(self) -> str:
        return self._pipeline_log_file

    @classmethod
    def reset(cls):
        with cls._lock:
            if cls._instance is not None:
                cls._instance.shutdown()
            cls._instance = None
            cls._initialized = False
