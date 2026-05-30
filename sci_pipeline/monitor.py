import time
import threading
import psutil
from dataclasses import dataclass, field
from typing import List, Dict, Any
from datetime import datetime


@dataclass
class ResourceSample:
    timestamp: float
    cpu_percent: float
    memory_percent: float
    memory_mb: float
    disk_read_mb: float
    disk_write_mb: float
    network_sent_mb: float
    network_recv_mb: float


class ResourceMonitor:
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: List[ResourceSample] = []
        self._monitoring = False
        self._monitor_thread = None
        self._start_time = None
        self._end_time = None
        self._initial_disk_io = None
        self._initial_net_io = None

    def start(self):
        if self._monitoring:
            return
        
        self._monitoring = True
        self._start_time = time.time()
        self.samples = []
        
        self._initial_disk_io = psutil.disk_io_counters()
        self._initial_net_io = psutil.net_io_counters()
        
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop(self):
        if not self._monitoring:
            return
        
        self._monitoring = False
        self._end_time = time.time()
        
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2 * self.interval)

    def _monitor_loop(self):
        while self._monitoring:
            try:
                self._collect_sample()
            except Exception as e:
                pass
            time.sleep(self.interval)

    def _collect_sample(self):
        cpu_percent = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        disk_io = psutil.disk_io_counters()
        net_io = psutil.net_io_counters()
        
        if self._initial_disk_io:
            disk_read = (disk_io.read_bytes - self._initial_disk_io.read_bytes) / (1024 * 1024)
            disk_write = (disk_io.write_bytes - self._initial_disk_io.write_bytes) / (1024 * 1024)
        else:
            disk_read = disk_io.read_bytes / (1024 * 1024)
            disk_write = disk_io.write_bytes / (1024 * 1024)
        
        if self._initial_net_io:
            network_sent = (net_io.bytes_sent - self._initial_net_io.bytes_sent) / (1024 * 1024)
            network_recv = (net_io.bytes_recv - self._initial_net_io.bytes_recv) / (1024 * 1024)
        else:
            network_sent = net_io.bytes_sent / (1024 * 1024)
            network_recv = net_io.bytes_recv / (1024 * 1024)
        
        sample = ResourceSample(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            memory_mb=memory.used / (1024 * 1024),
            disk_read_mb=disk_read,
            disk_write_mb=disk_write,
            network_sent_mb=network_sent,
            network_recv_mb=network_recv
        )
        
        self.samples.append(sample)

    def get_summary(self) -> Dict[str, Any]:
        if not self.samples:
            return {
                "duration": 0,
                "samples_collected": 0,
                "cpu": {"avg": 0, "max": 0, "min": 0},
                "memory_percent": {"avg": 0, "max": 0, "min": 0},
                "memory_mb": {"avg": 0, "max": 0, "min": 0},
                "disk_total_read_mb": 0,
                "disk_total_write_mb": 0,
                "network_total_sent_mb": 0,
                "network_total_recv_mb": 0
            }
        
        cpu_values = [s.cpu_percent for s in self.samples]
        mem_pct_values = [s.memory_percent for s in self.samples]
        mem_mb_values = [s.memory_mb for s in self.samples]
        
        duration = (self._end_time or time.time()) - (self._start_time or time.time())
        
        return {
            "duration": duration,
            "samples_collected": len(self.samples),
            "cpu": {
                "avg": sum(cpu_values) / len(cpu_values),
                "max": max(cpu_values),
                "min": min(cpu_values)
            },
            "memory_percent": {
                "avg": sum(mem_pct_values) / len(mem_pct_values),
                "max": max(mem_pct_values),
                "min": min(mem_pct_values)
            },
            "memory_mb": {
                "avg": sum(mem_mb_values) / len(mem_mb_values),
                "max": max(mem_mb_values),
                "min": min(mem_mb_values)
            },
            "disk_total_read_mb": self.samples[-1].disk_read_mb if self.samples else 0,
            "disk_total_write_mb": self.samples[-1].disk_write_mb if self.samples else 0,
            "network_total_sent_mb": self.samples[-1].network_sent_mb if self.samples else 0,
            "network_total_recv_mb": self.samples[-1].network_recv_mb if self.samples else 0
        }

    def get_time_series(self) -> Dict[str, List]:
        if not self.samples:
            return {
                "timestamps": [],
                "cpu_percent": [],
                "memory_percent": [],
                "memory_mb": []
            }
        
        start_ts = self.samples[0].timestamp
        
        return {
            "timestamps": [s.timestamp - start_ts for s in self.samples],
            "cpu_percent": [s.cpu_percent for s in self.samples],
            "memory_percent": [s.memory_percent for s in self.samples],
            "memory_mb": [s.memory_mb for s in self.samples]
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
