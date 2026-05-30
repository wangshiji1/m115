import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, Any
import jinja2


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>科学计算流水线报告 - {{ summary.pipeline_name }}</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            padding: 30px;
        }
        .header h1 { font-size: 28px; margin-bottom: 10px; }
        .header .meta { opacity: 0.9; font-size: 14px; }
        .content { padding: 30px; }
        .section { margin-bottom: 30px; }
        .section h2 {
            color: #1e3c72;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
            font-size: 20px;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        .stat-card {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }
        .stat-card .value {
            font-size: 32px;
            font-weight: bold;
            color: #1e3c72;
        }
        .stat-card .label {
            font-size: 14px;
            color: #666;
            margin-top: 5px;
        }
        .success { color: #28a745 !important; }
        .failed { color: #dc3545 !important; }
        .task-list {
            display: grid;
            gap: 15px;
        }
        .task-card {
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            padding: 20px;
            transition: all 0.3s;
        }
        .task-card:hover {
            border-color: #667eea;
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.2);
        }
        .task-card.success { border-left: 5px solid #28a745; }
        .task-card.failed { border-left: 5px solid #dc3545; }
        .task-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }
        .task-header h3 { color: #1e3c72; font-size: 18px; }
        .task-status {
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
        }
        .task-status.success { background: #d4edda; color: #155724; }
        .task-status.failed { background: #f8d7da; color: #721c24; }
        .stage-list {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 10px;
            margin-top: 15px;
        }
        .stage-item {
            background: #f8f9fa;
            padding: 10px;
            border-radius: 5px;
            font-size: 13px;
        }
        .stage-item.success { border-left: 3px solid #28a745; }
        .stage-item.failed { border-left: 3px solid #dc3545; }
        .resource-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
        }
        .resource-item {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
        }
        .resource-item .label {
            font-size: 12px;
            color: #666;
            margin-bottom: 5px;
        }
        .resource-item .value {
            font-size: 20px;
            font-weight: bold;
            color: #1e3c72;
        }
        .metric-bar {
            height: 8px;
            background: #e0e0e0;
            border-radius: 4px;
            margin-top: 8px;
            overflow: hidden;
        }
        .metric-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea, #764ba2);
            border-radius: 4px;
        }
        .footer {
            background: #f8f9fa;
            padding: 20px;
            text-align: center;
            color: #666;
            font-size: 12px;
        }
        .error-message {
            background: #f8d7da;
            color: #721c24;
            padding: 10px;
            border-radius: 5px;
            margin-top: 10px;
            font-family: monospace;
            font-size: 12px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔬 科学计算流水线执行报告</h1>
            <div class="meta">
                流水线名称: {{ summary.pipeline_name }} | 
                开始时间: {{ summary.start_time }} | 
                结束时间: {{ summary.end_time }}
            </div>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📊 执行概览</h2>
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="value">{{ "%.2f"|format(summary.total_duration) }}s</div>
                        <div class="label">总执行时间</div>
                    </div>
                    <div class="stat-card">
                        <div class="value">{{ summary.total_tasks }}</div>
                        <div class="label">任务总数</div>
                    </div>
                    <div class="stat-card">
                        <div class="value success">{{ summary.successful_tasks }}</div>
                        <div class="label">成功任务</div>
                    </div>
                    <div class="stat-card">
                        <div class="value {% if summary.failed_tasks > 0 %}failed{% endif %}">{{ summary.failed_tasks }}</div>
                        <div class="label">失败任务</div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>💻 资源使用情况</h2>
                <div class="resource-grid">
                    <div class="resource-item">
                        <div class="label">CPU 平均使用率</div>
                        <div class="value">{{ "%.1f"|format(summary.resource_usage.cpu.avg) }}%</div>
                        <div class="metric-bar">
                            <div class="metric-fill" style="width: {{ summary.resource_usage.cpu.avg }}%"></div>
                        </div>
                    </div>
                    <div class="resource-item">
                        <div class="label">CPU 峰值</div>
                        <div class="value">{{ "%.1f"|format(summary.resource_usage.cpu.max) }}%</div>
                    </div>
                    <div class="resource-item">
                        <div class="label">内存平均使用率</div>
                        <div class="value">{{ "%.1f"|format(summary.resource_usage.memory_percent.avg) }}%</div>
                        <div class="metric-bar">
                            <div class="metric-fill" style="width: {{ summary.resource_usage.memory_percent.avg }}%"></div>
                        </div>
                    </div>
                    <div class="resource-item">
                        <div class="label">内存使用</div>
                        <div class="value">{{ "%.1f"|format(summary.resource_usage.memory_mb.avg) }} MB</div>
                    </div>
                    <div class="resource-item">
                        <div class="label">磁盘读取</div>
                        <div class="value">{{ "%.2f"|format(summary.resource_usage.disk_total_read_mb) }} MB</div>
                    </div>
                    <div class="resource-item">
                        <div class="label">磁盘写入</div>
                        <div class="value">{{ "%.2f"|format(summary.resource_usage.disk_total_write_mb) }} MB</div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>📋 任务详情</h2>
                <div class="task-list">
                    {% for task in summary.task_results %}
                    <div class="task-card {{ 'success' if task.success else 'failed' }}">
                        <div class="task-header">
                            <h3>{{ task.task_name }}</h3>
                            <span class="task-status {{ 'success' if task.success else 'failed' }}">
                                {{ '✓ 成功' if task.success else '✗ 失败' }}
                            </span>
                        </div>
                        <div style="margin-bottom: 10px;">
                            <strong>执行时间:</strong> {{ "%.2f"|format(task.duration) }}s |
                            <strong>阶段数:</strong> {{ task.summary.total_stages }} |
                            <strong>成功阶段:</strong> {{ task.summary.successful_stages }}
                        </div>
                        {% if not task.success and task.error %}
                        <div class="error-message">{{ task.error }}</div>
                        {% endif %}
                        {% if task.summary.stage_details %}
                        <div class="stage-list">
                            {% for stage in task.summary.stage_details %}
                            <div class="stage-item {{ 'success' if stage.success else 'failed' }}">
                                <strong>{{ stage.name }}</strong><br>
                                耗时: {{ "%.2f"|format(stage.duration) }}s
                                {% if stage.metrics %}
                                <br><small>指标: {{ stage.metrics.keys()|list|length }} 项</small>
                                {% endif %}
                            </div>
                            {% endfor %}
                        </div>
                        {% endif %}
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>
        
        <div class="footer">
            报告生成时间: {{ generated_at }} | 科学计算流水线平台 v1.0
        </div>
    </div>
</body>
</html>
"""


class ReportGenerator:
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate(self, summary: Dict[str, Any], format: str = "html") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"pipeline_report_{summary.get('pipeline_name', 'unknown')}_{timestamp}"
        
        json_path = os.path.join(self.output_dir, f"{base_filename}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
        
        if format == "html":
            html_path = os.path.join(self.output_dir, f"{base_filename}.html")
            self._generate_html(summary, html_path)
            return html_path
        
        return json_path

    def _generate_html(self, summary: Dict[str, Any], output_path: str):
        env = jinja2.Environment()
        template = env.from_string(HTML_TEMPLATE)
        
        html_content = template.render(
            summary=summary,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
