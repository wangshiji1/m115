import pandas as pd
import numpy as np
from sci_pipeline import Pipeline
from sci_pipeline.config import PipelineConfig
from sci_pipeline.tasks import (
    DataCleaningTask,
    FeatureExtractionTask,
    NumericalComputationTask,
    VisualizationTask
)


def example_basic_usage():
    print("示例1: 基本使用 - 单任务执行")
    print("-" * 50)
    
    config = PipelineConfig(name="basic_pipeline")
    pipeline = Pipeline(config)
    
    task = DataCleaningTask("data_cleaning_demo")
    pipeline.add_task(task)
    
    results = pipeline.run(parallel=False)
    print(f"执行完成，成功任务: {sum(1 for r in results if r.success)}")
    print()


def example_parallel_execution():
    print("示例2: 并行执行 - 多任务并行")
    print("-" * 50)
    
    config = PipelineConfig(
        name="parallel_demo",
        max_parallel_tasks=4
    )
    pipeline = Pipeline(config)
    
    for i in range(3):
        task = DataCleaningTask(f"cleaning_task_{i}")
        pipeline.add_task(task)
    
    print(f"已添加 {len(pipeline.tasks)} 个任务，开始并行执行...")
    results = pipeline.run(parallel=True)
    
    success_count = sum(1 for r in results if r.success)
    print(f"执行完成: {success_count}/{len(results)} 任务成功")
    print()


def example_full_workflow():
    print("示例3: 完整工作流 - 数据清洗 -> 特征提取 -> 数值计算 -> 可视化")
    print("-" * 50)
    
    config = PipelineConfig(
        name="full_workflow",
        output_dir="output"
    )
    pipeline = Pipeline(config)
    
    np.random.seed(42)
    sample_data = pd.DataFrame({
        "A": np.random.randn(1000),
        "B": np.random.randn(1000) * 2,
        "C": np.random.randn(1000) + 5,
        "D": np.random.randn(1000) * 0.5
    })
    
    cleaning_task = DataCleaningTask(
        "step1_data_cleaning",
        params={"input_data": sample_data}
    )
    
    feature_task = FeatureExtractionTask(
        "step2_feature_extraction",
        params={"input_data": sample_data, "poly_degree": 2}
    )
    
    compute_task = NumericalComputationTask(
        "step3_numerical_computation",
        params={"input_data": sample_data}
    )
    
    viz_task = VisualizationTask(
        "step4_visualization",
        params={"input_data": sample_data, "output_dir": "output/full_workflow"}
    )
    
    pipeline.add_task(cleaning_task)
    pipeline.add_task(feature_task)
    pipeline.add_task(compute_task)
    pipeline.add_task(viz_task)
    
    print("开始执行完整工作流...")
    results = pipeline.run(parallel=True)
    
    summary = pipeline.get_summary()
    print(f"工作流执行摘要:")
    print(f"  总耗时: {summary['total_duration']:.2f}s")
    print(f"  成功任务: {summary['successful_tasks']}/{summary['total_tasks']}")
    print(f"  报告已生成至 reports/ 目录")
    print()


def example_custom_task():
    print("示例4: 自定义任务 - 继承TaskBase创建自定义任务")
    print("-" * 50)
    
    from sci_pipeline.task_base import TaskBase
    from typing import Any, Dict, Tuple
    
    class CustomAnalysisTask(TaskBase):
        def __init__(self, name: str, params: Dict[str, Any] = None):
            super().__init__(name, params)
            self.params.setdefault("threshold", 0.5)
        
        def get_stages(self) -> list:
            return ["load", "process", "analyze"]
        
        def _stage_load(self, input_data: Any) -> Tuple[Any, Dict]:
            data = np.random.randn(100)
            return data, {"size": len(data)}
        
        def _stage_process(self, input_data: np.ndarray) -> Tuple[Any, Dict]:
            threshold = self.params["threshold"]
            filtered = input_data[input_data > threshold]
            return filtered, {"filtered_count": len(filtered)}
        
        def _stage_analyze(self, input_data: np.ndarray) -> Tuple[Any, Dict]:
            stats = {
                "mean": float(input_data.mean()),
                "std": float(input_data.std()),
                "max": float(input_data.max()),
                "min": float(input_data.min())
            }
            return stats, {"stats_computed": len(stats)}
    
    config = PipelineConfig(name="custom_task_demo")
    pipeline = Pipeline(config)
    
    custom_task = CustomAnalysisTask("custom_analysis", params={"threshold": 0.3})
    pipeline.add_task(custom_task)
    
    results = pipeline.run(parallel=False)
    
    for result in results:
        if result.success:
            print(f"任务 {result.task_name} 执行成功!")
            print(f"  阶段详情:")
            for stage in result.summary["stage_details"]:
                print(f"    - {stage['name']}: {stage['duration']:.3f}s, 指标数: {len(stage['metrics'])}")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("🔬 科学计算流水线平台 - 使用示例")
    print("=" * 60)
    print()
    
    example_basic_usage()
    example_parallel_execution()
    example_full_workflow()
    example_custom_task()
    
    print("=" * 60)
    print("✅ 所有示例执行完成!")
    print("=" * 60)
