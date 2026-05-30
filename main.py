import argparse
import sys
from sci_pipeline import Pipeline
from sci_pipeline.config import PipelineConfig, TaskConfig
from sci_pipeline.tasks import (
    DataCleaningTask,
    FeatureExtractionTask,
    NumericalComputationTask,
    VisualizationTask
)


TASK_FACTORY = {
    "data_cleaning": DataCleaningTask,
    "feature_extraction": FeatureExtractionTask,
    "numerical_computation": NumericalComputationTask,
    "visualization": VisualizationTask
}


def run_demo(parallel: bool = True):
    print("=" * 60)
    print("🔬 科学计算流水线平台 - 演示模式")
    print("=" * 60)
    
    config = PipelineConfig(
        name="demo_pipeline",
        max_parallel_tasks=2,
        log_dir="logs",
        report_dir="reports",
        output_dir="output"
    )
    
    pipeline = Pipeline(config)
    
    task1 = DataCleaningTask(
        "data_cleaning_1",
        params={
            "drop_na": True,
            "drop_duplicates": True,
            "fill_method": "mean",
            "outlier_threshold": 3.0
        }
    )
    
    task2 = FeatureExtractionTask(
        "feature_extraction_1",
        params={
            "stat_features": True,
            "polynomial_features": True,
            "poly_degree": 2,
            "rolling_features": False
        }
    )
    
    task3 = NumericalComputationTask(
        "numerical_computation_1",
        params={
            "operations": ["sum", "mean", "std", "correlation"],
            "matrix_operations": True
        }
    )
    
    task4 = VisualizationTask(
        "visualization_1",
        params={
            "output_dir": "output",
            "plot_types": ["histogram", "correlation_heatmap", "scatter", "boxplot"],
            "dpi": 150
        }
    )
    
    pipeline.add_task(task1)
    pipeline.add_task(task2)
    pipeline.add_task(task3)
    pipeline.add_task(task4)
    
    print(f"\n📋 已添加 {len(pipeline.tasks)} 个任务:")
    for task in pipeline.tasks:
        print(f"   - {task.name}")
    
    print(f"\n🚀 开始{'并行' if parallel else '顺序'}执行...")
    results = pipeline.run(parallel=parallel)
    
    print("\n" + "=" * 60)
    print("✅ 执行完成")
    print("=" * 60)
    
    summary = pipeline.get_summary()
    print(f"\n📊 执行摘要:")
    print(f"   总执行时间: {summary['total_duration']:.2f} 秒")
    print(f"   任务总数: {summary['total_tasks']}")
    print(f"   成功任务: {summary['successful_tasks']}")
    print(f"   失败任务: {summary['failed_tasks']}")
    print(f"   CPU 平均使用率: {summary['resource_usage']['cpu']['avg']:.1f}%")
    print(f"   内存平均使用率: {summary['resource_usage']['memory_percent']['avg']:.1f}%")
    
    print(f"\n📁 输出文件:")
    print(f"   日志目录: logs/")
    print(f"   报告目录: reports/")
    print(f"   图表目录: output/")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description="科学计算流水线平台")
    parser.add_argument(
        "--mode",
        choices=["demo", "config"],
        default="demo",
        help="运行模式: demo(演示), config(配置文件)"
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        default=True,
        help="是否并行执行任务"
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="顺序执行任务"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="配置文件路径 (YAML格式)"
    )
    
    args = parser.parse_args()
    
    parallel = args.parallel and not args.sequential
    
    try:
        if args.mode == "demo":
            run_demo(parallel=parallel)
        else:
            print("配置文件模式待实现")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断执行")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
