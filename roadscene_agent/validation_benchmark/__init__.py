"""Capability benchmark for RoadSceneAgent."""

from roadscene_agent.validation_benchmark.ablation import (
    AblationVariantSpec,
    summarize_ablation_variants,
    write_ablation_outputs,
)
from roadscene_agent.validation_benchmark.background_scaling_experiment import (
    BackgroundDensityProbe,
    BackgroundScalingReport,
    run_background_scaling_experiment,
    write_background_scaling_outputs,
)
from roadscene_agent.validation_benchmark.baseline_comparison import (
    BaselineComparisonReport,
    run_baseline_comparison,
    write_baseline_comparison_outputs,
)
from roadscene_agent.validation_benchmark.cases import BenchmarkCase, full_cases, smoke_cases
from roadscene_agent.validation_benchmark.completion_audit import (
    ExperimentCompletionReport,
    audit_experiment_completion,
    write_experiment_completion_outputs,
)
from roadscene_agent.validation_benchmark.failure_analysis import (
    FailureAnalysisReport,
    collect_failure_analysis,
    write_failure_analysis_outputs,
)
from roadscene_agent.validation_benchmark.final_paper_charts import (
    build_final_paper_charts,
    write_final_paper_charts_outputs,
)
from roadscene_agent.validation_benchmark.map_generation_experiment import (
    MapGenerationExperimentReport,
    MapGenerationProbe,
    run_map_generation_fallback_experiment,
    write_map_generation_experiment_outputs,
)
from roadscene_agent.validation_benchmark.live_llm_statistics import (
    LiveLLMStatisticsReport,
    collect_live_llm_statistics,
    write_live_llm_statistics_outputs,
)
from roadscene_agent.validation_benchmark.figure_catalog import (
    FigureCatalogReport,
    build_figure_catalog,
    write_figure_catalog_outputs,
)
from roadscene_agent.validation_benchmark.module_contribution import (
    ModuleContributionReport,
    summarize_module_contributions,
    write_module_contribution_outputs,
)
from roadscene_agent.validation_benchmark.metadata_rejection_experiment import (
    MetadataRejectionReport,
    run_metadata_rejection_experiment,
    write_metadata_rejection_outputs,
)
from roadscene_agent.validation_benchmark.module_sensitivity import (
    ModuleSensitivityReport,
    summarize_module_sensitivity,
    write_module_sensitivity_outputs,
)
from roadscene_agent.validation_benchmark.paper_charts import (
    PaperChartsReport,
    build_paper_charts,
    write_paper_charts_outputs,
)
from roadscene_agent.validation_benchmark.paper_package import (
    PaperExperimentPackage,
    build_paper_experiment_package,
)
from roadscene_agent.validation_benchmark.primitive_coverage import (
    PrimitiveCoverageReport,
    analyze_primitive_coverage,
    write_primitive_coverage_outputs,
)
from roadscene_agent.validation_benchmark.runner import run_benchmark
from roadscene_agent.validation_benchmark.semantic_accuracy import (
    SemanticAccuracyReport,
    evaluate_semantic_accuracy,
    write_semantic_accuracy_outputs,
)
from roadscene_agent.validation_benchmark.strict_module_ablation import (
    StrictModuleAblationReport,
    build_strict_module_ablation,
    write_strict_module_ablation_outputs,
)
from roadscene_agent.validation_benchmark.timing_semantics import (
    TimingSemanticsReport,
    analyze_timing_semantics,
    write_timing_semantics_outputs,
)
from roadscene_agent.validation_benchmark.visual_audit import (
    VisualizationAuditReport,
    audit_visualization_folder,
    write_visual_audit_outputs,
)
from roadscene_agent.validation_benchmark.visual_readability import (
    VisualReadabilityRating,
    VisualReadabilityReport,
    build_visual_readability_report,
    write_visual_readability_outputs,
)

__all__ = [
    "AblationVariantSpec",
    "BenchmarkCase",
    "BackgroundDensityProbe",
    "BackgroundScalingReport",
    "BaselineComparisonReport",
    "ExperimentCompletionReport",
    "FailureAnalysisReport",
    "MapGenerationExperimentReport",
    "MapGenerationProbe",
    "LiveLLMStatisticsReport",
    "MetadataRejectionReport",
    "FigureCatalogReport",
    "ModuleContributionReport",
    "ModuleSensitivityReport",
    "PaperChartsReport",
    "PaperExperimentPackage",
    "PrimitiveCoverageReport",
    "SemanticAccuracyReport",
    "StrictModuleAblationReport",
    "TimingSemanticsReport",
    "VisualizationAuditReport",
    "VisualReadabilityRating",
    "VisualReadabilityReport",
    "audit_visualization_folder",
    "audit_experiment_completion",
    "analyze_primitive_coverage",
    "analyze_timing_semantics",
    "build_figure_catalog",
    "build_final_paper_charts",
    "build_strict_module_ablation",
    "build_paper_charts",
    "build_paper_experiment_package",
    "build_visual_readability_report",
    "collect_failure_analysis",
    "collect_live_llm_statistics",
    "evaluate_semantic_accuracy",
    "full_cases",
    "run_benchmark",
    "run_background_scaling_experiment",
    "run_baseline_comparison",
    "run_map_generation_fallback_experiment",
    "run_metadata_rejection_experiment",
    "smoke_cases",
    "summarize_module_contributions",
    "summarize_module_sensitivity",
    "summarize_ablation_variants",
    "write_module_contribution_outputs",
    "write_experiment_completion_outputs",
    "write_module_sensitivity_outputs",
    "write_paper_charts_outputs",
    "write_primitive_coverage_outputs",
    "write_semantic_accuracy_outputs",
    "write_strict_module_ablation_outputs",
    "write_timing_semantics_outputs",
    "write_visual_audit_outputs",
    "write_visual_readability_outputs",
    "write_ablation_outputs",
    "write_background_scaling_outputs",
    "write_baseline_comparison_outputs",
    "write_failure_analysis_outputs",
    "write_map_generation_experiment_outputs",
    "write_live_llm_statistics_outputs",
    "write_metadata_rejection_outputs",
    "write_figure_catalog_outputs",
    "write_final_paper_charts_outputs",
]
