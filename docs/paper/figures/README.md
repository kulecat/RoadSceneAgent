# Paper Figure Manifest

## New Method Figures

| 编号 | 文件 | 用途 |
| --- | --- | --- |
| Fig. 1 | `system_architecture.svg/png` | 三层架构与端到端数据流 |
| Fig. 2 | `scene_fragment_composition.svg/png` | InteractionGraph、SceneFragment和PrimitivePlan组合 |
| Fig. 3 | `timing_refinement.svg/png` | 交互锚点、delta-t校准和局部风险修正 |

## Quantitative Figures Copied From Authoritative Package

| 文件 | 原始来源 |
| --- | --- |
| `semantic_field_accuracy.png` | `outputs/experiments/paper_ready_v5/figures/paper_charts/` |
| `primitive_validation_rate.png` | 同上 |
| `timing_semantics_accuracy.png` | 同上 |
| `background_risk_stability.png` | 同上 |
| `baseline_comparison.png` | 同上 |

## Representative Scenario Figures

| 文件 | 场景作用 |
| --- | --- |
| `scene_lane_change.png` | 多车道直路换道超车风险 |
| `scene_four_way.png` | 十字路口左转与直行冲突 |
| `scene_ramp_merge.png` | 匝道汇入冲突 |
| `scene_curve_intrusion.png` | 弯道对向侵入 |
| `scene_roundabout.png` | 环岛驶出切入 |

所有复制图保持原始像素内容，不修改轨迹、指标或风险结果。方法图由
`generate_method_figures.py`生成SVG与300 DPI PNG。

