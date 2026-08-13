# RoadSceneAgent 实验规划

## 0. 最终实验执行状态（2026-06-28）

本文档既保留实验设计，也记录当前已经完成的论文证据。后续论文撰写应以本节列出的目录为权威来源；`full_mock_v1-v11`、早期 smoke 和旧 paper package 只作为调试与失败分析证据，不再作为主结果引用。

当前确定性主实验已经达到：

```text
权威主实验：outputs/experiments/full_mock_v15
地形覆盖：9 类
场景覆盖：29 个
通过 case：29/29
地图类型匹配：29/29
方向合法性：29/29
轨迹/风险/背景/可视化验证：29/29
```

论文核心实验的当前结果如下：

| 实验 | 权威目录 | 当前结果 |
|---|---|---:|
| 全地形/全场景主实验 | `full_mock_v15` | 29/29 case 通过 |
| 人工标签语义准确率 | `semantic_accuracy_v7` | 182/182 字段正确，100% |
| 空地图库生成-重索引-检索闭环 | `map_generation_fallback_v1` | 3/3 通过 |
| metadata-only Skill 拒绝 | `metadata_rejection_v1` | 2/2 通过 |
| Primitive 执行覆盖 | `primitive_coverage_v8` | 13/13 primitive 有执行证据，验证通过率 100% |
| 交互时序语义 | `timing_semantics_v8` | 21/21 核心交互同时满足到达顺序、delta-t 窗口和风险阶段 |
| 背景车规模扩展 | `background_scaling_v6` | 0/2/4/6 背景车 4/4 通过，核心风险漂移为 0 |
| B0-B4 基线 | `baseline_comparison_v4` | Ours 29/29；最佳基线 10/29 |
| 严格模块消融 | `strict_module_ablation_v4` | 5 个禁用模块变体均有直接重跑/回放证据 |
| 自动视觉完整性 | `visual_audit_v5` | 58/58 PNG 可打开且非空 |
| 论文渲染规格 | `publication_render_audit_v1` | 58/58 满足 1800px 宽、最低 780px 高和 300 DPI |
| 视觉可读性终审 | `visual_readability_final_v1` | 18/18 通过，均分 4.86/5；作者已明确委托 Codex 判断 |
| 历史 live-LLM 鲁棒性 | `live_llm_statistics_v2` | 71 次真实试验，54 次成功，76.06% |
| 修复后 live 定向重放 | `live_failure_replay_v2` | 2/2 通过；与 `live_smoke_v7` 已通过的 7 条合计覆盖 9/9 smoke case |
| 论文统计图 | `final_paper_charts_v3` | 5 张主图及对应 CSV/JSON |
| 论文证据包 | `paper_ready_v5` | 主表、图、补充实验、live 修复证据与 manifest 已归档 |

当前完成度审计位于 `outputs/experiments/completion_audit_v6`：21 项要求全部完成，完成率为 100%。作者已明确要求 Codex 自主判断视觉质量，因此终审报告以 `reviewer=codex_author_delegated_publication_review` 记录委托关系，并保留逐图评分和审阅说明，避免把自动检查冒充为未说明来源的人工评分。

结果表述需要区分两种成功率：

1. `29/29` 是固定输入、确定性规则和 mock-LLM 条件下对系统生成能力的可重复主实验。
2. `76.06%` 是跨历史版本累计的真实 LLM 端到端试验成功率，用于反映模型输出波动与工程 guardrail 的必要性。
3. `9/9` live smoke 覆盖表示九类地形都已有当前修复后的成功证据，其中两条来自定向重放；它不等价于宣称历史 live 调用全部成功。

## 1. 实验目标

RoadSceneAgent 的实验不应只证明“LLM 可以理解一句场景描述”，而要证明系统能够把自然语言约束转化为可执行、可解释、可验证的自动驾驶轨迹级场景。

本项目的核心实验链路是：

```text
用户自然语言描述
-> LLM 场景扩写与结构化解析
-> Map-RAG 检索 / 按需地图生成
-> map-aware 场景细化
-> ActorRolePlan
-> InteractionGraph
-> SkillMetadata 检索
-> SceneFragment 组合
-> ResourceAllocator
-> primitive 轨迹生成
-> Timing / Interaction-aware Refinement
-> Validation / Visualization
```

论文中建议把 RoadSceneAgent 定位为：

> 一个基于道路结构检索、InteractionGraph 语义建模、SceneFragment 技能片段复用和 Frenet primitive 轨迹生成的自动驾驶轨迹级场景生成框架。

LLM 在系统中负责语义扩写、场景结构化、角色和交互建议；地图绑定、路线方向检查、primitive 执行、时序对齐、碰撞与风险验证由确定性模块完成。这个边界需要在论文中明确，避免把系统包装成“LLM 直接生成轨迹”的黑箱工具。

实验需要回答七类问题：

1. 自然语言是否能被稳定转化为结构化场景约束。
2. Map-RAG 与按需地图生成是否满足道路类型、车道数、角度和拓扑约束。
3. InteractionGraph 是否能正确拆分核心危险车辆和背景车辆。
4. primitive 生成的轨迹是否满足道路方向、车道约束和平滑性要求。
5. Timing 与 interaction-aware refinement 是否能让目标危险交互真实发生。
6. 背景车是否多样、安全，并且不破坏核心危险交互。
7. 可视化是否能清楚表达车道方向、时间变化和风险点。

## 2. 总体实验流程

每个实验 case 都按照统一流程执行，保证指标可比较、失败可定位。

```text
输入 prompt
-> 保存原始输入
-> LLM 生成 detailed_scenario_description
-> 解析 ScenarioQuery
-> Map-RAG 检索候选地图
-> 如果硬约束不满足，触发地图生成
-> 重新索引并再次检索地图
-> 对选中地图做 map-aware refinement
-> 构建 ActorRolePlan
-> 构建 InteractionGraph
-> 检索 executable SkillMetadata
-> 生成 core SceneFragment 与 background SceneFragment
-> 分配 lane / route / conflict point / time window 资源
-> 调用 primitive 生成 FrenetPath / XYPath
-> 根据交互语义安排时间
-> 执行 interaction-aware refinement
-> 做全局验证
-> 输出 JSON、指标报告和可视化图
```

每个 case 至少保存以下文件：

```text
pipeline_report.json
map_retrieval_report.json
detailed_scenario_description.json
map_aware_detailed_scenario_description.json
actor_role_plan.json
interaction_graph.json
skill_retrieval_report.json
scene_fragments.json
resource_allocation_report.json
composed_scenario_plan.json
scenario/primitive_composition_plan.json
scenario/AnchorPlan.json
scenario/FrenetPath.json
scenario/XYPath.json
scenario/trajectory.json
scenario/validation_report.json
scenario/visualization.png
scenario/temporal_visualization.png
```

失败状态不能只写成 `failed`，需要定位到具体阶段：

```text
failed_llm_parse
failed_map_retrieval
failed_map_generation
failed_map_constraint
failed_actor_role_plan
failed_interaction_graph
failed_skill_retrieval
failed_scene_fragment
failed_resource_allocation
failed_route_direction
failed_primitive_execution
failed_timing
failed_background_diversity
failed_validation
failed_visualization
```

## 3. 当前可验证基线

`smoke_strict_v3` 曾用于早期九地形快速验证；当前论文主结果已经升级为完整的 `full_mock_v15`，不再以 smoke 结果代替全场景评估。

```text
早期 smoke：outputs/experiments/smoke_strict_v3，9/9 通过
当前主实验：outputs/experiments/full_mock_v15，29/29 通过
```

覆盖地形：

```text
multi_lane_straight
curve_road
freeway_mainline
freeway_ramp
four_way_intersection
t_intersection
y_intersection_120
y_intersection_asymmetric
roundabout
```

覆盖场景：

```text
lane_change_overtake_risk
opposite_intrusion
highway_cut_in_risk
merge_conflict
left_turn_vs_straight_conflict
turn_vs_straight_collision
y_turn_vs_crossing_conflict
asymmetric_y_turn_collision
roundabout_exit_cut_in
```

当前主实验验证了几个之前容易出错的点：

1. Y 字路口可以用 T-intersection 生成器表达为三分支角度约束，并通过 `t_angles_deg=[0,120,240]` 检查。
2. 非对称 Y 字路口可以通过 `t_angles_deg=[0,150,300]` 检查，并记录 `map_constraint_pass=true`。
3. 路口背景车不再只检查不同 lane，而是检查 straight / left_turn / right_turn 等动作多样性。
4. 环岛背景车必须覆盖 enter / circulate / exit，不能全部只是环行。
5. benchmark 已按 RQ 输出分组实验目录：

```text
outputs/experiments/full_mock_v15/experiments/RQ1_semantic
outputs/experiments/full_mock_v15/experiments/RQ2_map
outputs/experiments/full_mock_v15/experiments/RQ3_interaction
outputs/experiments/full_mock_v15/experiments/RQ4_trajectory
outputs/experiments/full_mock_v15/experiments/RQ5_risk
outputs/experiments/full_mock_v15/experiments/RQ6_background
outputs/experiments/full_mock_v15/experiments/RQ7_visualization
```

当前 full benchmark 是论文主实验的权威结果：

```text
输出目录：outputs/experiments/full_mock_v15
运行命令：python -m roadscene_agent.validation_benchmark.run --mode full --mock-llm --keep-going --output-dir outputs/experiments/full_mock_v15
总 case 数：29
通过 case 数：29
失败 case 数：0
通过率：100%
```

该 full run 覆盖 9 类地形、29 个场景，并且 RQ1 到 RQ7 的分组实验目录都已经生成：

```text
outputs/experiments/full_mock_v15/experiments/RQ1_semantic
outputs/experiments/full_mock_v15/experiments/RQ2_map
outputs/experiments/full_mock_v15/experiments/RQ3_interaction
outputs/experiments/full_mock_v15/experiments/RQ4_trajectory
outputs/experiments/full_mock_v15/experiments/RQ5_risk
outputs/experiments/full_mock_v15/experiments/RQ6_background
outputs/experiments/full_mock_v15/experiments/RQ7_visualization
```

这次 full run 之前暴露出的主要问题是：benchmark 的 `expected_map_constraints` 原本只在 analyzer 中做事后检查，没有前置到 Map-RAG 检索和地图生成阶段。修复后，显式的 `t_angles_deg`、`four_way_bearings_deg`、`roundabout_bearings_deg` 会优先于默认自然语言规则，例如非对称 Y 字的 `150/150/60` 不再被默认的 `120/120/120` Y 字约束覆盖。

早期 `full_mock_v1-v3` 用于定位显式地图约束优先级问题；其 map-constraint 消融结果保留在：

```text
输出目录：outputs/experiments/ablation_v1
汇总文件：ablation_report.json / ablation_matrix.csv / ablation_summary.md
```

该消融实验比较三种设置：

| 变体 | 通过数 | 通过率 | 主要失败原因 |
|---|---:|---:|---|
| without_map_constraint_override | 27/29 | 93.10% | benchmark 硬几何约束没有前置到 Map-RAG，Y 字路口角度被错误地图满足 |
| without_explicit_angle_priority_fix | 28/29 | 96.55% | 非对称 Y 字 `150/150/60` 被默认等角 Y 字 `120/120/120` 覆盖 |
| ours_full | 29/29 | 100.00% | 无失败 |

这组结果可以支持论文中的一个重要结论：自然语言中的显式几何条件必须被转化为一等硬约束，并在地图检索和地图生成阶段优先生效；否则系统即使能生成轨迹，也可能生成在错误道路结构上的“看似成功”场景。

严格模块消融、B0-B4 基线、人工标签语义准确率、Primitive 覆盖、Timing 语义、背景车规模和委托视觉终审均已补齐，`full_mock_v15` 是确定性 pipeline 的主实验基线。

### 3.1 Live-LLM 鲁棒性压力测试

除确定性 mock benchmark 外，当前还补充了一组真实 DeepSeek/LangChain 调用的 live-LLM smoke 测试，用于验证一键入口在真实模型输出波动下的稳定性。该组实验不建议作为论文主结果，因为真实 LLM 输出具有非确定性；它更适合作为鲁棒性分析，说明系统为什么需要 deterministic guardrails。

```text
实验说明：outputs/experiments/live_llm_stability_v1/experiment_notes.md
主要完整运行：outputs/experiments/live_smoke_v1 ... live_smoke_v7
针对性回放：live_roundabout_v2 / live_failure_replay_v1-v2 / live_curve_v3
聚合统计：outputs/experiments/live_llm_statistics_v2
```

live smoke 的阶段性结果如下：

| 运行目录 | 范围 | 通过数 | 主要作用 |
|---|---:|---:|---|
| live_smoke_v1 | 9-case smoke | 5/9 | 初始真实 LLM 基线 |
| live_smoke_v2 | 9-case smoke | 6/9 | 初步 query normalization 后的提升 |
| live_smoke_v3 | 9-case smoke | 7/9 | freeway / Y 字类修复后的提升 |
| live_smoke_v4 | 9-case smoke | 7/9 | 暴露 curve retrieval 与 roundabout geometry 问题 |
| live_smoke_v6 | 9-case smoke | 6/9 | 新 LLM 输出变体暴露 curve/ramp/Y 鲁棒性问题；roundabout 已通过 |
| live_smoke_v7 | 9-case smoke | 7/9 | 暴露直路语义被扩写覆盖、非碰撞汇入目标间距低于碰撞阈值 |
| live_roundabout_v2 | targeted | 1/1 | 验证环岛出口切入速度和几何阈值修复 |
| live_failure_replay_v1 | targeted | 2/3 | 验证 ramp merge 与非对称 Y 字修复；继续暴露 curve 原始请求优先级问题 |
| live_curve_v3 | targeted | 1/1 | 验证 curve 原始请求优先级修复 |
| live_failure_replay_v2 | targeted | 2/2 | 验证直路变道原始语义优先级和非碰撞时序校准修复 |

历史真实调用的聚合统计为：

```text
真实 pipeline trial：71
成功：54/71（76.06%）
LLM stage：205
使用 fallback 的 trial：3/71（4.23%）
平均 / P50 / P95 LLM 总延迟：119.10s / 115.50s / 179.63s
失败分类：map_retrieval 8，planning_unsupported 2，other 7
```

`live_smoke_v7` 中已经通过的 7 条与 `live_failure_replay_v2` 修复后通过的 2 条共同表明九类 smoke 地形均已有当前成功证据。论文仍应报告 71 次历史试验的 76.06% 成功率，因为它更诚实地反映真实 LLM 的非确定性。

真实 LLM 测试暴露的主要失败并不是底层 primitive 不能生成轨迹，而是 LLM 输出会出现以下波动：

1. 把未索引字段如 `has_opposite_lane` 放入 hard topology filter，导致有效地图被误拒。
2. 把“弯道对向侵入”扩写成 T 路口左转冲突，导致道路类型漂移。
3. 输出 `required_topology: null`，触发 schema fallback 并丢失有效语义。
4. 把 ramp merge 描述成 rear-end-like gap，导致选中 freeway mainline 而不是 freeway ramp。
5. 把 curve opposite intrusion 描述成 generic cut-in，导致 SkillRetriever 找不到 curve_road 上的可执行片段。
6. 环岛出口切入风险车速度过高，在小半径环岛上触发不合理横向加速度。
7. LLM 扩写把明确的多车道直路变道场景改写成 T 路口左转场景。
8. 非碰撞汇入场景生成了低于系统碰撞阈值的目标间距，导致 timing optimizer 主动追求碰撞距离。

针对这些问题，系统已经补充了以下 deterministic guardrails：

| 问题 | 修复策略 |
|---|---|
| LLM 生成未索引 topology filter | query normalization 删除 `has_opposite_lane / has_adjacent_lane` 等不适合当前地图索引的硬过滤 |
| 原始请求与扩写冲突 | 原始用户请求中的道路类型和关键交互优先于 LLM 扩写文本 |
| `required_topology: null` | LLM schema 将其归一化为 `{}` |
| ramp merge 被解释成 rear-end | ramp+merge 关键词优先映射到 `freeway_ramp / merge_conflict` |
| curve intrusion 被解释成 cut-in | `opposite_direction_conflict` 在 InteractionGraph 中优先映射到 `opposite_intrusion` |
| roundabout 出口切入横向加速度过大 | 降低环岛风险车默认速度，并设置 roundabout-specific geometry thresholds |
| 直路变道被扩写成路口冲突 | 从 `raw_text` 中分离原始用户段落，完整变道/跟车/超车模式优先于扩写结果 |
| 非碰撞目标间距低于碰撞阈值 | timing calibration 先满足 collision expectation，再优化时序误差和目标距离 |

这组 live-LLM 结果可以在论文中支持一个重要观点：LLM 不应直接决定最终地图和轨迹，必须经过 schema 校验、hard-filter normalization、原始请求优先级、SkillMetadata 可执行性检查和确定性 validation。也就是说，RoadSceneAgent 的可靠性主要来自“LLM 语义能力 + 确定性工程约束”的组合，而不是单纯依赖模型一次性输出正确 JSON。

### 3.2 论文级实验归档包

为方便论文写作，当前已经将主实验、严格消融、B0-B4 基线、live-LLM 统计和可视化样例整理为最新 paper-ready package：

```text
输出目录：outputs/experiments/paper_ready_v5
来源主实验：outputs/experiments/full_mock_v15
来源消融实验：outputs/experiments/ablation_v1
来源 live-LLM 统计：outputs/experiments/live_llm_statistics_v2
来源完成度审计：outputs/experiments/completion_audit_v6
```

目录结构如下：

```text
outputs/experiments/paper_ready_v5/
  paper_experiment_summary.md
  paper_package_manifest.json
  tables/
    main_benchmark_table.csv
    rq_metrics_table.csv
    risk_metrics_table.csv
    background_metrics_table.csv
  figures/
    figure_catalog/
    paper_charts/
    sample_visualizations/
  notes/
    ablation/
    failure_analysis/
    live_llm_stability/
    module_contribution/
    module_sensitivity/
    visual_audit/
    completion_audit/
    additional_experiments/
```

其中：

| 文件 | 用途 |
|---|---|
| `paper_experiment_summary.md` | 论文实验总览，可直接辅助写实验章节 |
| `main_benchmark_table.csv` | 29 个 full benchmark case 的地形、场景、通过状态、地图匹配和验证状态 |
| `rq_metrics_table.csv` | RQ1-RQ7 的总通过率和关键指标 |
| `risk_metrics_table.csv` | 每个 case 的 TTC、min distance、collision 是否匹配 |
| `background_metrics_table.csv` | 背景车数量和动作多样性 |
| `figures/figure_catalog/` | 论文推荐图表目录，包含精选图、caption 表和 contact sheet |
| `figures/paper_charts/` | 论文统计图表，包含成功率、消融、失败类型和背景多样性图 |
| `figures/sample_visualizations/` | 58 张可视化样例，包含普通图和 temporal 图 |
| `notes/ablation/` | map constraint 消融实验说明和表格 |
| `notes/failure_analysis/` | 历史失败案例目录，包含失败类型、原因和证据文件清单 |
| `notes/live_llm_stability/` | live LLM 鲁棒性压力测试说明 |
| `notes/module_contribution/` | 模块贡献证据审计，检查中间模块是否在每个 case 中留下可追踪证据 |
| `notes/module_sensitivity/` | 模块证据禁用敏感性实验，说明缺少关键中间层时 case 无法作为论文级结果接受 |
| `notes/visual_audit/` | 可视化样例的 PNG 完整性审计，包含 JSON、CSV 和 Markdown 摘要 |
| `notes/completion_audit/` | 论文实验完成度审计，明确完成、部分完成与缺失项 |
| `notes/additional_experiments/` | 语义准确率、Primitive、Timing、背景扩展、严格消融、基线与 live-LLM 等补充实验 |

此外，当前已经对 `figures/sample_visualizations/` 中的 58 张可视化样例执行自动完整性审计：

```text
审计目录：outputs/experiments/visual_audit_v5
归档副本：outputs/experiments/paper_ready_v5/notes/visual_audit
PNG 总数：58
可正常打开：58/58
非空图片：58/58
最小尺寸：1400 x 760
```

这部分数据可以直接作为论文初稿中“实验设置与结果”章节的材料。`paper_ready_v5` 不覆盖历史版本，便于追踪实验演进，并已包含视觉终审与出版规格审计。

## 4. RQ1：语义解析实验

### 4.1 实验问题

自然语言输入能否被稳定解析为道路约束、车辆角色、危险交互和背景交通需求。

### 4.2 验证对象

```text
detailed_scenario_description.json
map_aware_detailed_scenario_description.json
scenario_query_parsed.json
actor_role_plan.json
interaction_graph.json
```

### 4.3 指标

| 指标 | 含义 |
|---|---|
| road_type accuracy | 道路类型是否解析正确 |
| lane_count accuracy | 车道数、双向/单向约束是否正确 |
| angle constraint accuracy | T/Y/十字路口角度是否解析正确 |
| vehicle_count accuracy | 车辆数量是否正确 |
| actor_role accuracy | ego、risk_actor、support_actor、background_actor 是否划分正确 |
| interaction_type accuracy | 危险交互类型是否正确 |
| dangerous_edge accuracy | InteractionGraph 中危险边是否连接正确车辆 |
| background_edge accuracy | 背景车是否被识别为安全交通流 |

### 4.4 实验流程

1. 准备一组人工标注 prompt，包括简单描述、复杂描述和显式几何约束描述。
2. 运行 pipeline，只统计结构化语义输出阶段。
3. 将 LLM 输出与人工标签对比。
4. 单独统计中文复杂描述、明确车道数描述、明确角度描述和多车背景描述的准确率。
5. 对 LLM 模糊输出，检查规则解析器和 map constraint parser 是否能兜底修正。

### 4.5 重点 prompt 类型

```text
生成一个四车道 T 字路口，角度是 0 90 150，有六辆车，其中三辆车在不同入口进入路口时发生危险碰撞，剩下三辆背景车安全行驶。
生成一个 150/150/60 的非对称 Y 字路口，有八辆车，主车拐弯后变道，被后车追尾。
生成一个环岛场景，车辆包含入环、环行、驶出，出口处发生近距离切入。
生成一个高速匝道汇入场景，匝道车让行不足，主路快车接近。
```

## 5. RQ2：地图检索与地图生成实验

### 5.1 实验问题

Map-RAG 能否选择满足约束的地图；当已有地图不满足时，系统能否自动生成满足硬约束的新地图。

### 5.2 验证对象

```text
map_retrieval_report.json
selected_map
map_info.json
quality_report.json
map_constraint_pass
selected_map_description
```

### 5.3 指标

| 指标 | 含义 |
|---|---|
| road_type match | 选中地图类型是否符合需求 |
| lane_count match | 是否满足四车道、六车道等要求 |
| angle error | 显式角度约束误差 |
| topology match | T/Y/十字/环岛/匝道拓扑是否正确 |
| route template availability | 是否存在 straight/left_turn/right_turn/merge/roundabout route |
| conflict point availability | 是否存在核心交互点 |
| map generation trigger rate | 检索失败或硬约束不满足后是否触发生成 |
| map generation success rate | 新地图是否成功生成并重新进入检索 |

### 5.4 覆盖地图类型

| 地形 | 必测约束 |
|---|---|
| multi_lane_straight | 单向/双向、多车道、相邻车道 |
| curve_road | 弯道方向、双向车道、对向关系 |
| freeway_mainline | 高速主线、多车道、同向车流 |
| freeway_ramp | 主路 + 匝道、merge route、merge conflict point |
| four_way_intersection | 四岔路口，可选方位角 |
| t_intersection | 三分支路口，可选三条道路方位角 |
| y_intersection_120 | 120/120/120 三岔 |
| y_intersection_asymmetric | 150/150/60 等非对称三岔 |
| roundabout | 入环、环行、驶出路线 |

### 5.5 关键判定规则

```text
显式几何约束优先于自然扰动。
如果用户指定角度，地图生成必须优先满足角度。
自然扰动只能在不破坏显式几何约束时开启。
如果用户要求双向四车道，每个方向至少 2 条车道。
如果用户要求 Y 字路口，不能用普通正交 T 字路口冒充。
```

### 5.6 失败案例记录

需要单独记录以下失败：

```text
用户要求 150/150/60 Y 字，但系统选择了普通 T 字。
用户要求四车道，但地图只有双向两车道。
用户要求环岛驶出冲突，但检索到普通交叉口。
检索失败后没有触发地图生成。
地图生成成功但 map_info 没有对应 route template。
```

## 6. RQ3：InteractionGraph 与 SceneFragment 实验

### 6.1 实验问题

系统能否把复杂多车场景拆成核心危险片段和背景交通片段，并只调用可执行 skill。

### 6.2 验证对象

```text
actor_role_plan.json
interaction_graph.json
skill_retrieval_report.json
scene_fragments.json
resource_allocation_report.json
```

### 6.3 指标

| 指标 | 含义 |
|---|---|
| core actor identification | 核心危险车辆是否识别正确 |
| background actor identification | 背景车辆是否识别正确 |
| dangerous edge correctness | 危险边是否连接正确车辆 |
| support actor correctness | 慢车、遮挡车、前车等辅助车辆是否识别正确 |
| executable skill retrieval rate | 是否检索到 status=executable 的 SkillMetadata |
| metadata-only rejection rate | metadata_only skill 是否被拒绝，不生成假轨迹 |
| scene fragment composition success | 是否生成核心片段和背景片段 |

### 6.4 实验流程

1. 对每个 prompt 人工标注核心危险车辆集合和背景车辆集合。
2. 运行 pipeline，读取 `actor_role_plan.json` 和 `interaction_graph.json`。
3. 检查危险边是否只包含真正发生危险交互的车辆。
4. 检查背景车是否进入 background fragment，而不是被错误加入核心危险片段。
5. 检查 `skill_retrieval_report.json` 是否只允许 `status=executable` 的 skill 进入执行。

### 6.5 重点场景

```text
四车路口：2 辆核心危险车 + 2 辆背景车。
六车路口：2 或 3 辆核心危险车 + 3 到 4 辆背景车。
八车高速：1 个核心危险片段 + 多个背景片段。
变道超车：ego + front_slow + attack_vehicle 是核心片段，其余车辆是背景片段。
```

论文中可以强调：

```text
Skill 复用单位不是完整场景，而是 SceneFragment。
复杂场景 = 核心危险 SceneFragment + 背景 SceneFragment 组合。
```

## 7. RQ4：轨迹合法性实验

### 7.1 实验问题

primitive 生成的 Frenet/XY/TimedTrajectory 是否满足车道、方向、平滑性和基本运动约束。

### 7.2 验证对象

```text
FrenetPath.json
XYPath.json
trajectory.json
validation_report.json
temporal_visualization.png
```

### 7.3 指标

| 指标 | 含义 |
|---|---|
| trajectory generation success | 是否生成完整轨迹 |
| lane departure rate | 是否离开合法 lane/corridor |
| reverse motion rate | 是否倒车或沿 route 反方向行驶 |
| route direction violation | 是否从出口车道进入或沿 lane 反向行驶 |
| heading continuity | 航向角是否连续 |
| max curvature | 最大曲率 |
| max lateral acceleration | 最大横向加速度 |
| waypoint smoothness | 是否出现折线、跳点 |
| temporal continuity | 时间轨迹是否连续 |

### 7.4 实验流程

1. 读取每个 case 的 `trajectory.json`。
2. 对每辆车检查 route/lane 正方向。
3. 对每个时间点检查车辆是否在合法 corridor 内。
4. 计算曲率、横向加速度、heading continuity。
5. 检查折线、跳点、逆行、倒车。
6. 将失败结果映射到具体 primitive。

### 7.5 重点 primitive

```text
lane_keep
route_follow
follow
lane_change
turn_left
turn_right
fast_approach
merge
cut_in
intrusion
roundabout_enter
roundabout_circulate
roundabout_exit
```

特别注意：如果某个危险交互只有通过逆行才能发生，该 case 必须判失败，不能因为碰撞发生就算成功。

## 8. RQ5：风险交互有效性实验

### 8.1 实验问题

Timing 与 interaction-aware refinement 是否能让目标危险交互在正确时间、正确空间、正确语义阶段发生。

### 8.2 验证对象

```text
interaction_graph.json
interaction_timing_policy.json
trajectory.json
validation_report.json
temporal_visualization.png
```

### 8.3 指标

| 指标 | 含义 |
|---|---|
| target TTC hit rate | 实际 TTC 是否落入目标区间 |
| target min-distance hit rate | 最小距离是否落入目标区间 |
| arrival order accuracy | 先后到达关系是否符合语义 |
| collision match rate | collision 是否与 collision_expected 一致 |
| risk phase correctness | 风险是否发生在正确阶段 |
| core risk validity | 核心危险交互是否成立 |

### 8.4 场景时序规则

| 场景 | 合理时序 |
|---|---|
| cut-in | 入侵车略早于 ego 到达插入区域 |
| rear-end | 前车先到或先减速，后车后到且速度更高 |
| lane-change risk | ego 换道中段，目标车道快车接近 |
| left-turn conflict | 左转车和对向直行车几乎同时到达冲突点 |
| merge conflict | 汇入车与主路车在 merge point 时间重叠 |
| roundabout enter | 入环车与环内车在入口区域重叠 |
| roundabout exit | 驶出车与相邻车在出口区域重叠 |

### 8.5 实验流程

1. 读取核心交互 pair。
2. 计算核心车辆到 interaction point 的到达时间。
3. 计算整段轨迹的最小距离和对应时间。
4. 计算 TTC 或 TTC 近似值。
5. 判断风险是否发生在目标语义阶段。
6. 检查背景车是否改变核心 TTC 或最小距离。

### 8.6 失败案例

```text
两车路径相交，但时间错开，没有形成风险。
风险发生在路口前，而描述要求“驶出路口后追尾”。
碰撞发生了，但车辆来自同一入口且需要逆行，不合理。
背景车先发生碰撞，核心危险交互反而没有发生。
```

## 9. RQ6：背景车多样性与资源分配实验

### 9.1 实验问题

背景车是否数量正确、行为多样、安全，并且不会破坏核心危险交互。

### 9.2 验证对象

```text
resource_allocation_report.json
scene_fragments.json
trajectory.json
validation_report.json
visualization.png
```

### 9.3 指标

| 指标 | 含义 |
|---|---|
| background count match | 背景车数量是否满足要求 |
| behavior diversity | 背景车动作是否多样 |
| route diversity | 背景车是否来自不同入口/不同路线 |
| unexpected collision rate | 背景车是否产生非预期碰撞 |
| core risk preservation | 背景车加入后核心风险是否仍成立 |
| resource conflict rate | 背景车是否抢占核心危险区域 |

### 9.4 多样性要求

```text
4 车 case：至少 2 辆背景车。
6 车 case：至少 3 或 4 辆背景车。
8 车 case：至少 6 辆背景车。
路口背景车不能全部直行，应混合 straight / left_turn / right_turn。
环岛背景车不能全部环行，应混合 enter / circulate / exit。
高速背景车应分布在不同车道，不能同步排队。
```

### 9.5 实验流程

1. 固定核心危险场景。
2. 分别生成 0、2、4、6 辆背景车版本。
3. 统计背景车 route 类型、入口分布和时间分布。
4. 检查背景车是否进入核心 reserved region。
5. 检查核心风险指标是否被背景车破坏。
6. 可视化比较稀疏、正常、密集三种背景交通版本。

## 10. RQ7：渲染与可解释性实验

### 10.1 实验问题

可视化是否能帮助判断道路方向、车辆时间变化和风险交互。

### 10.2 验证对象

```text
visualization.png
temporal_visualization.png
```

### 10.3 指标

| 指标 | 含义 |
|---|---|
| lane direction visibility | 车道方向箭头是否可见 |
| road boundary continuity | 路口交接处道路边界是否连续 |
| actor color readability | 不同车辆颜色是否可区分 |
| temporal marker readability | 时间点 marker 是否不过度拥挤 |
| interaction annotation | interaction point、closest pair 是否清楚 |
| visual failure rate | PNG 是否缺失、空白、严重遮挡 |

### 10.4 实验流程

1. 对每种地形抽取至少 3 个生成结果。
2. 自动检查 PNG 存在、非空、尺寸合理。
3. 人工检查方向箭头、时间点、颜色、边界和风险标注。
4. 对失败图片打标签：

```text
missing_direction_arrow
broken_road_boundary
too_many_actor_labels
unclear_time_progress
overlapping_markers
wrong_interaction_annotation
```

当前自动审计已经覆盖 `paper_ready_v5` 中的 58 张 sample visualization：

```text
输出目录：outputs/experiments/visual_audit_v5
visual_audit_report.json
visual_audit_matrix.csv
visual_audit_summary.md
Valid PNG：58/58
Nonblank PNG：58/58
Minimum size：1400 x 760
```

此外，`visual_readability_final_v1` 已对九类地形各选取 trajectory/temporal 两张图，共 18 张进行委托终审：18/18 通过，平均 4.86/5。终审依据包括方向箭头、道路边界、颜色、时间表达、风险标注、拥挤控制和语义合理性七项，并明确记录作者将视觉判断委托给 Codex。`publication_render_audit_v1` 进一步确认 58/58 图满足 300 DPI 和论文画布尺寸。

### 10.5 当前重点问题

```text
Y 字路口和 T 字路口中心区域道路边界不能断裂。
temporal_visualization 不能把稀疏时间点连成误导性的折线。
车辆 ID 不应在每一帧重复标满，只应在起点、终点或关键点标注。
```

## 11. Benchmark 矩阵

### 11.1 Smoke Benchmark

Smoke benchmark 用于快速确认每类地形至少有一个 case 能跑通。

| 地形 | 场景 |
|---|---|
| multi_lane_straight | 主车跟随慢车后变道超车，目标车道快车接近 |
| curve_road | 对向车在弯道侵入 ego 车道 |
| freeway_mainline | 高速主线 cut-in 风险 |
| freeway_ramp | 匝道车汇入主路，主路车接近 |
| four_way_intersection | 无保护左转与对向直行冲突 |
| t_intersection | 转弯车与横向直行车冲突 |
| y_intersection_120 | 120 度 Y 字路口转弯冲突 |
| y_intersection_asymmetric | 150/150/60 非对称 Y 字路口碰撞 |
| roundabout | 环岛驶出与相邻车切入冲突 |

运行命令：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.validation_benchmark.run --mode smoke --mock-llm --keep-going --output-dir outputs\experiments\smoke_strict_v3
```

### 11.2 Full Benchmark

Full benchmark 用于论文主实验。

| 地形 | 必测场景 |
|---|---|
| multi_lane_straight | lane_change_overtake_risk、cut_in_risk、rear_end_after_sudden_brake、parallel_dense_background_flow |
| freeway_mainline | highway_cut_in_risk、high_speed_rear_end_risk、multi_lane_background_flow |
| freeway_ramp | merge_conflict、merge_yield_near_miss、ramp_background_flow |
| four_way_intersection | left_turn_vs_straight_conflict、right_turn_rear_end、cross_traffic_collision、intersection_background_mixed_flow |
| t_intersection | turn_vs_straight_collision、right_turn_after_conflict、t_intersection_background_mixed_flow |
| y_intersection_120 | y_turn_vs_crossing_conflict、y_merge_like_conflict、y_background_flow |
| y_intersection_asymmetric | asymmetric_y_turn_collision、asymmetric_y_close_crossing |
| curve_road | opposite_intrusion、curve_rear_end、curve_safe_background_flow |
| roundabout | roundabout_enter_merge_conflict、roundabout_exit_cut_in、roundabout_circulate_close_interaction、roundabout_background_flow |

运行命令：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.validation_benchmark.run --mode full --mock-llm --keep-going --output-dir outputs\experiments\full_mock_v1
```

Full benchmark 的目标是最终全部通过。当前如果某些 skill 仍是 `metadata_only` 或 executor 不稳定，需要在报告中显式标红，不能隐藏失败。

## 12. 对照实验与消融实验

### 12.1 Baseline

| Baseline | 说明 | 用途 |
|---|---|---|
| B0 Random Map + Random Route | 随机选择地图和路线 | 证明 Map-RAG 必要性 |
| B1 LLM Direct Plan | LLM 直接生成整体 primitive plan，不显式构建 InteractionGraph | 证明 InteractionGraph 必要性 |
| B2 Scenario-Specific Skill | 使用旧式 `scenario_type -> specific_skill` 路由 | 证明 SceneFragment 复用必要性 |
| B3 No Timing Alignment | 只生成空间路径，不做交互时序对齐 | 证明 Timing 必要性 |
| B4 No ResourceAllocator | 背景车不避让核心区域 | 证明资源分配必要性 |
| Ours Full | 当前完整流程 | 主方法 |

### 12.2 Ablation

| 消融 | 去掉内容 | 预期影响 |
|---|---|---|
| w/o Map-RAG | 不做地图检索，只随机地图 | 地图约束满足率下降 |
| w/o Map Generation | 检索不到地图时不生成 | 特殊角度/Y 字/四车道 case 失败率上升 |
| w/o Map-aware Refinement | 不把地图信息发回 LLM 细化 | actor-route 不匹配增加 |
| w/o InteractionGraph | 不显式建交互图 | 核心危险车和背景车混淆 |
| w/o SceneFragment | 不做片段复用 | 多车复杂场景需要大量专用 skill |
| w/o ResourceAllocator | 背景车不做时空资源约束 | 背景车破坏核心风险 |
| w/o Timing | 不做交互点到达时间对齐 | 路径相交但时间错开 |
| w/o Refinement | 风险车不根据 ego 轨迹二次调整 | TTC 和最小距离命中率下降 |
| w/o Validation | 不做全局验证 | 逆行、越界、额外碰撞无法发现 |

### 12.3 当前已完成的消融与模块贡献证据

当前已经完成两类可直接放入论文初稿的证据。

第一类是 disable-run map constraint ablation，用于证明显式地图几何约束必须前置到 Map-RAG / 地图生成阶段：

```text
输出目录：outputs/experiments/ablation_v1
without_map_constraint_override：27/29，93.10%
without_explicit_angle_priority_fix：28/29，96.55%
ours_full：29/29，100.00%
```

第二类是 B0-B4 同矩阵基线比较：

```text
输出目录：outputs/experiments/baseline_comparison_v4
```

| 方法 | 通过 case | 通过率 |
|---|---:|---:|
| B0 Random Map + Random Route | 1/29 | 3.45% |
| B1 Direct Primitive Plan w/o InteractionGraph | 7/29 | 24.14% |
| B2 Scenario-Specific Skill Coverage Upper Bound | 9/29 | 31.03% |
| B3 No Timing Alignment | 0/29 | 0.00% |
| B4 No ResourceAllocator | 10/29 | 34.48% |
| Ours Full | 29/29 | 100.00% |

第三类是严格模块消融。该实验不是只删除输出文件，而是通过直接重跑、确定性重放或可追踪的历史 pre-refinement 运行，比较禁用关键模块后的同矩阵通过能力：

```text
输出目录：outputs/experiments/strict_module_ablation_v4
```

| 禁用模块 | 通过 case | 相对完整方法下降 |
|---|---:|---:|
| w/o Map-RAG | 1/29 | 96.55% |
| w/o InteractionGraph / SceneFragment | 7/29 | 75.86% |
| w/o Timing | 0/29 | 100.00% |
| w/o ResourceAllocator | 10/29 | 65.52% |
| w/o Interaction-aware Refinement | 22/29 | 24.14% |

第四类是 module contribution evidence audit。该实验对 `full_mock_v15` 的 29 个成功 case 做 post-hoc 证据审计，检查每个核心模块是否在中间文件中留下直接可追踪证据。它适合放在论文的补充实验或系统可解释性分析中，用来说明 RoadSceneAgent 不是黑箱式地直接输出轨迹。

```text
输出目录：outputs/experiments/module_contribution_v5
归档副本：outputs/experiments/paper_ready_v5/notes/module_contribution
来源 benchmark：outputs/experiments/full_mock_v15/benchmark_report.json
```

| 模块 | 有证据 case | 证据含义 |
|---|---:|---|
| Map-RAG and map constraints | 29/29 | 选中地图满足 expected road type，显式几何约束 case 满足 hard constraints |
| InteractionGraph | 29/29 | 每个 case 都有可检查的 dangerous/background interaction edge |
| SceneFragment composition | 29/29 | 每个 case 都把 interaction edge 实例化为 dangerous/background fragment |
| ResourceAllocator | 29/29 | 每个 case 都有 reserved region/time window 且 allocation report passed |
| Timing and risk validation | 29/29 | 每个 case 都有 validation 和 risk passed 证据 |
| Visualization and traceability | 29/29 | 每个 case 都保留 pipeline trace 与 visualization/temporal visualization |

在此基础上，还补充了 module sensitivity ablation。该实验以“论文级结果必须保留关键模块证据”为 gate，逐一禁用某个模块证据，统计有多少 full benchmark case 仍然可以被接受。它不是替代真实重跑消融，而是作为严格结果审计：如果缺少 InteractionGraph、SceneFragment、ResourceAllocator、Timing/Risk 或可视化追踪证据，即使轨迹文件存在，也不能被视为可解释、可复现的论文结果。

```text
输出目录：outputs/experiments/module_sensitivity_v5
归档副本：outputs/experiments/paper_ready_v5/notes/module_sensitivity
来源 benchmark：outputs/experiments/full_mock_v15/benchmark_report.json
```

| 变体 | 可接受 case | 解释 |
|---|---:|---|
| baseline_full_pipeline | 29/29 | 完整 pipeline 保留全部模块证据 |
| without_map_rag_and_constraints_gate | 0/29 | 无法证明地图类型和硬几何约束满足 |
| without_interaction_graph | 0/29 | 无法审计核心危险车与背景车的交互关系 |
| without_scene_fragment_composition | 0/29 | 无法证明使用了可复用交互片段而不是黑箱整场景生成 |
| without_resource_allocator | 0/29 | 无法证明背景车避开核心风险区域 |
| without_timing_and_risk_validation | 0/29 | 无法证明空间交叉形成了有效时序风险 |
| without_visualization_traceability | 0/29 | 无法进行论文级可视化审计与追踪 |

严格 disable/replay 消融已经补齐，module contribution 与 module sensitivity 作为补充的可解释性审计。论文主文优先使用 `baseline_comparison_v4` 与 `strict_module_ablation_v4`，证据审计表可放附录。

## 13. 指标汇总

论文主表建议分为五类指标。

### 13.1 语义指标

```text
road_type_acc
lane_count_acc
angle_constraint_acc
vehicle_count_acc
actor_role_acc
interaction_type_acc
dangerous_edge_acc
```

### 13.2 地图指标

```text
map_retrieval_success
map_generation_success
hard_constraint_satisfaction
angle_error_deg
route_template_available
conflict_point_available
```

### 13.3 轨迹指标

```text
trajectory_success
lane_departure_rate
reverse_motion_rate
route_direction_violation_rate
max_curvature
max_lateral_acc
heading_continuity_pass
validation_pass
```

### 13.4 风险指标

```text
target_ttc_hit
target_min_distance_hit
arrival_order_acc
collision_match
core_risk_valid
risk_phase_correct
```

### 13.5 多车与背景指标

```text
background_count_match
background_behavior_diversity
background_route_diversity
unexpected_collision_rate
core_risk_preservation
resource_conflict_rate
```

### 13.6 当前实测摘要

| 指标组 | 当前实测结果 | 数据来源 |
|---|---:|---|
| 结构化语义字段准确率 | 182/182，100% | `semantic_accuracy_v7` |
| 全矩阵 trajectory/validation pass | 29/29，100% | `full_mock_v15` |
| 方向合法性 | 29/29，100% | `full_mock_v15` |
| Primitive 执行与验证覆盖 | 13/13，100% | `primitive_coverage_v8` |
| Arrival order accuracy | 21/21，100% | `timing_semantics_v8` |
| Delta-t window hit | 21/21，100% | `timing_semantics_v8` |
| Risk phase correctness | 21/21，100% | `timing_semantics_v8` |
| 背景车数量匹配 | 4/4 density setting | `background_scaling_v6` |
| Core risk preservation | 4/4，100% | `background_scaling_v6` |
| Resource conflict rate | 0% | `background_scaling_v6` |
| PNG 自动完整性 | 58/58，100% | `visual_audit_v5` |
| 论文渲染规格通过率 | 58/58，100% | `publication_render_audit_v1` |
| 代表图委托终审通过率 | 18/18，100%，均分 4.86/5 | `visual_readability_final_v1` |
| 历史 live-LLM 成功率 | 54/71，76.06% | `live_llm_statistics_v2` |

## 14. 失败案例分析

失败分析是论文中非常重要的部分。每个失败 case 至少保存：

```text
原始 prompt
LLM 扩写结果
ScenarioQuery
选中/生成地图
ActorRolePlan
InteractionGraph
SceneFragment
trajectory
validation_report
visualization
temporal_visualization
failure_stage
failure_reason
```

建议将失败归类为：

| 类型 | 例子 |
|---|---|
| semantic_parse_error | 用户要求 Y 字，解析成 T 字 |
| map_constraint_error | 要求 150/150/60，但地图角度不匹配 |
| route_direction_error | 车辆沿车道反方向行驶 |
| invalid_core_interaction | 核心车来自同一入口，需要逆行才碰撞 |
| skill_missing | registry 中只有 metadata_only，没有 executor |
| primitive_geometry_error | 转弯轨迹折线、跳点、越界 |
| timing_error | 路径相交但时间错开 |
| background_interference | 背景车制造额外碰撞 |
| visualization_error | 方向箭头、道路边界或时间点不可读 |

### 14.1 当前失败案例目录

当前已经基于历史 smoke、full ablation 和 live-LLM 压力测试输出整理出第一版失败案例目录：

```text
输出目录：outputs/experiments/failure_analysis_v1
归档副本：outputs/experiments/paper_ready_v5/notes/failure_analysis
来源：smoke_initial / smoke_rq_v1 / smoke_strict_v1-v2 / full_mock_v1-v2 / live_smoke_v1-v6 / targeted live replays
失败样本数：23
```

输出文件包括：

```text
failure_analysis_report.json
failure_analysis_matrix.csv
failure_analysis_summary.md
cases/<source>__<case_id>/evidence_manifest.json
cases/<source>__<case_id>/evidence/
```

当前失败类型统计如下：

| 失败类型 | 数量 | 典型含义 |
|---|---:|---|
| background_interference | 3 | 背景车动作多样性不足，例如 Y 字或环岛背景车全都执行同类动作 |
| map_constraint_error | 6 | 地图类型、角度或硬几何约束不满足，例如 `150/150/60` 被等角 Y 字覆盖 |
| map_retrieval_error | 7 | LLM 输出过强 hard filter 或语义漂移，导致没有合适地图 |
| skill_missing | 2 | LLM/InteractionGraph 未规划到可执行核心危险片段 |
| validation_error | 4 | 轨迹已生成但 validation/risk 未通过，例如 live roundabout 横向加速度过大 |
| other_failure | 1 | 暂未归入上述类别的 primitive composition 类失败 |

每个失败 case 的 `evidence_manifest.json` 会记录原始 request、failure_stage、failure_reason、已有证据文件和缺失证据文件。这样论文中挑选 4 到 6 个典型失败案例时，可以直接从 `failure_analysis_v1/cases/` 中读取对应的 JSON、轨迹、validation report 和可视化图。

论文中可以选择 4 到 6 个典型失败图，说明中间文件如何帮助定位错误。

## 15. 推荐论文图表

| 图表 | 内容 |
|---|---|
| 系统流程图 | Natural Language -> Map-RAG -> InteractionGraph -> SceneFragment -> Primitive -> Validation |
| Map-RAG 示例图 | 同一 prompt 的 top-k 候选地图和最终生成地图 |
| InteractionGraph 图 | 车辆节点、危险边、背景边 |
| SceneFragment 组合图 | 核心危险片段 + 背景片段 |
| 轨迹可视化图 | lane direction、actor path、interaction point、closest pair |
| 时间可视化图 | t=0/1/2/3 下各车辆位置 |
| benchmark 成功率表 | 各地形、各场景成功率 |
| 消融表 | w/o Map-RAG、w/o Timing、w/o ResourceAllocator 等 |
| 失败类型柱状图 | 各阶段失败比例 |
| 背景车多样性图 | 不同车辆数量下路线类型分布 |

### 15.1 当前推荐图表目录

当前已经从 `paper_ready_v5/figures/sample_visualizations/` 的 58 张样例图中筛选出覆盖全部九类地形的代表图：

```text
输出目录：outputs/experiments/figure_catalog_v6
归档副本：outputs/experiments/paper_ready_v5/figures/figure_catalog
精选图数量：18
缺失文件：0
```

输出文件包括：

```text
figure_catalog_report.json
figure_catalog_matrix.csv
figure_catalog_summary.md
selected_figures/
contact_sheet.png
```

精选图覆盖以下典型能力：

| 图组 | 覆盖能力 |
|---|---|
| multi-lane lane-change trajectory/temporal pair | 变道超车风险、轨迹图与时间图对照 |
| four-way left-turn trajectory/temporal pair | 路口左转与对向直行冲突 |
| asymmetric-Y turn-collision trajectory/temporal pair | 显式角度约束下的非对称 Y 字路口 |
| roundabout exit cut-in trajectory/temporal pair | 环岛驶出切入风险 |
| ramp yield near-miss | 匝道汇入近失误 |
| roundabout background flow | 环岛背景车 enter/circulate/exit 多样性 |
| T-intersection background flow | T 路口背景车多样性 |
| Y-intersection background flow | Y 字路口背景车多样性 |

`contact_sheet.png` 可以作为人工快速筛图用的总览图；正式论文中建议优先使用 `selected_figures/` 中的单张高清 PNG。

### 15.2 当前统计图表目录

当前已经根据最终主实验与补充实验生成论文统计图表：

```text
输出目录：outputs/experiments/final_paper_charts_v3
归档副本：outputs/experiments/paper_ready_v5/figures/paper_charts
图表数量：5
```

输出文件包括：

```text
baseline_comparison.png
semantic_field_accuracy.png
timing_semantics.png
primitive_validation.png
background_risk_stability.png
paper_charts_report.json / paper_charts_matrix.csv / paper_charts_summary.md
```

这些图表分别对应基线比较、语义字段准确率、时序语义、Primitive 验证和背景规模稳定性。正式论文中可以直接使用 PNG，也可以用对应 CSV 按投稿模板重新绘制。

## 16. 论文表述边界

当前可以稳妥表述：

```text
系统实现了基于 LLM 的场景扩写和结构化解析。
系统实现了 Map-RAG 检索和部分按需地图生成。
系统实现了 InteractionGraph + SceneFragment 的模块二组织方式。
系统将 LLM 语义规划与确定性轨迹生成解耦。
系统输出完整中间文件，支持失败定位。
系统支持方向、轨迹、风险和背景车的多层验证。
```

需要谨慎表述：

```text
不要说系统已经覆盖所有自动驾驶场景。
不要说生成轨迹等价于真实人类驾驶轨迹。
不要把当前 TTC/碰撞近似说成高保真物理仿真。
不要把 metadata_only skill 写成完整可执行能力。
不要说系统是完全自主 Agent；更准确是 staged LLM-assisted pipeline。
```

建议论文措辞：

```text
RoadSceneAgent is a staged LLM-assisted and structure-constrained framework.
The LLM handles semantic expansion and interaction planning, while deterministic modules perform map retrieval, route binding, primitive execution, temporal alignment, and validation.
```

## 17. 最小可发表实验组合

论文初稿所需的核心组合已经完成：

1. RQ1 语义解析：证明自然语言能转为结构化场景。
2. RQ2 地图约束：证明 Map-RAG + generation 能满足道路类型、车道数和角度。
3. RQ3 InteractionGraph：证明核心危险车和背景车能被拆开。
4. RQ4 轨迹合法性：证明 primitive 轨迹不越界、不逆行、曲率可控。
5. RQ5 风险有效性：证明目标 TTC、min-distance 和 collision expectation 可控。
6. RQ6 背景车扩展：证明多车背景不会破坏核心交互。
7. 消融实验：证明 Map-RAG、InteractionGraph、SceneFragment、Timing、ResourceAllocator 都有贡献。
8. 鲁棒性实验：报告 71 次真实 LLM 运行的成功率、延迟、fallback 和失败类型。
9. 可视化实验：58/58 图片完整性与300 DPI出版规格通过，18 张代表图委托终审通过，均分4.86/5。

这套实验足以支撑论文主线：

```text
RoadSceneAgent 不是简单调用 LLM 生成轨迹，
而是把自然语言约束转化为道路结构、交互图和可复用片段，
再由确定性 primitive 和验证模块生成可执行轨迹级场景。
```

论文初稿和投稿版实验材料可以直接使用 `outputs/experiments/paper_ready_v5`。其中表格、统计图、58张场景图、18张精选图、视觉终审、出版规格审计和完成度审计均已归档并由 manifest 关联。
