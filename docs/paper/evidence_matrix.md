# RoadSceneAgent Paper Evidence Matrix

本文档冻结中文论文初稿可使用的定量结论、来源和表述边界。除非重新完成实验并更新
`outputs/experiments/EXPERIMENT_INDEX.md`，正文不得用历史版本覆盖下列结果。

## Authoritative Evidence

| 论文主张 | 权威指标 | 证据来源 | 正文允许表述 | 禁止表述 |
| --- | --- | --- | --- | --- |
| 固定基准约束满足 | 29/29 cases passed | `outputs/experiments/full_mock_v15/benchmark_report.json` | 在固定benchmark输入和mock-LLM条件下，29个预定义用例均满足对应地图、方向、轨迹、风险和背景验证约束 | 所有条件下生成成功率为100% |
| 道路配置覆盖 | 9种配置 | `outputs/experiments/full_mock_v15/benchmark_report.json` | 覆盖7类基础道路类型及2类Y形交叉口几何变体 | 覆盖9类基础道路类型 |
| 场景用例覆盖 | 29个用例 | `outputs/experiments/full_mock_v15/benchmark_report.json` | 29个代表性场景用例，涵盖安全关键交互与多车背景交通 | 29类安全关键场景 |
| 结构化语义字段 | 182/182 | `outputs/experiments/semantic_accuracy_v7/semantic_accuracy_summary.md` | 作者冻结benchmark中的182个结构化字段标签全部匹配 | 证明LLM在任意描述上达到100%语义准确率 |
| 地图缺失回退 | 3/3 | `outputs/experiments/map_generation_fallback_v1/` | 受控空地图库实验中的生成、重索引、检索和pipeline回退均成功 | 任意地图均可无失败生成 |
| Skill状态保护 | 2/2 | `outputs/experiments/metadata_rejection_v1/` | metadata-only Skill被拒绝，可执行Skill可进入轨迹生成 | 所有注册Skill均已实现 |
| Primitive执行覆盖 | 13/13 | `outputs/experiments/primitive_coverage_v8/` | 目标Primitive集合中的13项获得执行证据 | 所有可能驾驶行为均已覆盖 |
| 交互时序语义 | 21/21 | `outputs/experiments/timing_semantics_v8/` | 21项受测交互满足到达顺序、delta-t窗口和风险阶段要求 | 任意复杂交互均可准确调度 |
| 背景车扩展 | 0/2/4/6，4/4 passed | `outputs/experiments/background_scaling_v6/` | 同一地图上的四个背景密度设置均保持核心风险，资源冲突率为0 | 背景数量可无限扩展且风险完全不变 |
| 内部基线比较 | B0 3.45%，B1 24.14%，B2 31.03%，B3 0%，B4 34.48%，Ours 100% | `outputs/experiments/baseline_comparison_v4/` | 在同一29用例内部规范上，完整方法获得最高约束满足率 | 超越所有外部SOTA方法 |
| 严格模块消融 | Map-RAG 3.45%，InteractionGraph/SceneFragment 24.14%，Timing 0%，ResourceAllocator 34.48%，Refinement 75.86% | `outputs/experiments/strict_module_ablation_v4/` | 移除各模块会导致不同程度的约束满足率下降 | 每个模块在任何应用中都不可替代 |
| 真实LLM历史运行 | 54/71 = 76.06% | `outputs/experiments/live_llm_statistics_v2/` | 71次历史真实LLM pipeline运行中54次成功 | 真实LLM生成成功率为100% |
| 真实LLM回退 | 3/71 = 4.23% | `outputs/experiments/live_llm_statistics_v2/` | 3次运行触发fallback | fallback消除了所有LLM不确定性 |
| 真实LLM延迟 | mean 119.10 s，p50 115.50 s，p95 179.63 s | `outputs/experiments/live_llm_statistics_v2/` | 报告历史运行的端到端LLM阶段延迟统计 | 宣称实时生成 |
| 最新地形smoke证据 | 7/9原始通过，修复后2/2重放通过 | `outputs/experiments/live_smoke_v7/`与`live_failure_replay_v2/` | 九种地形配置均具有当前通过证据，同时保留历史成功率 | 将修复后覆盖改写为历史9/9成功率 |
| 可视化文件有效性 | 58/58 valid and nonblank | `outputs/experiments/visual_audit_v5/` | 输出图片均通过文件存在性和非空检查 | 等价于独立人工视觉评价 |
| 出版渲染检查 | 58/58，宽度1800 px、最低高度780 px、300 DPI | `outputs/experiments/publication_render_audit_v1/` | 受测图片满足预设出版渲染规格 | 已满足所有目标期刊排版标准 |
| 内部视觉审查 | 18/18，mean 4.86/5 | `outputs/experiments/visual_readability_final_v1/` | Codex受作者委托完成的内部视觉审查 | 专家盲评或独立用户研究 |

## Terminology Contract

| 中文术语 | 英文术语 | 定义边界 |
| --- | --- | --- |
| 参与者角色规划 | ActorRolePlan | 区分ego、risk、support和background actor |
| 交互图 | InteractionGraph | 以参与者为节点、交互关系为边的场景语义结构 |
| 场景片段 | SceneFragment | Skill在具体参与者与地图约束下的实例化结果 |
| 运动原语计划 | PrimitivePlan | 面向各actor的Primitive序列、路线来源和参数 |
| 时空轨迹 | TimedTrajectory | 含时间、位置、航向、速度和曲率的多actor轨迹 |
| 时空资源分配器 | ResourceAllocator | 管理核心冲突区域、道路资源和背景时间窗口 |
| 交互感知时序 | Interaction-aware Timing | 根据交互语义约束actor到达顺序和delta-t |

## Pending Evidence

以下内容未完成，不得出现在摘要、贡献列表或既成结论中：

- 运动学自行车模型下的低层轨迹可跟踪性结果；
- 风险语义在控制器跟踪后的保持率；
- 第三方独立冻结测试集上的泛化结果；
- 高保真CARLA闭环仿真结果；
- 真实人类驾驶轨迹分布一致性。

