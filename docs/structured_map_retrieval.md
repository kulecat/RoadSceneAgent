# Structured Map Retrieval

当前 Road-RAG / Map Retrieval 阶段默认只使用干净合成地图库：

```text
data/generated_maps/
```

检索流程：

```text
自然语言需求
-> parse_scenario_query
-> ScenarioQuery
-> MapRetriever
-> RetrievalReport
-> MapInfo + route_candidates + conflict_points
```

## 支持的典型查询

```text
生成一个无保护左转与对向直行车辆冲突的危险场景
生成一个高速 cut-in 加塞危险场景
生成一个匝道车辆汇入主路的危险场景
生成一个无隔离双向弯道上对向车辆越线侵入的危险场景
生成一个中央隔离双向弯道上的对向车辆危险场景
生成一个环岛入口汇入冲突危险场景
```

## 命令行示例

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.road_rag.cli `
  '生成一个无隔离双向弯道上对向车辆越线侵入的危险场景' `
  --top-k 2
```

输出会包含：

```text
query: 结构化后的检索需求
results[].map_id: 命中的地图
results[].bev_image: BEV 预览图路径
results[].routes: 推荐 route/lane
results[].conflict_points: 若场景需要冲突点，则返回候选冲突点
```

## 当前定位

这个模块不是复杂语义 RAG，而是结构化地图检索器。它优先使用 road_type、tags、topology、route_templates 和轻量 TF-IDF 文本分数进行排序。后续 Multi-Agent 轨迹草图生成模块可以直接消费检索返回的 `MapInfo` 和 `route_candidates`。
