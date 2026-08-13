# RoadSceneAgent 地图检索与地图数据库设计

本文档参考论文 `Multimodal Large Language Model Driven Scenario Testing for Autonomous Vehicles` 中 OmniTester 的 RAG 思路，整理 RoadSceneAgent 第一阶段可落地的地图库构建与检索方案。

## 1. 论文中的地图 RAG 思路

论文的 Road/RAG 流程可以概括为：

1. 从 OpenStreetMap 获取指定区域的真实道路几何。
2. 使用 SUMO `netconvert` 将道路几何转换成 SUMO 可用的 `net.xml` 网络模型。
3. 使用 `sumo-gui` 渲染道路网络，生成 BEV 俯视图。
4. 用 VLM/LLM 根据 BEV 图、node/edge 文件和提示词生成道路结构文本描述。
5. 将道路描述转成 embedding，存入 ChromaDB。
6. 用户请求到来时，把目标场景描述也转成 embedding。
7. 从数据库中检索最相似的道路结构。
8. 将检索到的 node/edge 文件和道路描述作为上下文，辅助后续道路/车辆场景生成。

这个思路的关键点不是“检索历史危险案例”，而是“检索道路结构资产”。数据库中保存的是可复用的地图结构、BEV 表示、描述文本和向量索引。

## 2. RoadSceneAgent 应该借鉴什么

RoadSceneAgent 的定位与论文不同。论文更强调通过 LLM 生成新的 SUMO 道路网络；RoadSceneAgent 第一阶段更适合直接使用检索到的地图结构作为轨迹生成约束。

因此建议借鉴以下部分：

1. 地图数据库由多模态资产组成：BEV 图、lane/edge 几何、拓扑、文本描述、标签和向量。
2. 入库时先把复杂地图资产压缩成一段高质量 `road_description`。
3. 检索时不要只靠标签，也不要只靠 embedding；应使用“硬约束过滤 + 语义相似度排序 + 拓扑可行性校验”。
4. 检索结果不仅返回图片，还必须返回可计算的 lane graph、centerline、boundary 和 route candidates。
5. 后续生成失败时，应把失败原因反馈给地图检索或轨迹生成模块，例如“没有对向直行 lane”、“冲突点不存在”、“左转路线太短”。

不建议第一阶段照搬的部分：

1. 不必一开始接入 OSM、SUMO、ChromaDB、VLM 全链路。
2. 不必让 LLM 从零生成 node/edge 道路文件。
3. 不必把地图检索做成纯 embedding 检索，因为危险场景有很多硬拓扑条件。

## 3. 推荐的地图数据库记录格式

建议每个地图样本包含一个 `map_info.json`，结构如下：

```json
{
  "map_id": "intersection_001",
  "source": {
    "type": "manual",
    "region": null,
    "osm_bbox": null
  },
  "files": {
    "bev_image": "data/maps/intersection_001/bev.png",
    "map_info": "data/maps/intersection_001/map_info.json",
    "sumo_net": null,
    "sumo_node": null,
    "sumo_edge": null
  },
  "coordinate_system": "bev_pixel",
  "scale": 0.1,
  "road_type": "four_way_intersection",
  "description": "A four-way urban intersection with one unprotected left-turn route and one opposite straight route. The left-turn path crosses the opposite through lane near the center of the intersection.",
  "tags": [
    "intersection",
    "four_way",
    "left_turn",
    "opposite_straight",
    "straight_conflict",
    "urban"
  ],
  "topology": {
    "intersection_type": "four_way",
    "has_crosswalk": true,
    "has_left_turn_lane": true,
    "has_opposite_straight_lane": true,
    "has_merge_area": false,
    "has_ramp": false
  },
  "retrieval_features": {
    "supported_scenario_types": [
      "left_turn_conflict",
      "pedestrian_crossing"
    ],
    "available_maneuvers": [
      "left_turn",
      "straight",
      "right_turn"
    ],
    "conflict_patterns": [
      "left_turn_vs_opposite_straight"
    ],
    "min_lane_length_m": 30.0,
    "max_curve_complexity": "medium"
  },
  "lanes": [],
  "lane_graph": {
    "nodes": [],
    "edges": []
  },
  "route_templates": [
    {
      "name": "ego_left_turn",
      "maneuver": "left_turn",
      "lane_sequence": ["lane_1", "lane_5"]
    },
    {
      "name": "npc_opposite_straight",
      "maneuver": "straight",
      "lane_sequence": ["lane_8", "lane_9"]
    }
  ]
}
```

相比原始 `MapInfo`，这里新增了 `description`、`retrieval_features`、`source`、`files` 和 `route_templates`。这些字段让地图检索既能做语义匹配，也能做确定性可行性检查。

## 4. 地图库构建流程

第一阶段建议先做手工/合成小地图库：

1. 人工创建 3 到 5 个地图样本，例如四向交叉口、T 型路口、匝道、双车道直路、变道道路。
2. 为每个地图绘制或生成 `bev.png`。
3. 手工标注 lane centerline、lane boundary、successors、predecessors。
4. 构建 lane graph。
5. 写入 `description`、`tags`、`topology`、`retrieval_features` 和 `route_templates`。
6. 用脚本扫描 `data/maps/**/map_info.json`，生成 `map_index.json`。
7. MVP 阶段用规则过滤 + TF-IDF 相似度即可，不必马上上 ChromaDB。

第二阶段再扩展成论文式自动入库：

1. 给定 OSM bbox 或区域名，下载 OSM road geometry。
2. 使用 SUMO `netconvert` 转成 `net.xml`。
3. 使用 SUMO 或自定义绘图生成 BEV。
4. 解析 `net.xml` 得到 lane centerline、edge、connection 和 lane graph。
5. 使用 VLM/LLM 生成道路描述。
6. 使用 embedding 模型向量化描述。
7. 存入 ChromaDB 或 FAISS，同时保存原始地图资产。

## 5. 检索流程

推荐检索流程如下：

```text
用户自然语言需求
-> ScenarioQuery 解析
-> 硬约束过滤
-> 语义相似度排序
-> lane graph / route template 可行性校验
-> 冲突点预检查
-> 返回 MapInfo + route candidates
```

### 5.1 ScenarioQuery

先把自然语言需求解析成结构化查询：

```json
{
  "scenario_type": "left_turn_conflict",
  "required_road_types": ["four_way_intersection", "t_intersection"],
  "required_tags": ["left_turn", "opposite_straight"],
  "required_topology": {
    "has_left_turn_lane": true,
    "has_opposite_straight_lane": true
  },
  "actor_requirements": [
    {
      "role": "ego",
      "maneuver": "left_turn"
    },
    {
      "role": "npc",
      "maneuver": "straight",
      "relation": "opposite_direction"
    }
  ],
  "risk_requirements": {
    "target_ttc": 1.2,
    "collision_expected": false
  }
}
```

### 5.2 候选地图过滤

硬约束过滤优先于语义检索：

1. `road_type` 是否匹配。
2. `required_tags` 是否覆盖。
3. `required_topology` 是否满足。
4. 是否存在对应 `route_templates`。
5. lane graph 中是否存在可达路径。
6. 目标 actor 路径之间是否存在潜在冲突点。

### 5.3 排序评分

可用一个简单加权分数：

```text
score =
  0.35 * topology_score +
  0.25 * tag_score +
  0.20 * semantic_score +
  0.15 * route_feasibility_score +
  0.05 * map_quality_score
```

其中：

1. `topology_score` 来自布尔拓扑条件匹配。
2. `tag_score` 来自标签覆盖率。
3. `semantic_score` 来自 `description` 与用户需求的 TF-IDF 或 embedding 相似度。
4. `route_feasibility_score` 来自 lane graph 和 route templates。
5. `map_quality_score` 可由车道长度、曲率、边界完整度等决定。

## 6. MVP 实现建议

第一版建议实现这几个文件：

```text
roadscene_agent/
  data/
    maps/
      intersection_001/
        bev.png
        map_info.json
      straight_001/
        bev.png
        map_info.json
  road_rag/
    map_database.py
    map_retriever.py
    query_parser.py
    scoring.py
```

`map_database.py` 负责扫描和加载所有 `map_info.json`。

`query_parser.py` 先用规则词典解析常见危险场景，不必一开始依赖 LLM：

```text
无保护左转 / 左转冲突 -> left_turn_conflict
cut-in / 加塞 -> cut_in
变道 / lane change -> lane_change
行人横穿 -> pedestrian_crossing
汇入 / 匝道 -> merge_conflict
```

`map_retriever.py` 负责：

1. 根据 `ScenarioQuery` 过滤地图。
2. 对候选地图打分。
3. 返回最优 `MapInfo`。
4. 返回推荐的 route templates。

`scoring.py` 负责集中维护评分逻辑，避免检索逻辑散落到 Agent 中。

## 7. 与论文方法的核心差异

论文方法：

```text
检索道路结构示例
-> 作为上下文
-> 辅助 LLM 生成新的道路 node/edge
```

RoadSceneAgent 第一阶段建议：

```text
检索道路结构资产
-> 直接作为地图约束
-> 在该地图上生成 actor 路线和控制点
```

这样做更适合轨迹级场景生成，因为轨迹拟合、TTC、碰撞检测、车道约束都依赖稳定的几何结构。先把地图作为确定性输入，能明显降低 LLM 幻觉和不可执行输出的风险。

## 8. 第一阶段验收标准

地图检索模块可以用以下标准验收：

1. 输入“无保护左转与对向直行冲突”，能检索到四向或 T 型交叉口。
2. 返回的地图包含左转 route template 和对向直行 route template。
3. lane graph 可验证两条路线可达。
4. 两条 route centerline 能计算出冲突点。
5. 检索结果包含 BEV 图、MapInfo、route candidates 和匹配分数。
6. 如果没有满足条件的地图，能返回明确失败原因，而不是随便返回一个地图。

