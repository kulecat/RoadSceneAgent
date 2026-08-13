# OSM 地图采集与入库流程

本文档说明如何从 OpenStreetMap 小区域开始，生成 RoadSceneAgent 可检索的 `MapInfo` 地图资产。

## 1. 选择区域

先在地图网站或 Overpass Turbo 中找到一个很小的区域。第一批建议每个 bbox 只覆盖一个路口或一小段道路。

RoadSceneAgent 配置中的 bbox 顺序为：

```text
west,south,east,north
```

示例配置文件：

```text
data/map_sources/regions.yaml
```

可以先复制其中的 `demo_intersection_replace_me`，改成你自己的 `region_id`、`bbox_wsen`、`target_road_type` 和 `expected_tags`。

## 2. 下载 OSM

直接用 CLI 下载一个 bbox：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli download-osm `
  --bbox 116.3910,39.9040,116.3970,39.9090 `
  --output data/map_sources/bj_intersection_001/raw/osm.osm.xml
```

也可以从 `regions.yaml` 下载指定区域：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli download-region `
  --regions data/map_sources/regions.yaml `
  --region-id bj_intersection_001
```

## 3. 转换为 SUMO net.xml

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli convert-osm `
  --osm data/map_sources/bj_intersection_001/raw/osm.osm.xml `
  --net data/map_sources/bj_intersection_001/raw/net.xml
```

当前环境已通过 `pip install eclipse-sumo` 安装 Eclipse SUMO，`netconvert` 版本为 1.27.0。

## 4. 人工检查地图

建议用 SUMO GUI 或 netedit 打开 `net.xml` 进行人工筛选：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\Scripts\sumo-gui.exe' `
  -n data/map_sources/bj_intersection_001/raw/net.xml
```

检查重点：

1. 道路类型是否符合目标场景。
2. lane 数量和连接关系是否合理。
3. 是否存在转向、直行、汇入等需要的 route。
4. OSM 数据是否缺失严重。
5. 区域是否过大或路网过复杂。

## 5. 生成 MapInfo

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli build-map `
  --net data/map_sources/bj_intersection_001/raw/net.xml `
  --osm data/map_sources/bj_intersection_001/raw/osm.osm.xml `
  --map-id bj_intersection_001 `
  --output-dir data/maps/bj_intersection_001 `
  --road-type four_way_intersection `
  --tags intersection,left_turn,opposite_straight,urban `
  --description "A manually selected OSM four-way intersection suitable for unprotected left-turn conflict scenarios." `
  --region bj_intersection_001 `
  --bbox 116.3910,39.9040,116.3970,39.9090
```

输出文件：

```text
data/maps/bj_intersection_001/
  raw/
    osm.osm.xml
    net.xml
  bev.png
  map_info.json
  quality_report.json
```

## 6. 验证地图

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli validate `
  --map-info data/maps/bj_intersection_001/map_info.json
```

如果验证通过，再更新检索索引：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -c "from roadscene_agent.road_rag import MapDatabase; MapDatabase().load().write_index()"
```

## 7. 人工或 AI 描述

建议这样分工：

```text
lane centerline / lane graph / successors / predecessors: 来自 SUMO net.xml 解析
road_type / tags / description: 人工或 AI 辅助填写
route_templates: 先由程序自动生成，再人工修正
quality_report: 程序自动验证
```

不要让 AI 猜测几何和拓扑。AI 适合生成描述文本、标签建议和场景适配建议。

## 8. 候选地图表格

建议把你在 OpenStreetMap / Overpass Turbo 里找到的区域统一记录到：

```text
data/map_sources/regions.yaml
```

每条记录相当于表格里的一行：

```yaml
- region_id: paris_multilane_001
  enabled: true
  bbox_wsen: [2.3290, 48.8700, 2.3330, 48.8730]
  target_road_type: multi_lane_straight
  expected_tags:
    - multi_lane
    - straight
    - lane_change
    - cut_in
  required_osm_tags:
    lanes: "4"
  osm_way_ids:
    - 232183087
  description_hint: >
    A residential road candidate with lanes=4, selected from OSM tag
    inspection. Needs SUMO inspection before final use.
```

字段说明：

```text
region_id: 唯一地图候选名，后续会作为 map_id
enabled: 是否参与批处理
bbox_wsen: west,south,east,north
target_road_type: 你人工判断的道路类型
expected_tags: 你希望这个地图支持的检索标签
required_osm_tags: 你在 OSM/Overpass 看到的关键标签，作为人工记录
osm_way_ids: 相关 OSM way id，方便回查
description_hint: 人工或 AI 描述草稿
```

如果完整格式太麻烦，也可以按道路类型拆成多个简写 YAML：

```text
data/map_sources/four_way_intersection.yaml
data/map_sources/multi_lane_straight.yaml
data/map_sources/freeway_ramp.yaml
```

简写文件示例：

```yaml
road_type: multi_lane_straight
id_prefix: multi_lane_straight
defaults:
  enabled: true
  expected_tags:
    - multi_lane
    - straight
    - lane_change
    - cut_in
items:
  - bbox_wsen: [2.3290, 48.8700, 2.3330, 48.8730]
  - bbox_wsen: [2.3400, 48.8750, 2.3440, 48.8780]
```

程序会自动展开成：

```text
multi_lane_straight_001
multi_lane_straight_002
```

默认规则：

```text
region_id: id_prefix + 三位数字序号
enabled: 默认 true，除非 defaults 或 item 里写 false
target_road_type: road_type
expected_tags: defaults.expected_tags + item.expected_tags
required_osm_tags: 可以不填，后续由 OSM 标签分析工具补
osm_way_ids: 可以不填，后续由 OSM 标签分析工具补
description_hint: 可以不填，后续统一让 AI 补
```

## 9. 批量下载与处理

当 `regions.yaml` 里有多条 `enabled: true` 的候选区域后，可以一条命令批量处理：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli batch-build `
  --regions data/map_sources/regions.yaml `
  --map-sources-root data/map_sources `
  --maps-root data/maps `
  --continue-on-error
```

默认输出会按道路类型分组，例如：

```text
data/map_sources/four_way_intersection/four_way_intersection_001/raw/
  osm.osm.xml
  net.xml

data/maps/four_way_intersection/four_way_intersection_001/
  raw/
    osm.osm.xml
    net.xml
  bev.png
  map_info.json
  quality_report.json
```

批量构建默认不会覆盖已有地图。如果 `data/maps/four_way_intersection/` 里已经有
`four_way_intersection_001` 到 `four_way_intersection_005`，而新的 YAML 又从
`four_way_intersection_001` 开始编号，程序会自动写成：

```text
four_way_intersection_006
four_way_intersection_007
...
```

对应的原始数据也会写到：

```text
data/map_sources/four_way_intersection/four_way_intersection_006/raw/
```

如果 YAML 里保留了旧 bbox，程序会默认识别为 `skipped_existing_bbox` 并跳过，避免把同一个 bbox 重复入库。只有真正新增的 bbox 会继续生成新编号。

如果你确实想覆盖旧数据，可以显式加 `--overwrite-existing`：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli batch-build `
  --regions data/map_sources/four_way_intersection.yaml `
  --include-disabled `
  --overwrite-existing `
  --continue-on-error
```

如果你确实想把同一个 bbox 作为新地图重复入库，可以加 `--allow-duplicate-bbox`。

如果你使用按道路类型拆分的简写 YAML，可以直接批量处理整个目录：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli batch-build `
  --regions-dir data/map_sources `
  --map-sources-root data/map_sources `
  --maps-root data/maps `
  --continue-on-error
```

它会依次执行：

```text
download OSM
-> netconvert 转 net.xml
-> build MapInfo
-> render bev.png
-> validate
-> 写入 data/maps/<road_type>/<region_id>/
```

如果你想临时沿用旧的扁平目录结构，可以额外加 `--flat-output`，输出会回到 `data/maps/<region_id>/`。

如果批量处理中只有某一个 bbox 因为 Overpass 限流或网络问题失败，可以只重跑这一条：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli batch-build `
  --regions data/map_sources/freeway_ramp.yaml `
  --region-id freeway_ramp_003 `
  --include-disabled `
  --continue-on-error
```

如果你已经下载过 OSM，只想重新转换和生成：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli batch-build `
  --regions data/map_sources/regions.yaml `
  --skip-download `
  --continue-on-error
```

如果你已经有 `net.xml`，只想重新生成 `MapInfo`：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.map_builder.cli batch-build `
  --regions data/map_sources/regions.yaml `
  --skip-download `
  --skip-convert `
  --continue-on-error
```

## 10. Overpass 查询模板

多车道道路：

```overpass
[out:json][timeout:25];
(
  way["highway"]["lanes"]({{bbox}});
  way["highway"]["lanes:forward"]({{bbox}});
  way["highway"]["lanes:backward"]({{bbox}});
);
out tags geom;
```

带转向车道的路口：

```overpass
[out:json][timeout:25];
(
  way["highway"]["turn:lanes"]({{bbox}});
  way["highway"]["turn:lanes:forward"]({{bbox}});
  way["highway"]["turn:lanes:backward"]({{bbox}});
);
out tags geom;
```

红绿灯路口：

```overpass
[out:json][timeout:25];
(
  node["highway"="traffic_signals"]({{bbox}});
  way["highway"]["traffic_signals"]({{bbox}});
);
out tags geom;
```

匝道/高速汇入：

```overpass
[out:json][timeout:25];
(
  way["highway"~"motorway|trunk|primary"]["lanes"]({{bbox}});
  way["highway"~"motorway_link|trunk_link|primary_link"]({{bbox}});
);
out tags geom;
```
