# SUMO Synthetic Clean Map Library

本文档说明 RoadSceneAgent 中“干净合成路网库”的生成方式。这个库和 OSM 真实地图分开存放，主要用于稳定演示和后续基于描述的道路生成。

## 目标

OSM 地图适合保留真实道路来源，但城市区域经常包含复杂支路、碎片道路和不稳定车道连接。MVP 阶段建议同时维护一套 synthetic clean maps，用于下面这条流程：

```text
自然语言需求
-> 检索干净道路结构
-> 生成多交通参与者控制点
-> spline 平滑
-> 输出 trajectory.json
```

## 生成流程

当前采用 SUMO PlainXML + netconvert：

```text
nodes.nod.xml
edges.edg.xml
-> netconvert
-> net.xml
-> map_info.json
-> bev.png
-> quality_report.json
```

这样可以明确控制道路节点、边、车道数、形状、长度和拓扑关系，比直接从 OSM 裁剪更稳定。

BEV 预览图会额外绘制行驶方向箭头、对向车道分隔线和中央隔离带，方便区分同向多车道、无隔离双向道路和分隔式双向道路。

## 输出目录

生成地图默认放在：

```text
data/generated_maps/<road_type>/<generated_map_id>/
  raw/
    nodes.nod.xml
    edges.edg.xml
    generation_spec.json
    net.xml
  bev.png
  map_info.json
  quality_report.json
```

对应的原始 PlainXML 备份放在：

```text
data/generated_map_sources/synthetic_clean/<road_type>/<generated_map_id>/raw/
```

这两个目录和 `data/maps` 分开，避免与 OSM-derived maps 混淆。

## 基础命令

生成或覆盖全部 generated clean maps：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' scripts/generate_synthetic_clean_maps.py `
  --variant-count 2 `
  --seed 47 `
  --naturalness 0.65 `
  --roundabout-lanes 2 `
  --roundabout-shape circle `
  --curve-turn-angle 40 `
  --smooth-samples 64 `
  --overwrite
```

只生成某个道路类型：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' scripts/generate_synthetic_clean_maps.py `
  --only roundabout `
  --overwrite
```

只生成某张地图：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' scripts/generate_synthetic_clean_maps.py `
  --only generated_roundabout_001 `
  --overwrite
```

## 主要参数

`--seed` 控制随机种子，同一个 seed 会生成相同道路。

`--variant-count` 控制每类道路生成几个变体。

`--naturalness` 控制自然弯曲程度，越大越不规则，但不建议过大；常用范围是 `0.3` 到 `0.8`。

`--smooth-samples` 控制每条道路曲线的平滑采样点数，默认 `48`，想要更顺滑可以用 `64` 或 `96`。

`--no-smooth` 保留原始折线控制点，不做 Catmull-Rom 平滑插值。

## 直道与双向道路

当前会生成三类直道：

```text
generated_multi_lane_straight_xxx       单向多车道，适合 lane change / cut-in
generated_bidirectional_straight_xxx    无中央隔离的双向道路
generated_divided_straight_xxx          有中央隔离的双向多车道道路
```

可用参数：

```powershell
--straight-lanes 4
--bidirectional-lanes-each 2
--divided-lanes-each 2
```

直道不是完全数学直线，会带轻微横向弯曲，更接近真实道路。

## 高速主路

高速主路支持多车道和轻微自然曲线：

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' scripts/generate_synthetic_clean_maps.py `
  --only freeway_mainline `
  --freeway-mainline-lanes 4 `
  --naturalness 0.6 `
  --overwrite
```

## 弯道

`curve_road` 当前包含：

```text
generated_left_curve_road_xxx
generated_right_curve_road_xxx
generated_bidirectional_left_curve_road_xxx
generated_bidirectional_right_curve_road_xxx
generated_divided_left_curve_road_xxx
generated_divided_right_curve_road_xxx
generated_s_curve_road_xxx
```

可用参数：

```powershell
--curve-turn-angle 40
--curve-lanes 2
```

`--curve-turn-angle` 用于控制左转/右转弯道的整体转向角度。默认建议用 `30` 到 `40` 度，避免生成折返感过强的弯道；需要急弯时再显式调大。S 弯会自动生成左右交替曲率。

弯道不会再叠加随机左右摇摆。左弯/右弯采用稳定的圆弧加出入口直线，平滑阶段只做按弧长重采样，避免 Catmull-Rom 过冲造成局部反向曲率。

同向弯道适合弯道保持和同向跟驰；双向无隔离弯道适合对向会车、越线侵入、弯道视距不足；分隔式双向弯道适合更接近主干路或快速路的弯道场景。

## 三叉路口 / T 路口

T 路口已经按“三叉路口”处理，可以自定义三条道路的方位角和每个方向的车道数。角度单位是度，`0=east`，`90=north`。

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' scripts/generate_synthetic_clean_maps.py `
  --only t_intersection `
  --t-angles 185,8,103 `
  --three-way-lanes 3 `
  --overwrite
```

这样可以生成不完全垂直的三叉路口，而不是固定横平竖直的 T 字。

## 四向交叉口

四向交叉口支持设置每个 directed approach 的车道数：

```powershell
--four-way-lanes 3
```

后续如果需要更复杂的渠化路口，可以在这个生成器上继续扩展左转专用道、右转 slip lane 和中央导流岛。

## 环岛

环岛支持自定义岔路口方位、内部车道数和整体形状。角度单位是度，`0=east`，`90=north`。

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' scripts/generate_synthetic_clean_maps.py `
  --only roundabout `
  --roundabout-bearings 20,115,205,310 `
  --roundabout-lanes 2 `
  --roundabout-shape peanut `
  --overwrite
```

支持的环岛形状：

```text
circle
ellipse
oval
peanut
teardrop
kidney
rounded_triangle
rounded_square
offset_circle
asymmetric_blob
```

默认使用双车道圆形环岛，保证演示图稳定清晰；如果需要更多变化，再显式选择椭圆、鸡蛋型或其他不规则形状。

## 当前地图类型

每个 variant 会生成以下地图：

```text
multi_lane_straight:
  generated_multi_lane_straight_xxx
  generated_bidirectional_straight_xxx
  generated_divided_straight_xxx

freeway_mainline:
  generated_freeway_mainline_xxx

four_way_intersection:
  generated_four_way_intersection_xxx

t_intersection:
  generated_t_intersection_xxx

freeway_ramp:
  generated_freeway_merge_xxx

curve_road:
  generated_left_curve_road_xxx
  generated_right_curve_road_xxx
  generated_bidirectional_left_curve_road_xxx
  generated_bidirectional_right_curve_road_xxx
  generated_divided_left_curve_road_xxx
  generated_divided_right_curve_road_xxx
  generated_s_curve_road_xxx

roundabout:
  generated_roundabout_xxx
```

## 距离信息

SUMO PlainXML 和 `net.xml` 使用米制坐标。RoadSceneAgent 解析后的 `map_info.json` 中：

```text
coordinate_system: sumo_world
scale: 1.0
lane.centerline: 单位为米
lane.length: 来自 SUMO net.xml，单位为米
```

每张地图的 `raw/generation_spec.json` 也会保存每条 edge 的 `estimated_length_m`，便于检查道路尺寸。

## 后续建议

检索时可以优先选择带 `synthetic` 和 `clean` 标签的地图，先保证轨迹生成、TTC、碰撞检测和可视化链路稳定。等后续轨迹生成模块稳定后，再逐步混入 OSM-derived maps，提高真实地图多样性。
