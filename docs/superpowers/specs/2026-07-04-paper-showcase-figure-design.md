# RoadSceneAgent论文核心定性图设计规格

## 1. 目标

生成一张可以直接用于会议论文正文的四子图定性结果图。该图使用同一个四岔路口近失碰撞场景，逐层展示RoadSceneAgent从地图落地、交互建模、Primitive空间路径到时序风险验证的生成链路。

该图的首要目的不是展示场景数量，而是让审稿人快速理解RoadSceneAgent与直接轨迹生成方法的区别：系统通过InteractionGraph、SceneFragment、Primitive、Timing和Validation逐层构造可验证的轨迹级多车场景。

## 2. 展示场景

场景采用四岔路口左转与对向直行近失碰撞：

- `ego`从一个合法incoming approach进入路口并执行左转。
- `risk_actor`从与ego不同的合法incoming approach直行通过路口。
- 两辆核心车辆在地图conflict region内形成近失交互，但不发生碰撞。
- 背景交通包含3辆车辆，分别执行直行、右转和低速左转或等价的多样化合法动作。
- 所有车辆沿route和lane的正方向行驶，不允许通过逆行、出口进入或轨迹回退制造风险。

目标风险范围：

- 全局最小中心距离为`0.8-1.5 m`。
- 高亮风险时刻的TTC为`0.8-1.2 s`。
- 核心车辆到达冲突区域的时间差约为`0.2-0.5 s`。
- `collision=false`，且背景车辆不存在非预期碰撞。
- TTC必须标注为高亮时刻TTC，不得将其错误描述为全程最小TTC。

## 3. 母场景与冻结不变量

候选搜索只用于选出唯一的`MasterScenario`。母场景一旦选定，四个子图不得重新生成或单独修改轨迹。

四个子图必须共享以下不变量：

- 相同`map_id`和道路几何。
- 相同actor数量、actor ID和角色。
- 相同车辆初始位置、航向和速度。
- 相同route bindings和lane方向。
- 相同AnchorPlan、PrimitivePlan和核心风险语义。
- 相同XYPath和TimedTrajectory。
- 相同相机边界、缩放比例和画布尺寸。
- 相同颜色映射和图例语义。

构图程序应保存`master_scenario_manifest.json`，其中记录上述字段及其稳定哈希。四个面板生成前必须检查map、actor初态、轨迹和相机哈希一致。任一不变量不一致时，整张图生成失败。

## 4. 四子图设计

### 4.1 子图(a)：Map Grounding and Actor Roles

仅显示：

- 四岔路口道路边界、车道中心线和行驶方向箭头。
- 所有车辆的相同初始位置。
- ego、risk actor和background actor角色颜色。
- incoming approach和目标出口的轻量标识。

该面板不显示完整未来轨迹、Timing标记或风险数值。

### 4.2 子图(b)：InteractionGraph and SceneFragments

在子图(a)基础上增加：

- ego与risk actor之间的危险交互边。
- core dangerous SceneFragment标识。
- background SceneFragment分组或安全关系标识。
- interaction type和角色关系的简短标签。

该面板保持车辆初态与相机视野不变，不显示最终时序结果。

### 4.3 子图(c)：Primitive Spatial Paths

在相同布局上增加：

- ego的`turn_left`空间路径。
- risk actor的`route_follow/fast_approach`空间路径。
- 背景车辆的合法多样化路径。
- interaction anchor和关键语义锚点。
- 必要的Primitive阶段标签。

该面板显示空间路径，但不显示时间点位置或最终风险指标。

### 4.4 子图(d)：Timed and Validated Near-miss

使用与子图(c)完全相同的空间轨迹，增加：

- 高亮风险时刻的车辆OBB或方向矩形。
- 具有衰减效果的历史轨迹尾迹。
- 最近距离连线和interaction point。
- 高亮时刻TTC、全局最小距离、时间差和collision状态。
- 简洁的`Validation Passed`状态。

该面板不得为了视觉效果改变车辆轨迹、起始状态或风险数值。

## 5. 视觉语言

统一使用以下语义色：

- ego：蓝色。
- risk actor：红色或高对比橙红色。
- background actor：低饱和绿色或灰绿色。
- interaction anchor：橙色星形。
- dangerous edge和最近距离连线：紫色或深红色。
- 道路边界：中性深灰；中心线和辅助线使用更浅灰色。

所有面板需要满足：

- 子图标签`(a)-(d)`位置一致。
- 同一actor在全部面板中颜色不变。
- 核心冲突区域位于视觉中心附近。
- 文字不遮挡车辆、轨迹和方向箭头。
- 在双栏论文宽度下仍可识别核心车辆、交互点和图例。
- 不使用PDF阅读器工具栏、选择框或截图边框等非论文元素。

最终图优先采用横向四面板布局。若双栏宽度下文字不可读，可采用`2x2`布局，但四个面板仍必须保持相同地图比例和相机边界。

## 6. 候选生成与选择

候选搜索发生在母场景冻结之前：

```text
生成候选母场景
-> 硬约束过滤
-> 交互质量评分
-> 视觉构图评分
-> 渲染Top候选
-> 逐图视觉审查
-> 参数反馈与重新生成
-> 选定并冻结MasterScenario
-> 分层渲染四个面板
```

候选参数可包括：

- 核心车辆起始纵向位置。
- 合法route组合。
- 目标速度与平滑速度曲线。
- interaction anchor位置。
- arrival delta和start time。
- 背景车辆route、初始位置、速度和动作阶段。
- Primitive style和合法范围内的横向偏移。

候选搜索不得直接手工拖动最终XY点，也不得修改冻结benchmark的权威实验结果。

## 7. 质量评价

### 7.1 硬性有效性Gate

以下任一条件失败即淘汰：

- 地图、路线和车道方向合法。
- 核心车辆来自不同incoming approach。
- 不存在倒车、逆行、瞬移、明显折线或lane departure。
- 曲率、近似横向加速度和速度连续性满足项目阈值。
- 风险发生在路口conflict region和正确Primitive阶段。
- 风险指标位于目标范围，且collision expectation一致。
- 背景车辆不存在额外碰撞，不破坏核心风险。

### 7.2 交互质量评分

评价以下内容：

- 核心路径具有清楚且自然的交叉关系。
- 左转轨迹平滑，直行轨迹稳定。
- 最近距离发生在交互锚点附近。
- 到达顺序和时间差可以从图中理解。
- 风险不是由两车机械同步或生硬冲向同一点形成。
- 背景车辆初始位置、速度和动作阶段具有差异。
- 背景交通增强场景复杂度，但不抢占核心冲突区域。

### 7.3 论文构图评分

评价以下内容：

- 核心交互在画面中心且占据适当面积。
- 核心车辆和轨迹颜色容易区分。
- 标签、图例、时间标记和路径不存在明显遮挡。
- 道路方向和route关系一眼可读。
- 四个面板能够形成明确的逐步增强叙事。
- 缩放至论文实际栏宽后仍具有可读性。

### 7.4 视觉人工审查

自动评分后，Codex必须查看实际渲染的Top候选，并针对以下问题给出书面判断：

- 轨迹交互是否自然且有视觉张力。
- 风险语义是否无需依赖长篇正文即可理解。
- 是否存在机械同步、背景车排列过齐、轨迹太平或构图失衡。
- 是否达到可直接进入会议论文正文的质量。

视觉审查不通过时，必须记录失败原因并返回候选生成阶段。不能仅因为所有JSON验证通过就接受图片。

## 8. 反馈迭代策略

- 风险过弱：调整arrival delta、核心速度或interaction anchor。
- 风险过强或发生碰撞：增大arrival delta或降低接近速度。
- 转弯轨迹生硬：增加转弯采样密度、调整Primitive profile或扩大有效路径长度。
- 背景车辆机械同步：随机化合法初始位置、速度、出发时间和动作阶段。
- 画面拥挤：调整背景route和时间，或修改标签布局；不修改冻结母场景的核心轨迹。
- 冲突点偏离构图中心：在母场景冻结前调整候选锚点或统一相机边界。
- 标签遮挡：仅调整可视化标注位置，不修改轨迹与指标。

每轮迭代应保存候选参数、失败原因、自动评分和视觉审查结论。默认最多执行5轮定向迭代；若仍无合格结果，应报告未达到论文展示标准，而不是强制输出。

## 9. 输出产物

最终输出目录包含：

```text
master_scenario_manifest.json
showcase_selection_report.json
candidate_contact_sheet.png
showcase_panel_a.png
showcase_panel_b.png
showcase_panel_c.png
showcase_panel_d.png
showcase_figure.svg
showcase_figure_300dpi.png
showcase_caption_zh_en.md
```

`showcase_selection_report.json`需要记录候选数量、淘汰原因、最终风险指标、交互质量评分、构图评分和Codex视觉审查结论。

## 10. 论文表述边界

- 最终图片应称为“精选定性案例”或“representative qualitative example”。
- 可以说明场景经过约束筛选和出版质量审查。
- 不得把该图片描述为随机采样的平均结果。
- 不得用该图片替代29-case benchmark、消融或鲁棒性实验。
- 后期编辑只允许拼版、裁剪、字体、图例和标签位置调整，不允许修改轨迹、到达时间和风险指标。

## 11. 验收标准

最终结果必须同时满足：

1. 四个面板的母场景不变量哈希一致。
2. 所有几何、方向、运动学、交互和背景验证通过。
3. 近失风险位于指定数值和语义范围。
4. 四面板逐步增强关系清楚，不是四次不同实验的拼接。
5. Codex视觉审查明确判定为可进入论文正文。
6. SVG可编辑，PNG为300 DPI且满足论文栏宽可读性。
7. 图注准确解释颜色、面板差异、风险时刻和指标口径。

