# RoadSceneAgent：基于交互图与可复用场景片段的自动驾驶轨迹级场景生成框架

> 中文期刊长稿初稿。本文档尚未绑定具体期刊模板；图号、表号和参考文献格式将在确定投稿期刊后统一调整。

## 摘要

安全关键场景是自动驾驶系统仿真测试与安全验证的重要基础，但真实道路中的危险交互具有低频、长尾和组合复杂等特点，依赖人工逐项配置道路、参与者、行为和时序关系，成本较高且难以扩展。近年来，大语言模型为自然语言驱动的场景生成提供了新的交互入口，但仅完成文本到仿真脚本、道路路线或行为标签的转换，仍难以保证地图结构、车辆行驶方向、空间轨迹与风险时序之间的一致性。针对上述问题，本文提出RoadSceneAgent，一种基于交互图与可复用场景片段的自动驾驶轨迹级场景生成框架。该框架将大语言模型的职责限制在场景扩写、结构化语义解析和交互规划层，不依赖模型直接生成二维坐标或最终轨迹；随后由确定性模块完成道路结构检索与按需生成、参与者角色分解、交互图构建、场景片段检索、地图绑定、运动原语执行、时序校准、风险修正及全局验证。本文以InteractionGraph描述车辆之间的危险或安全关系，以SceneFragment作为Skill复用的基本单元，并使用Frenet运动原语将语义运动骨架转换为包含位置、航向、速度与时间的多车TimedTrajectory。针对“空间路径相交但时间不冲突”以及“背景车辆破坏核心风险”等问题，框架进一步引入交互感知时序和时空资源分配机制。实验覆盖9种道路配置，包括7类基础道路类型和2类Y形交叉口几何变体，共设置29个代表性场景用例，涵盖安全关键交互与多车背景交通。在固定benchmark输入和mock-LLM条件下，29个用例均满足对应的地图、方向、轨迹、风险和背景验证约束；此外，13项目标运动原语均获得执行证据，21项受测交互满足预设到达顺序、时间差窗口和风险阶段要求。71次历史真实LLM pipeline运行中有54次成功，表明确定性约束能够缓解但不能消除模型输出波动。结果说明，RoadSceneAgent能够将开放式自然语言需求转化为结构明确、可解释且可验证的轨迹级多车场景资产，为自动驾驶仿真测试提供一种工程可落地的组合式生成路径。

**关键词：** 自动驾驶测试；场景生成；大语言模型；交互图；运动原语；轨迹验证

## 1 引言

### 1.1 研究背景

自动驾驶系统需要在复杂道路结构、密集交通参与者和长尾危险行为下保持稳定性能。与普通道路数据相比，真正能够暴露规划与控制缺陷的安全关键场景出现频率较低，直接依赖自然驾驶数据进行覆盖往往需要巨大的采集成本。仿真测试因其可重复、可控制和无现实安全风险等特点，已成为自动驾驶研发的重要验证手段。SafeBench等工作进一步表明，将多类安全关键场景、生成算法、驾驶路线和评价指标放入统一环境，有助于比较自动驾驶系统在不同风险条件下的表现[2]。

现有仿真场景通常由道路、参与者、行为、触发条件和环境参数共同定义。对简单场景而言，工程人员可以使用脚本或领域专用语言完成配置；但当需求包含特殊路口角度、多辆背景车、连续动作以及指定风险关系时，配置任务会迅速变得复杂。例如，“主车在非对称Y形路口转弯后变道，并与来自另一入口的车辆形成追尾风险”同时涉及道路几何、路线方向、动作阶段、参与者角色、交互位置和到达时间。若这些要素被分别配置而缺少统一约束，生成结果容易出现车辆逆行、地图结构不匹配、轨迹折线、交互点位于车辆身后或危险车辆错时通过等问题。

大语言模型为降低场景描述门槛提供了新的可能。用户可以通过自然语言描述车辆数量、道路类型和危险行为，由模型补充参与者动机并生成结构化计划。ChatScene将自然语言描述拆解为行为、道路几何和出生位置等要素，再检索Scenic代码片段并在CARLA中形成可执行场景[3]；Text2Scenario使用层次化场景资源与DSL语料完成文本需求到可操纵仿真表示的转换[5]；OmniTester则结合多模态大语言模型、检索增强和SUMO工具生成道路与车辆配置[6]。这些研究证明了语言模型在场景配置中的潜力，同时也提示一个关键问题：语言理解能力并不等价于轨迹可执行性。模型输出仍需要地图拓扑、路线方向、车辆运动和风险指标等确定性约束。

### 1.2 研究问题

本文关注从自然语言需求到轨迹级多车场景资产的生成过程。与直接输出仿真代码不同，轨迹级场景需要明确每个参与者在连续时间内的位置、航向、速度和交互关系，并能够在生成后检查其几何与风险语义。围绕这一目标，现有方法仍面临以下问题。

第一，文本语义与地图结构容易脱节。道路类型、车道数量、路口分支角度和行驶方向属于硬约束，而大语言模型生成的描述可能忽略或改写用户给出的显式条件。若地图检索只依赖模糊语义相似度，Y形路口可能被错误映射为普通T形路口，或者用户要求的四车道被匹配到双车道地图。

第二，完整场景模板的复用粒度过大。若按“某类地图上的某个多车事故”建立专用Skill，车辆数量、道路类型或背景交通稍有变化就需要增加新的实现。实际上，多车场景往往由一个核心危险交互和若干安全背景行为组成，其可复用部分是参与者之间的交互片段，而不是整张地图上的完整场景。

第三，空间路径与风险时序没有天然一致性。两条轨迹在二维平面中相交，并不意味着两辆车会在相近时间到达冲突区域。切入、追尾、汇入和转弯冲突具有不同的先后到达规则，若只对轨迹长度按恒定速度赋时，可能得到几何上相交但没有风险的结果。

第四，背景交通与核心危险交互之间存在资源竞争。多个背景片段单独生成时可能都是安全的，但组合后可能占用核心冲突点、阻塞目标车道、引入额外碰撞或改变核心车辆的最小距离。因此，多车扩展不能等价于随机添加车辆，而需要管理道路与时间资源。

第五，LLM输出具有波动性。相同需求在不同调用中可能产生不同的场景类型、角色关系或地图标签。若系统直接执行未经校验的输出，模型错误会传递至地图与轨迹层。如何保留自然语言交互的灵活性，同时用确定性模块控制最终结果，是工程应用中的核心矛盾。

### 1.3 本文思路

针对上述问题，本文提出RoadSceneAgent。系统首先通过语言模型或规则回退将用户请求扩写为结构化场景需求，并构造地图检索约束；在选定或生成具体地图后，再利用地图的lane、route和conflict point信息进行第二次场景细化。随后，系统将参与者划分为ego、risk actor、support actor和background actor，以InteractionGraph表示交互边，并从SkillMetadata注册表中检索满足参与者数量、角色和地图条件的可执行SceneFragment。多个片段经过ResourceAllocator完成时空资源预留后，被转换为面向各actor的PrimitivePlan。最后，确定性运动原语在Frenet或route-local坐标中生成空间路径，交互感知时序模块围绕interaction anchor安排到达顺序，风险修正模块在道路走廊内调整局部轨迹，验证模块检查方向、车道、曲率、横向加速度、碰撞和风险指标。

这一设计形成了“LLM语义层—结构约束规划层—轨迹生成与验证层”的三层架构。LLM不直接决定lane_id、XY坐标或最终轨迹；任何Skill只有在注册状态为executable且地图条件满足时才能进入轨迹生成。由此，系统能够将语言模型的开放语义能力与确定性几何和安全约束结合起来。

### 1.4 主要贡献

本文的主要贡献如下。

1. 提出一种自然语言驱动、道路结构约束的轨迹级自动驾驶场景生成框架，将地图检索/生成、交互规划、轨迹生成、时序校准和全局验证组织为可追踪的数据链路。
2. 提出基于InteractionGraph与SceneFragment的组合式Skill复用机制，将复杂多车场景拆分为核心危险片段和背景交通片段，使Skill按交互逻辑而非完整道路场景复用。
3. 提出交互感知时序、风险车辆局部修正与时空资源分配方法，使目标交互在符合语义的时间窗口内发生，并降低背景交通对核心风险的干扰。
4. 构建覆盖9种道路配置和29个代表性场景用例的内部验证体系，通过结构化语义、地图回退、Primitive覆盖、风险时序、背景扩展、内部基线、严格消融和历史真实LLM调用等实验分析框架的有效性与局限。

## 2 相关工作

### 2.1 自动驾驶安全关键场景生成与测试

自动驾驶场景生成方法可以大致分为人工规则、程序化描述、搜索优化、对抗生成和数据驱动生成等类别。人工规则和模板方法具有较强可解释性，但面对道路与行为组合增长时需要大量维护。搜索与对抗方法通常以碰撞率、最小距离或自动驾驶系统性能为目标，能够发现高风险参数，却容易受限于预先定义的场景模板。数据驱动方法通过学习真实轨迹分布获得更自然的交通行为，但对数据规模、场景标注和训练分布依赖较强，且对特定语义条件的精确控制并不容易。

SafeBench建立了统一的自动驾驶安全评估平台，在CARLA环境中集成多类安全关键场景、场景生成算法和自动驾驶策略，并通过碰撞、路线完成等指标进行比较[2]。其重点是自动驾驶系统在统一测试场景下的性能，而本文关注更上游的场景资产构建问题，即如何从自然语言需求得到结构化、方向合法且风险可验证的多车轨迹。本文生成结果可作为后续仿真平台的输入，但当前实验本身不等同于完整自动驾驶闭环测试。

### 2.2 程序化与LLM驱动的场景生成

Scenic通过概率程序描述场景中的对象、空间关系和分布，使用户能够以声明式方式定义用于训练和测试的场景[1]。这类DSL为场景可执行性提供了良好基础，但仍要求用户理解相应语法和仿真接口。大语言模型的引入降低了这一门槛。ChatScene使用LLM生成并拆分安全关键场景描述，通过知识检索获得Scenic代码片段，再组装为CARLA可执行场景；其试验进一步使用SafeBench和强化学习ego车辆评价生成场景[3]。Text2Scenario将复杂场景分解为层次化元素，并通过多阶段提示从场景材料库和DSL语料中匹配可执行表示[5]。OmniTester设置Interpreter、Net Generator和Vehicle Generator等角色，利用多模态LLM、RAG和自改进机制生成SUMO道路与车辆场景[6]。

上述工作主要解决自然语言到脚本、DSL或仿真配置的映射问题。RoadSceneAgent与其互补：本文强调显式的轨迹级中间表示，将语言模型输出限制在语义规划层，由确定性模块生成TimedTrajectory并验证其方向、几何和风险关系。该差异并不意味着现有方法均直接生成坐标，而是表明从可执行脚本到可检查时空轨迹之间仍存在值得单独建模的中间层。

### 2.3 检索增强的交通场景生成

检索增强能够利用已有地图、行为或场景先验提高条件生成的可控性。RealGen学习交通场景的潜在表示，通过检索相似或互补样本并组合其行为，支持场景编辑、行为组合与关键场景生成[4]。其目标是从数据中获得具有真实分布先验的可控交通场景。RoadSceneAgent同样采用“检索后生成”的思路，但检索对象和后续机制不同：本文的Map-RAG检索结构化道路资产，包括lane centerline、boundary、lane graph、route template和conflict point；Skill检索则面向显式InteractionGraph中的交互边。系统当前不训练交通生成模型，也不声称复现真实人类驾驶分布。

### 2.4 轨迹级多车交互与验证

轨迹级场景不仅需要生成空间路径，还需要描述时间、速度和参与者之间的相对关系。Frenet坐标能够将纵向进度与横向偏移分离，便于表达车道保持、换道、侵入和汇入等动作。对于危险交互，常用评价包括最小距离、预计碰撞时间TTC、冲突点到达时间差和碰撞一致性。对于横向交叉事件，PET等冲突区时间指标通常比单一TTC更具解释性；对于纵向追近，TTC则更适用。

本文将验证划分为几何、运动学、交互和背景四类，并保留ActorRolePlan、InteractionGraph、SceneFragment、AnchorPlan、FrenetPath、XYPath与TimedTrajectory等中间结果。与仅输出最终视频或脚本相比，这种分层表示可以定位错误来自语义分解、地图绑定、空间路径、时序还是风险校准。需要说明的是，本文当前的碰撞和TTC计算属于轨迹级工程近似，而非高保真车辆刚体动力学仿真。

### 2.5 方法定位

表1概括本文与几类相关方法的主要区别。该表用于说明输出层次与控制机制差异，不构成对所有现有方法性能的直接实验比较。

**表1 相关方法类型与本文定位**

| 方法类型 | 典型输出 | 主要特点 | RoadSceneAgent关注点 |
| --- | --- | --- | --- |
| 概率场景语言 | Scenic/OpenSCENARIO脚本 | 可声明对象与空间关系 | 显式TimedTrajectory及逐层验证 |
| LLM文本到仿真 | DSL、道路或车辆配置 | 自然语言交互灵活 | LLM语义与确定性轨迹生成解耦 |
| 数据驱动交通生成 | 多车rollout | 具备数据分布先验 | InteractionGraph与可解释片段组合 |
| 对抗式场景搜索 | 高风险参数或场景 | 以测试目标为优化依据 | 语义时序、背景资源与约束满足 |

## 3 问题定义与系统概览

### 3.1 任务定义

给定用户自然语言请求$Q$、结构化地图库$\mathcal{D}_M$和Skill注册表$\mathcal{D}_S$，本文目标是生成与请求语义一致的多车时空轨迹以及验证报告。为区分系统内部规划与最终结果，定义结构化中间计划为

$$
Z=(M,A,G,F,P),
$$

其中，$M$表示选定或生成的道路地图及lane graph，$A$表示参与者集合与ActorRolePlan，$G$表示InteractionGraph，$F$表示实例化后的SceneFragment集合，$P$表示面向各参与者的PrimitivePlan。最终输出定义为

$$
Y=(T,V),
$$

其中$T$为TimedTrajectory集合，$V$为ValidationReport。完整映射可以写为

$$
Q \xrightarrow{\text{semantic planning}} Z
  \xrightarrow{\text{deterministic execution}} Y.
$$

这一形式化刻意不把语言模型文本视为最终场景。只有当中间表示通过schema校验、Skill状态检查、地图绑定和资源分配后，系统才进入轨迹生成。

### 3.2 核心表示

ActorRolePlan记录每个actor的标识、类型、功能角色与语义角色。功能角色至少包括ego、risk_actor、support_actor和background_actor。InteractionGraph记为$G=(N,E)$，节点$n_i\in N$对应参与者，边$e_{ij}\in E$描述参与者之间的interaction type、priority、target TTC、target minimum distance、collision expectation和temporal rule。危险边用于检索核心SceneFragment，安全边或未参与核心危险的节点用于背景片段规划。

SkillMetadata描述可复用交互模板的参与者数量、角色集合、地图前置条件、所需Primitive、时序规则、安全约束和状态。状态字段包括executable、metadata_only、experimental和deprecated。metadata_only条目可以参与能力报告，但不能进入轨迹执行，从而避免系统为尚未实现的Skill生成看似合理但缺乏执行器支持的结果。

SceneFragment是Skill在具体actor和地图需求上的实例化结果，包括actor集合、route source、occupied region、primitive plan、timing plan和状态。它是本文的复用基本单元。一个完整场景由一个核心危险片段、零到多个背景片段、资源分配结果和全局验证目标组成。PrimitivePlan进一步把片段翻译为每个actor需要执行的原语序列，例如ego执行follow、lane_change和lane_keep，risk actor执行fast_approach，背景车辆执行route_follow。

TimedTrajectory为每个actor保存时间$t$、二维位置$(x,y)$、航向角$\psi$、速度$v$和曲率$\kappa$，同时保留角色、route lanes和start time。ValidationReport则按几何、行为与风险维度记录是否通过、失败样本与修复建议。

**表2 核心符号与表示**

| 符号 | 表示 | 主要内容 |
| --- | --- | --- |
| $Q$ | 自然语言请求 | 道路、参与者、动作和风险需求 |
| $M$ | MapContext | lane、boundary、lane graph、route、conflict point |
| $A$ | ActorRolePlan | actor类型、角色与核心/背景划分 |
| $G$ | InteractionGraph | 交互节点、危险/安全边及时序目标 |
| $F$ | SceneFragment集合 | Skill实例、占用区域、路线来源 |
| $P$ | PrimitivePlan | actor原语序列与参数 |
| $T$ | TimedTrajectory | 时间、位置、航向、速度与曲率 |
| $V$ | ValidationReport | 几何、运动学、交互与背景验证 |

### 3.3 三层架构与数据流

RoadSceneAgent包含三层，如图1所示。LLM语义层负责初始场景扩写、ScenarioQuery构造和地图感知细化。结构约束规划层负责Map-RAG、ActorRolePlan、InteractionGraph、SceneFragment检索与ResourceAllocator。轨迹生成与验证层负责地图绑定、AnchorPlan、Primitive执行、XY转换、时序校准、风险修正、验证和导出。

![图1 RoadSceneAgent三层架构与端到端数据流](figures/system_architecture.png)

*图1 RoadSceneAgent三层架构与端到端数据流。语言模型不直接输出最终XY坐标或可执行轨迹。*

系统采用两次语义扩写。第一次扩写在未知具体地图时提取road type、车道数、分支角度和参与者需求，用于检索或生成地图；第二次扩写在选定地图后，将map summary、route candidates和conflict points反馈给LLM或规则模块，使行为描述与实际可用路线对齐。若任一LLM阶段失败，系统可以依次回退至轻量HTTP客户端和规则解析器。该回退提高了工程可用性，但不会消除语义能力差异，因此真实LLM稳定性需要单独报告。

**表3 主要模块的输入与输出**

| 模块 | 输入 | 输出 | 关键约束 |
| --- | --- | --- | --- |
| Scenario Expander | 用户请求 | 详细场景描述 | 保留车辆数量与显式几何条件 |
| Map-RAG | ScenarioQuery、地图约束 | RetrievalResult | road type、topology、tag、route可行性 |
| Actor Role Planner | 地图感知描述 | ActorRolePlan | 核心危险车与背景车分离 |
| InteractionGraph Builder | 角色计划、风险需求 | InteractionGraph | 仅一个核心危险片段进入第一版执行 |
| Skill Retriever | 交互边、地图信息 | SkillRetrievalReport | 仅executable Skill可执行 |
| Fragment Composer | Skill、actor、地图条件 | SceneFragment与PrimitivePlan | route source和角色一致 |
| ResourceAllocator | 核心与背景片段 | reserved regions | 核心时间窗优先，背景避让 |
| Primitive Executor | map binding、anchors、plan | FrenetPath与XYPath | 道路方向和corridor约束 |
| Timing/Refinement | XYPath、interaction policy | TimedTrajectory | 到达顺序、delta-t和局部偏移限制 |
| Global Validator | map、trajectory、risk target | ValidationReport | 几何、风险和背景条件一致 |

## 4 RoadSceneAgent方法

### 4.1 场景扩写与结构化语义解析

用户输入通常只包含少量关键信息，例如道路类型、车辆数量和事故关系。直接将其转换为轨迹会产生大量未定义变量，因此系统首先生成DetailedScenarioDescription，补充参与者标识、语义角色、动作阶段、触发原因和风险目标。扩写过程遵循两项优先级原则：用户显式给出的车辆数量、道路角度和车道数优先于模型补充内容；模型可以增加背景行为与事件链，但不得改变这些硬约束。结构化结果通过schema验证，空值、未知角色或未注册interaction type不会直接传递至轨迹层。

为兼顾LLM能力与系统稳定性，语义阶段采用阶段式调用而非自主工具调用Agent。每次调用只完成一个明确任务，输出JSON后交由代码校验。若LangChain入口超时或返回不可解析内容，pipeline可以回退到轻量客户端；若网络调用仍失败，则使用规则解析器产生保守的ScenarioQuery。这种设计使语义来源可被记录为langchain、lightweight、rules或rules_fallback，并在`llm_trace`中保存prompt、原始响应、解析结果和错误信息。

在地图选定后，系统进行map-aware refinement。输入除原始描述外还包括地图道路类型、lane摘要、route template和conflict point。该阶段的目的不是让LLM指定具体lane_id，而是让场景叙事只使用地图确实支持的动作，例如在具备left-turn route的路口安排左转车辆，在环岛地图中区分enter、circulate和exit。具体路线仍由确定性绑定模块选择。

### 4.2 Map-RAG与按需地图生成

Map-RAG的检索对象是预构建的结构化道路资产，而非历史事故文本。每个地图样本包含BEV图、lane centerline、左右边界、lane graph、route template、topology、tag和conflict point。ScenarioQuery给出required road types、required tags、topology、actor maneuver、relation和risk requirements。检索首先执行硬过滤：道路类型、显式拓扑、必须标签和路线条件不满足时，候选地图直接被拒绝；通过硬过滤的候选再进入排序。

候选地图综合分数定义为

$$
S_M=0.35S_{topo}+0.25S_{tag}+0.20S_{sem}+0.15S_{route}+0.05S_{quality},
$$

其中$S_{topo}$表示拓扑字段匹配比例，$S_{tag}$表示必须标签覆盖率，$S_{sem}$使用字符级TF-IDF余弦相似度度量查询和地图检索文本，$S_{route}$表示参与者所需路线是否可绑定，$S_{quality}$综合centerline、boundary、route template和lane graph完整度。显式几何条件不通过上述软分数补偿。例如用户指定三分支角度为$0^\circ$、$150^\circ$和$300^\circ$时，普通T形路口即使语义相似度较高也不应被视为合格结果。

若检索结果为空，orchestrator根据ScenarioQuery和map constraints调用干净合成地图生成器，生成后重建地图索引并重新检索一次。该过程使“检索不到”成为可解释的地图生成触发条件，而不是直接终止pipeline。当前受控实验验证了多车道直路、指定角度三分支路口和指定角度四分支路口等空库回退流程，但这不意味着任意真实道路拓扑都已获得生成支持。

### 4.3 ActorRolePlan与InteractionGraph

地图感知描述首先被转换为ActorRolePlan。系统将ego作为被测主体，将与其直接形成目标风险的车辆标记为risk_actor，将制造行为动机但不构成主要风险的车辆标记为support_actor，其余车辆归入background_actor。角色划分使“车辆数量”与“危险交互规模”解耦：一个八车场景可以由两车核心危险片段和六辆背景车组成，而不必检索专门的八车Skill。

InteractionGraph记为$G=(N,E)$。对于边$e_{ij}$，系统记录

$$
e_{ij}=(a_i,a_j,c,p,	au,d,\chi),
$$

其中$c$为interaction type，$p$为priority，$\tau$为目标TTC，$d$为目标最小距离，$\chi$为collision expected，边还包含到达顺序和允许的时间差区间。核心危险边优先级为dangerous，背景安全边为background。第一版执行流程只允许一个核心危险SceneFragment，同时支持任意数量的背景片段；多危险片段并发仍属于后续工作。

交互类型由场景语义和风险关系共同决定，包括lane-change overtaking、cut-in、rear-end、left-turn conflict、turn-vs-straight collision、merge conflict、opposite intrusion和roundabout merge/cut-in等。系统对同向追尾、交叉冲突和对向侵入采用不同的route relation检查，避免仅凭轨迹接近制造逆行碰撞。路口核心车辆必须从与语义一致的incoming approach进入，交互点必须位于路线前进方向上。

### 4.4 SkillMetadata检索与SceneFragment组合

SkillMetadata不是直接存放XY控制点的场景脚本，而是描述一个交互模板的角色约束和执行要求。其字段包括skill name、skill type、actor count、actor roles、interaction type、required map conditions、required primitives、temporal rule、safety constraints和status。Skill检索首先按interaction type与actor count形成候选，再检查道路类型、route maneuver、adjacent lane、conflict point和tag等条件。候选只有在状态为executable且所有硬条件满足时才能实例化；metadata_only条目只能出现在检索报告中。

SceneFragment保存Skill在当前场景中的actor集合、route source、occupied region、primitive plan和timing plan。图2展示了组合过程。核心危险边实例化为core fragment，背景actor由BackgroundSkillPlanner按照数量打包为单车route follow、安全跟车对、并行巡航对或platoon等背景片段。随后ComposedScenarioPlan记录一个核心片段和$N$个背景片段，并将其转换为统一PrimitivePlan。

![图2 InteractionGraph驱动的SceneFragment复用与组合](figures/scene_fragment_composition.png)

*图2 InteractionGraph驱动的SceneFragment复用。可复用对象是交互片段，而不是绑定某种道路的完整场景。*

当前可执行危险Skill覆盖转弯与直行冲突、变道超车、cut-in、对向侵入、汇入、追尾和环岛汇入等类别；背景Skill覆盖单车跟随路线、安全跟车、并行巡航和队列交通。注册表中的Skill数量不是本文覆盖能力的唯一证据，实验仅统计实际被Primitive执行链调用并通过验证的目标集合。

### 4.5 地图绑定、语义锚点与时空资源分配

SceneFragment中的route source仍是抽象语义，例如`ego_left_turn_route`、`risk_straight_route`或`roundabout_exit`。地图绑定模块从RetrievalResult提供的route candidates中选择满足maneuver、方向关系和入口关系的具体route template，并检查route中的lane是否存在、连接是否连续以及交互点是否位于前方。对cut-in和变道场景，还需绑定同向相邻车道；对汇入场景，需分别选择ramp route与mainline route；对环岛场景，需区分进入、环行和驶出走廊。

绑定完成后生成AnchorPlan。锚点采用lane/route-local坐标，而非预先写死的XY点。一般锚点可表示为

$$
q_k=(a_k,r_k,s_k,l_k,\phi_k),
$$

其中$a_k$为actor，$r_k$为route或lane，$s_k$为沿中心线的弧长，$l_k$为横向偏移，$\phi_k$为动作阶段。interaction anchor额外保存核心actor、目标actor、目标lane、目标TTC、最小距离和collision expectation。对于追尾场景，交互点位于同一路线上；对于转弯冲突，交互点来自两条可执行route的最近交叉区域；对于变道风险，交互点位于换道中段附近。

ResourceAllocator在轨迹生成前执行保守的初步分配。核心危险片段首先预留相关lanes、首个conflict point和默认核心时间窗。背景片段依次分配到核心窗口之后的非重叠时间段，并记录actor到fragment的归属。当前实现主要通过时间窗错开背景片段与核心风险，并在轨迹生成后再次计算背景间距；它尚不是连续时空占用优化器。因此，本文将其定位为轻量资源保护机制，而非全局最优交通调度算法。

### 4.6 基于Primitive的Frenet空间轨迹生成

Primitive是最小可复用运动单元，负责在已绑定的lane或route上生成连续运动骨架，不承担完整场景语义。对于参考中心线$r(s)=[x_r(s),y_r(s)]^T$，其单位法向量记为$n(s)$，Frenet点到笛卡尔坐标的转换为

$$
p(s,l)=r(s)+l\,n(s).
$$

lane_keep和route_follow沿中心线或route polyline采样；follow复用纵向路径并附加前车关系；turn_left、turn_right和merge沿已连接的route segments生成；cut-in、intrusion和recover通过横向profile控制偏移。跨lane/route连接处采用连续插值，避免直接连接稀疏端点形成折线。

换道横向变化使用五次smoothstep：

$$
h(u)=10u^3-15u^4+6u^5,\qquad
u=\frac{s-s_0}{s_1-s_0},
$$

$$
l(s)=l_0+[l_1(s)-l_0]h(u).
$$

该函数在起终点具有零一阶和二阶边界导数，有助于减少横向突变。系统还支持normal、aggressive late cut和cautious early drift三类profile；可选PrimitiveStyleConfig能够施加低频横向偏置，但所有偏移必须经过车道宽度、车辆宽度和安全margin形成的corridor clamp。默认`style=None`时，车辆仍采用稳定的中心线或标准换道轨迹，从而保持历史pipeline可重复性。

空间路径生成后，系统根据centerline切向计算yaw，并由离散路径估计curvature。控制点只是连续路径的稀疏采样结果，不再是轨迹生成源头。该处理顺序避免了“先随意生成XY控制点、再依赖spline修补”的不稳定方式。

### 4.7 交互感知时序校准与风险修正

Primitive首先决定车辆“走哪里”，Timing模块再决定车辆“何时到达”。对于actor $i$，若从起点到interaction anchor的路径距离为$d_i$，目标速度为$v_i$，其到达时间近似为

$$
t_i=t_i^0+\frac{d_i}{v_i},
$$

其中$t_i^0$为start time。定义risk actor相对reference actor的到达时间差为

$$
\Delta t=t_{risk}-t_{ref}.
$$

不同交互语义对应不同的$\Delta t$关系。cut-in要求risk actor通常早于ego进入间隙；lane-change close interaction要求目标车道车辆略早或近似同时到达；rear-end要求后车晚于前车到达同一区域但具有更高闭合趋势；left-turn和merge conflict要求车辆在冲突点附近近似同时。系统根据policy中的delta-t目标反推risk actor start time，若产生负时间，则整体时间轴向后平移。

仅调整时间仍可能得到过于标准的中心线风险轨迹。InteractionRefiner以ego的初始TimedTrajectory为参考，在risk actor的fast_approach、cut_in、intrusion或merge阶段施加局部横向偏置。设interaction位置为$s_I$，窗口半径为$L$，平滑权重为

$$
w(s)=\frac{1-\cos(\pi\max(0,1-|s-s_I|/L))}{2},
$$

则修正后的横向偏移可表示为

$$
l'(s)=l(s)+w(s)\operatorname{clip}(l_{target}(s),-l_{max},l_{max}).
$$

$l_{max}$由lane width和aggressiveness共同限制。修正后重新计算yaw和curvature，但不在该阶段改变速度profile，也不允许risk actor离开道路corridor。图3展示空间修正和到达时间对齐的关系。

![图3 交互感知时序与受约束风险修正](figures/timing_refinement.png)

*图3 空间路径先生成，语义时序再围绕interaction anchor对齐；风险车辆只在合法走廊内进行局部修正。*

### 4.8 全局验证与结果导出

验证模块不只输出单个passed字段，而是保留分项证据。几何验证检查actor是否接近允许lane或绑定route corridor、是否出现反向运动以及航向变化是否连续。运动学验证计算最大曲率和近似横向加速度

$$
a_{lat}=v^2|\kappa|.
$$

对于两条时间轨迹$T_i$与$T_j$，离散最小中心距离为

$$
d_{min}=\min_t\|p_i(t)-p_j(t)\|_2.
$$

TTC通过相对位置在相对速度方向上的闭合率近似估计。若相对距离为$r$、相对速度为$\dot r$，闭合速度为

$$
v_c=-\frac{r^T\dot r}{\|r\|_2},
$$

在$v_c>0$时计算$TTC=\|r\|_2/v_c$。系统还检查collision expectation、arrival order、risk phase及背景actor之间的非预期冲突。需要强调，当前collision主要依据中心距离阈值近似，并未实现完整车辆OBB重叠；PET也尚未作为权威benchmark结果。因此二者在表4中分别标记为当前近似和待补指标。

**表4 验证指标分类及适用范围**

| 类别 | 指标 | 当前状态 | 适用场景 |
| --- | --- | --- | --- |
| 几何 | lane/route corridor、方向、倒车、航向连续性 | 已实现 | 全部actor |
| 运动学 | curvature、$a_{lat}$、时间连续性 | 已实现 | 全部轨迹 |
| 纵向风险 | TTC、最小距离、collision expectation | 已实现的轨迹级近似 | 追尾、跟车、部分cut-in |
| 交叉风险 | 到达时间差、风险阶段、最小距离 | 已实现 | 转弯、汇入、交叉冲突 |
| 背景安全 | 资源冲突、额外碰撞、核心风险保持 | 已实现 | 多背景车场景 |
| 高保真碰撞 | OBB overlap | 待补 | 刚体车辆碰撞 |
| 冲突区时间 | PET | 待补 | 路口与横向交叉 |

通过验证后，系统导出ActorRolePlan、InteractionGraph、SkillRetrievalReport、SceneFragments、ResourceAllocationReport、PrimitiveCompositionPlan、AnchorPlan、FrenetPath、XYPath、TimedTrajectory和ValidationReport，并生成静态轨迹图与时间位置图。这些中间文件构成可解释调试链路，使失败能够定位到语义、地图、片段、路线、空间路径、时间或验证阶段。

## 5 实验与定量结果

### 5.1 实验目标与研究问题

实验围绕“自然语言需求能否被稳定转换为结构匹配、方向合法和风险有效的轨迹级场景”展开。为避免将多个不同层次的证据混为一个成功率，本文设置以下研究问题。

- **RQ1：语义与地图结构是否可控？** 评价结构化字段、道路类型、显式几何条件及地图缺失回退。
- **RQ2：InteractionGraph与SceneFragment能否支持组合式场景生成？** 评价Skill状态保护、片段实例化和Primitive执行覆盖。
- **RQ3a：生成轨迹是否满足几何与基本运动学约束？** 评价路线方向、车道/走廊、曲率、横向加速度和时间连续性。
- **RQ3b：目标风险是否在正确时空窗口内发生？** 评价到达顺序、$\Delta t$、风险阶段、最小距离、TTC和碰撞期望。
- **RQ4：背景交通扩展和关键模块是否具有实际贡献？** 评价背景数量、核心风险保持、资源冲突、内部基线和严格消融。
- **RQ5：真实LLM调用下系统是否稳定？** 评价历史真实调用成功率、fallback、延迟和失败类别。由于尚未完成第三方冻结测试集，本文不将RQ5表述为泛化能力证明。

### 5.2 Benchmark配置

本文使用固定case specification和mock-LLM执行主benchmark。mock-LLM并非用于评价语言模型能力，而是冻结语义输入，使地图、InteractionGraph、SceneFragment、Primitive、Timing和Validation能够在相同条件下重复比较。真实LLM的波动通过单独的历史运行统计评价。

Benchmark包含9种道路配置：7类基础道路类型分别为多车道直路、高速主线、高速匝道、四岔路口、三岔路口、双向弯道和环岛；另外设置120°等角Y形交叉口和150°/150°/60°非对称Y形交叉口两种几何变体。底层实现中Y形配置属于可参数化三分支路口，但在benchmark中作为独立几何配置统计。29个用例包含换道超车、cut-in、突然制动追尾、左转与对向直行冲突、横向交通碰撞、汇入近失误、弯道侵入、环岛进入/环行/驶出交互以及安全背景交通。

**表5 Benchmark道路与场景覆盖**

| 道路配置 | 代表性交互 | 背景交通验证 |
| --- | --- | --- |
| 多车道直路 | 换道超车、cut-in、突然制动追尾 | 并行密集背景流 |
| 高速主线 | 高速cut-in、高速追尾 | 多车道背景流 |
| 高速匝道 | 汇入冲突、让行不足近失误 | 主线与匝道混合流 |
| 四岔路口 | 左转-直行、右转后追尾、横向碰撞 | 直行/左转/右转混合流 |
| 三岔路口 | 转弯-直行碰撞、右转后冲突 | 三分支混合流 |
| 120° Y形变体 | 转弯交叉、类汇入冲突 | 不同分支背景流 |
| 非对称Y形变体 | 转弯碰撞、斜向近失误 | 几何约束检查 |
| 双向弯道 | 对向侵入、弯道追尾 | 双向安全背景流 |
| 环岛 | 入口汇入、驶出cut-in、环内接近 | enter/circulate/exit混合流 |

每个case要求输出pipeline report、地图检索报告、角色计划、交互图、Skill检索报告、场景片段、资源分配、PrimitivePlan、轨迹、验证报告和两类可视化。case只有在对应地图约束、路线方向、轨迹、风险、背景多样性和可视化检查均满足时才记为通过。

为保证各项结果可追踪，benchmark为每个case建立独立输出目录，保留输入规范、选定地图、所有中间JSON、最终轨迹和验证报告。汇总脚本只从这些产物中提取指标，不使用人工观察替代结构化gate。语义准确率、Primitive覆盖、Timing语义和背景扩展分别由独立审查脚本重新读取主benchmark产物，因此“通过”既需要端到端pipeline完成，也需要对应研究问题的专项证据成立。历史失败和修复后结果保存在不同版本目录，论文表格只引用实验索引指定的权威版本，避免选择性覆盖早期失败。

### 5.3 对照方法与评价指标

本文的B0--B4属于同一项目规范下的内部基线，不是外部SOTA复现。B0随机选择地图和路线；B1绕过InteractionGraph与SceneFragment，直接使用Primitive计划；B2估计已废弃场景专用Skill体系在其覆盖范围内的上界；B3去除交互时序对齐；B4去除ResourceAllocator。严格消融进一步移除Map-RAG、InteractionGraph/SceneFragment、Timing、ResourceAllocator和InteractionRefinement，并在相同29个case specification上重新运行或重放对应下游计算。

语义指标按road type、vehicle count、background count、collision expectation、conflict point presence、directionality和map constraints等字段统计。地图指标检查road type、车道数、分支角度、route maneuver与conflict point。轨迹指标检查route direction、lane/corridor、curvature和lateral acceleration。风险指标检查目标碰撞与实际碰撞是否一致、最小距离、可计算情况下的TTC、arrival order、delta-t window与risk phase。背景指标检查数量匹配、行为类别、额外碰撞、资源冲突与核心风险保持。

### 5.4 RQ1：语义与地图可控性

结构化语义实验使用从作者冻结benchmark specification中提取的29个case和182个字段标签。系统输出与标签的字段级匹配为182/182。分项包括29个road type、29个vehicle count、29个background actor count、29个background behavior count、21个collision expectation、11个conflict point presence、29个directionality和5个显式map constraints。该结果说明固定benchmark中的结构化表示与预定义需求一致，但由于标签和case由作者构建，不能外推为任意自然语言输入上的100%语义准确率。

![图4 结构化语义字段匹配结果](figures/semantic_field_accuracy.png)

*图4 作者冻结benchmark上的结构化字段匹配结果。*

地图主benchmark中的29个case均选择到预期基础road type；Y形case进一步检查分支角度与每方向车道数。为验证“检索不到时生成地图”的流程，本文构造空地图库受控实验，分别输入150°/150°/60°非对称三分支路口、斜交四岔路口和自定义环岛需求。3个case均触发地图生成，完成重索引、二次检索和端到端pipeline。该实验验证了受支持地图族中的回退闭环，而不意味着系统能够生成任意开放世界道路。

因此，RQ1的答案是：在当前结构化字段和受支持道路族内，RoadSceneAgent能够保持显式地图条件，并在受控空库条件下完成按需生成与重新检索；对于独立自然语言描述和未实现拓扑，仍需要额外冻结测试。

### 5.5 RQ2：组合式场景生成能力

Skill状态保护实验设置一个metadata-only探针和一个executable探针。SkillRetriever正确拒绝前者且未生成SceneFragment，同时接受后者并生成一个可执行片段，2个决策均符合预期。这说明注册表状态能够阻止“只有元数据、没有执行器”的Skill产生假轨迹。

Primitive覆盖实验以运行时PrimitivePlan和验证产物为证据，统计13项目标原语：lane_keep、route_follow、follow、lane_change、turn_left、turn_right、fast_approach、merge、cut_in、intrusion、roundabout_enter、roundabout_circulate和roundabout_exit。13项均在至少一个case中获得执行证据，对应case通过验证；其中route_follow覆盖27个case，turn_left覆盖4个case，turn_right和cut-in分别覆盖5个case。fast_approach在20个case中被声明，并在不同组合执行链中承担风险接近语义。

![图5 目标Primitive执行与验证覆盖](figures/primitive_validation_rate.png)

*图5 13项目标Primitive的执行确认与验证结果。*

这些结果说明InteractionGraph可以将核心交互与背景交通分离，SceneFragment可以把交互语义翻译为复用的Primitive组合。不过，覆盖率只说明目标集合在benchmark中被执行，不等价于覆盖全部驾驶行为；第一版也只允许一个核心危险fragment。

### 5.6 RQ3a：轨迹几何与运动学合法性

主benchmark的29个case全部输出XYPath、TimedTrajectory和ValidationReport。所有case的selected road type与预期基础road type一致，directionality evidence为通过，且validation report未记录最终lane departure。直路与高速场景检查同向lane、相邻lane和纵向进度；路口场景检查车辆从合法incoming approach进入且conflict point位于前进方向；弯道侵入允许risk actor在语义指定阶段向对向走廊偏移，但不允许从出口逆向进入；环岛场景分别检查enter、circulate和exit路线。

几何验证使用道路类型相关阈值。对于一般道路，系统限制最大曲率和近似横向加速度，并使用route corridor替代“靠近任意lane”的宽松判断；环岛因局部转弯半径和离散连接特性采用单独阈值。本文报告的是系统当前验证器下的合法性，而非基于真实车辆参数标定的动力学可执行性。

RQ3a的结果表明，结构化route binding与Frenet/route-local Primitive能够在所覆盖地图上维持正向行驶和连续路径。该结果解决了早期系统中车辆逆行、交互点位于身后和跨route折线连接等问题，但更严格的jerk、车辆转向约束与控制器跟踪仍需补充实验。

### 5.7 RQ3b：风险时序与交互有效性

从29个case中排除纯背景交通后，共得到21项核心交互。时序语义审查分别比较实际arrival order、actual delta-t和interaction phase与预设policy。21/21交互同时满足三项条件：到达先后关系正确、delta-t落在对应窗口内、风险发生在指定Primitive阶段。lane-change case的actual delta-t为$-0.201$ s，风险位于lane-change阶段；高速cut-in为$-0.524$ s，风险位于cut-in阶段；直路突然制动追尾为$0.303$ s，符合后车晚到但持续闭合的语义；汇入冲突为$0.230$ s，风险位于merge阶段。

![图6 交互到达顺序、时间窗与风险阶段检查](figures/timing_semantics_accuracy.png)

*图6 21项核心交互的语义时序检查。*

29个case的risk report均与各自预设条件一致。碰撞期望为true的路口和追尾case产生中心距离阈值意义下的碰撞；近失误与背景case没有产生预期外碰撞。环岛三个风险case的actual TTC为空，但最小距离和interaction timing满足各自要求，因此不能将“29个case全部通过”解释为所有case均具有有效TTC。对于横向和环岛交互，本文主要依据最小距离、到达关系和阶段语义；PET将在后续工作中补充。

上述结果回答RQ3b：交互感知时序使空间路径关系转化为符合场景语义的时间关系，风险修正进一步改变局部接近程度；但当前风险判定仍属于轨迹中心点层面的工程近似。

### 5.8 RQ4：背景扩展与模块贡献

背景扩展实验在同一地图和同一核心cut-in交互上设置0、2、4和6辆背景车。四个设置均生成与请求一致的背景数量，ResourceAllocator未报告资源冲突，核心风险保持率为4/4。四个设置中的核心最小距离均为1.270 m，TTC均为1.058 s，表明在该受控案例中，背景扩展没有改变核心interaction pair的时序结果。

![图7 背景车密度增加时的核心风险稳定性](figures/background_risk_stability.png)

*图7 同一cut-in核心交互在0、2、4和6辆背景车设置下的风险指标。*

背景多样性还体现在不同地图上的路线行为。四岔和T形路口背景包含straight、left-turn和right-turn；环岛背景包含enter、circulate和exit；匝道背景同时使用mainline和ramp路线。需要注意，Y形背景流当前主要覆盖left-turn和right-turn两类route语义，弯道背景则主要体现不同方向的route corridor，其行为多样性仍低于城市路口。

内部基线结果见表6。完整方法在固定29-case specification上全部满足约束。随机地图/随机路线B0仅通过1个case；直接Primitive计划B1通过7个；场景专用Skill B2按已废弃实现覆盖范围估计上限为9个；移除Timing的B3没有case满足完整风险要求；移除ResourceAllocator的B4通过10个。B2不是现有代码的完整重运行，因此仅作为coverage-constrained upper bound，不应与外部算法性能等价比较。

**表6 内部基线比较**

| 方法 | 执行方式 | 通过数 | 约束满足率 |
| --- | --- | ---: | ---: |
| B0 随机地图与路线 | 实际生成重跑 | 1/29 | 3.45% |
| B1 无InteractionGraph直接规划 | 直接规划重跑 | 7/29 | 24.14% |
| B2 场景专用Skill | 覆盖范围上界 | 9/29 | 31.03% |
| B3 无时序对齐 | Timing重放 | 0/29 | 0.00% |
| B4 无ResourceAllocator | 资源重放 | 10/29 | 34.48% |
| RoadSceneAgent | 权威完整重跑 | 29/29 | 100.00% |

![图8 内部基线约束满足率比较](figures/baseline_comparison.png)

*图8 所有基线均在同一内部case specification上评价。*

严格消融与基线趋势一致：移除Map-RAG后通过率为3.45%，移除InteractionGraph/SceneFragment后为24.14%，移除Timing后为0%，移除ResourceAllocator后为34.48%，使用风险修正前的完整链路为75.86%。这表明地图约束、交互分解、时序和背景资源保护均影响最终约束满足；InteractionRefinement主要改善其中7个需要局部风险调整的case。

因此，RQ4的答案是：在受控背景扩展中，ResourceAllocator能够保持核心风险并避免额外资源冲突；内部基线与消融也显示各关键模块对完整约束链路具有贡献。该结论尚未包含外部场景生成方法的直接复现比较。

### 5.9 RQ5：真实LLM调用鲁棒性

真实LLM统计汇总了项目迭代期间保存的71次端到端调用，其中54次成功，历史成功率为76.06%。共记录205个LLM stage，3次trial触发fallback，占4.23%。平均延迟为119.10 s，中位数为115.50 s，95分位为179.63 s，说明当前多阶段LLM流程并不适合实时在线生成。

失败类别中，map retrieval有8次，planning unsupported有2次，其余7次归为schema、API或其他pipeline错误。最新九地形live smoke在修复前通过7/9，针对两个失败地形修复后重放2/2通过。本文同时保留这两组信息：修复后的九种地形配置均具有当前通过证据，但历史71次运行不能被改写为100%成功。

RQ5说明，真实LLM为自然语言扩写和交互规划提供了灵活性，但输出波动仍是系统的主要不确定来源。Map-RAG硬约束、schema normalization、Skill状态和规则fallback能够阻止一部分错误进入轨迹层，却不能保证每次调用成功。由于测试描述并非第三方冻结集合，本文只将该实验解释为历史工程鲁棒性统计。

### 5.10 补充实验方案：运动学可行性、低层轨迹可跟踪性与风险语义保持

> **状态说明：本小节为预留补充实验方案，尚无结果，不进入摘要、贡献和结论。**

补充实验计划选择9个代表case，每种道路配置至少一个。首先将参考TimedTrajectory统一重采样，统计速度、纵向加速度、jerk、曲率、横向加速度、航向变化率、换道持续时间和转弯半径。随后使用运动学自行车模型执行轨迹跟踪，纵向采用PID控制目标速度，横向采用Pure Pursuit或Stanley跟踪参考路径。输出平均、95分位和最大横向误差、航向误差、速度误差、跟踪后lane validity以及风险保持率。

对于追尾和同向接近，比较跟踪前后的TTC和纵向最小距离；对于转弯、汇入和环岛交互，优先比较interaction time error、PET和最小距离；碰撞事件使用车辆OBB而非中心点阈值判断。该实验只验证轨迹作为下游仿真资产的运动学可行性与低层可跟踪性，不声称完整感知—规划—控制闭环或人类驾驶分布真实性。

## 6 定性结果与失败分析

### 6.1 代表性场景

定量通过只能说明预定义检查得到满足，仍需结合轨迹形状、道路方向和参与者关系判断场景是否符合预期。本文从权威benchmark中选择五类具有不同运动结构的代表场景进行展示。所有图片均由同一可视化模块从MapInfo、XYPath和TimedTrajectory生成，后期只进行文件选择，不修改轨迹或风险指标。

图9为多车道直路换道超车场景。ego先跟随慢车，在换道区间使用五次横向profile进入相邻车道；目标车道风险车辆从后方快速接近。该case没有发生碰撞，最小中心距离为1.974 m，actual TTC为1.268 s。图中同时绘制lane direction、不同actor颜色、interaction point和最近距离位置，使“风险发生在换道中段”可以从空间层面检查。

![图9 多车道直路换道超车风险](figures/scene_lane_change.png)

*图9 多车道直路换道超车风险。*

图10为四岔路口左转与对向直行碰撞。两辆核心车辆从不同incoming approach进入路口，左转route与直行route在conflict point附近相交。Timing模块使两车近似同时到达，中心距离近似下产生符合collision expectation的碰撞。背景车辆使用其他转弯或直行路线，并避开核心时间窗。

![图10 四岔路口左转与直行冲突](figures/scene_four_way.png)

*图10 四岔路口左转与直行冲突。核心车辆使用不同入口和合法行驶方向。*

图11为高速匝道汇入场景。汇入车辆沿ramp route进入主路，风险车辆沿mainline route接近merge point，actual TTC为1.634 s，最小距离为1.481 m，未发生碰撞。与普通交叉路口不同，该场景的空间冲突来自两条走廊逐渐合并，因此route binding必须区分ramp与mainline。

![图11 高速匝道汇入冲突](figures/scene_ramp_merge.png)

*图11 高速匝道汇入冲突。*

图12为弯道对向侵入。risk actor在intrusion阶段偏离本方向中心线，并在局部窗口向ego走廊靠近，随后恢复。其路线起点和整体行驶方向仍与地图lane方向一致，避免通过逆行制造风险。该case最小距离为2.180 m，没有产生碰撞。

![图12 弯道对向侵入](figures/scene_curve_intrusion.png)

*图12 弯道对向侵入。侵入行为发生在指定Primitive阶段。*

图13为环岛驶出cut-in。核心车辆分别使用环行/驶出和风险接近路线，背景车辆覆盖enter、circulate和exit三类动作。环岛场景的TTC在当前相对闭合估计下可能不可计算，因此验证主要依据最小距离、到达顺序、cut-in阶段和非碰撞期望。

![图13 环岛驶出cut-in](figures/scene_roundabout.png)

*图13 环岛驶出cut-in及不同类型的环岛背景交通。*

### 6.2 模块效果的定性解释

为直观说明RoadSceneAgent与直接轨迹生成方法的差异，图14使用同一个冻结的四岔路口近失场景逐层展示系统中间表示。四个子图共享相同地图、参与者、初始状态、route binding、空间路径、时序轨迹和相机边界；差异仅来自可视化信息的逐步增加。图14(a)只显示地图落地结果和参与者角色，图14(b)加入核心危险交互边与背景SceneFragment，图14(c)加入Primitive空间路径和interaction anchor，图14(d)进一步显示时序校准后的近失状态与验证结果。该案例从68个确定性候选中按照方向合法性、非碰撞期望、最小距离、展示时刻TTC和构图可读性筛选获得，最小中心距离为1.166 m，展示时刻TTC为1.036 s，且`collision=false`。候选筛选只用于改善定性展示的可解释性，不改变冻结轨迹，也不用于替代29-case benchmark的定量结论。

![图14 同一场景从角色落地、交互结构、Primitive路径到时序近失验证的逐层生成结果](figures/scene_generation_progressive.png)

*图14 同一四岔路口近失场景的逐层生成结果。(a) 固定地图、车辆初始状态与角色；(b) 核心危险交互边与背景场景片段；(c) 运动原语生成的空间路径和交互锚点；(d) 交互感知时序校准后的近失结果。该图为按照预定义合法性、风险和可读性标准筛选的定性案例，定量结论来自独立的固定benchmark。*

无Timing对齐时，轨迹可能在空间上共享同一interaction point，但actor的到达时刻相差较大，风险报告因此失败。加入语义时序后，系统根据interaction type选择目标delta-t并反推start time，使风险阶段与到达关系一致。该现象对应B3在完整约束下通过0/29，并说明仅生成空间路径不足以构成轨迹级危险场景。

无ResourceAllocator时，各背景SceneFragment独立使用route和默认时间，可能与核心fragment占用相同冲突点或时间窗。加入资源保护后，核心片段优先保留交互区域，背景片段延后或选择其他route source。背景密度实验中核心TTC与最小距离保持不变，说明受控case中的复杂度增加没有改变目标风险。

无InteractionRefinement时，大部分具有天然route交叉的场景仍可通过，但需要局部横向接近的cut-in、侵入或风险接近case可能过于保守。受约束refinement只在指定Primitive阶段施加平滑偏置，消融结果由22/29提升至29/29。该模块的作用是提高目标风险可达性，而不是无约束地把车辆拉向碰撞点。

### 6.3 历史失败案例分析

为避免只展示最终成功结果，本文保留系统迭代中的23个历史失败记录。需要强调，这些记录来自早期full mock、live smoke和针对性重放，不是最终`full_mock_v15`的失败case。表7给出失败类别。

**表7 历史失败类别**

| 类别 | 数量 | 典型原因 |
| --- | ---: | --- |
| 地图检索错误 | 7 | 无地图满足查询、road type被LLM改写 |
| 地图约束错误 | 6 | Y形分支角度或目标道路类型不匹配 |
| 验证错误 | 4 | 风险强度、碰撞期望或轨迹约束未满足 |
| 背景干扰 | 3 | 背景动作单一或占用核心区域 |
| Skill缺失 | 2 | 未规划到可执行核心危险fragment |
| 其他组合错误 | 1 | 抽象route source无法绑定 |

早期Y形case暴露了“语义相似地图代替显式几何地图”的问题。例如要求120°/120°/120°时曾匹配到90°/60°/210°分支，要求150°/150°/60°时曾复用120°等角地图。后续将分支角度提升为硬约束，并在检索为空时触发参数化地图生成。live-LLM还曾把高速cut-in解析为T形路口，说明模型扩写不能覆盖用户原始道路要求。

背景错误主要表现为多辆车都选择straight或环岛中只执行circulate，视觉上缺乏动作多样性。修正后，BackgroundSkillPlanner根据道路类型分配不同route source，四岔路口混合straight/left-turn/right-turn，环岛混合enter/circulate/exit。组合器随后检查route corridor和核心时间窗，降低背景车抢占风险区域的可能。

验证错误则揭示“场景生成成功”不能只以文件存在判断。部分早期结果能够输出PNG和trajectory.json，但collision expectation、min distance或方向证据不符合需求。当前benchmark因此把pipeline status、map constraints、directionality、validation report和visualization同时纳入case gate。

### 6.4 可视化与补充材料

每个case生成`visualization.png`和`temporal_visualization.png`。前者强调完整道路、lane direction、actor轨迹、interaction point和最近距离；后者在统一时间间隔上标记各actor位置，用于判断多车是否在同一时刻进入冲突区域。权威视觉审查中58/58图片文件有效且非空，58/58满足预设的1800 px宽度、最低780 px高度和300 DPI渲染规格。

作者另委托Codex对覆盖九种道路配置的18张代表图进行内部可读性审查，18张均通过，平均评分4.86/5。该结果仅用于内部出版质量控制，不作为独立人工评价或用户研究。论文项目主页可进一步展示真实轨迹回放、Timing和ResourceAllocator消融对比，但视频筛选与后期编辑不得修改原始轨迹、到达时间或风险指标。

## 7 讨论与局限

### 7.1 InteractionGraph与SceneFragment的意义

RoadSceneAgent的核心并不是增加更多场景名称，而是改变Skill复用的组织单位。以完整场景为单位时，道路类型、车辆数量、交互角色和背景密度共同决定一个模板，组合数量迅速增长。InteractionGraph先识别哪些actor构成核心危险边，哪些actor只承担支持或背景作用；SceneFragment再把危险边和背景边分别实例化。由此，同一个left-turn-vs-straight fragment可以绑定到四岔、普通三岔和参数化Y形道路，只要对应route和conflict point存在。背景车辆也可以通过不同大小的安全片段打包，而不改变核心Skill。

这种复用是结构化、条件化的复用，而非“任意Skill可以放到任意地图”。地图前置条件仍决定Skill能否执行。交互逻辑是检索主键，road type、route maneuver、lane relation和conflict point是过滤与绑定条件。InteractionGraph和Map-RAG因此不是相互替代，而是分别回答“哪些参与者需要发生何种关系”和“该关系可以在哪种道路结构上执行”。

### 7.2 LLM与确定性模块的职责边界

真实LLM能够把简短需求扩写为更完整的行为叙事，也能够结合map summary选择合理动作。但71次历史运行只有54次成功，表明LLM仍可能产生schema错误、语义漂移和不支持规划。本文不把LLM作为坐标生成器或安全验证器，而是把其输出视为候选语义计划。道路硬约束、Skill状态、route binding、Primitive执行和Validation均由代码完成。

这一职责分配使系统具有更清晰的失败边界。若LLM扩写失败，可以回退到规则；若地图条件不满足，可以生成或更换地图；若Skill状态不可执行，系统拒绝输出假轨迹；若Timing或Validation失败，可以调整参数或报告失败。代价是系统能力受registry、地图族和Primitive集合限制，尚不具备完全开放的自主场景编程能力。

### 7.3 工程应用范围

RoadSceneAgent适合用于自然语言驱动的仿真前场景资产构建、交互逻辑原型验证、地图与行为需求一致性检查以及安全关键轨迹可视化。中间JSON可以作为后续SUMO、CARLA或其他仿真器适配层的输入，也可以用于生成测试说明和失败报告。当前成果最强的证据是结构化与轨迹约束链路，而不是对某个自动驾驶策略的攻击成功率。

该定位与SafeBench等自动驾驶系统评估平台形成上下游关系：RoadSceneAgent负责生成并验证场景资产，仿真平台负责执行车辆动力学、传感器与被测自动驾驶栈。若未来完成控制器跟踪和高保真导出，可以进一步评价生成风险在仿真执行后的保持程度。

### 7.4 有效性威胁

第一，内部benchmark由项目开发者构建，场景规范、验证器和系统能力之间可能存在共同设计偏差。29/29结果只能说明固定case specification下的预定义约束满足，不能证明对独立自然语言请求的泛化。正式投稿前应冻结代码和阈值，由第三方编写30--50条需求，并在不根据单个失败case修改规则的条件下报告首次成功率。

第二，当前碰撞使用中心距离阈值近似，TTC基于离散相对闭合速度估计。对于环岛和横向交叉，TTC可能不存在或解释性不足。后续应引入车辆OBB、PET和基于冲突区的时间指标，并明确不同交互类型的评价协议。

第三，轨迹验证主要基于几何和近似运动学，不包含轮胎、转向执行器、制动响应和闭环控制误差。曲率和横向加速度通过并不意味着高保真车辆一定能够跟踪。补充的运动学自行车与低层控制器实验能够提供进一步证据，但仍不等同于完整自动驾驶闭环。

第四，系统没有学习真实交通轨迹分布。Primitive style提供的是受约束参数化变化，而不是来自真实驾驶数据的统计先验。因此本文不声称human-like realism。未来可检索真实轨迹片段或学习行为参数分布，但需要处理场景类型匹配和风险样本稀缺问题。

第五，真实LLM实验来自项目历史运行，prompt、模型服务状态和系统版本并非完全一致。该统计反映工程迭代中的真实不确定性，却不是严格控制变量的模型比较。后续应在冻结prompt、固定模型版本和重复随机调用条件下进行独立稳定性测试。

### 7.5 后续工作

后续研究包括三个方向。其一，建立独立冻结测试集，覆盖未见分支角度、车辆数量和“道路配置×交互类型”组合，并由多名标注者给出道路、参与者和风险标签。其二，完成运动学可行性、低层轨迹可跟踪性与风险保持实验，再选取少量代表case导入高保真仿真器。其三，引入真实交通轨迹先验与多危险SceneFragment联合调度，在保持可解释约束的同时提高行为多样性和外部有效性。

## 8 结论

本文提出RoadSceneAgent，一种基于InteractionGraph与可复用SceneFragment的自动驾驶轨迹级场景生成框架。系统将自然语言处理限制在场景扩写和交互规划层，通过Map-RAG、地图按需生成、角色分解、Skill检索、Frenet/route-local Primitive、交互感知时序、风险修正、资源分配和全局验证，将开放式描述转换为结构化TimedTrajectory。该框架的关键思想是以交互片段而非完整道路场景作为复用单位，并以interaction anchor组织多车时间关系。

在固定输入和mock-LLM条件下，系统在9种道路配置、29个代表性场景用例中均满足对应的预定义约束；13项目标Primitive获得执行证据，21项核心交互满足时序语义，背景密度扩展保持了受控case中的核心风险。内部基线与消融显示Map-RAG、InteractionGraph/SceneFragment、Timing、ResourceAllocator和InteractionRefinement均对完整约束链路产生影响。与此同时，71次历史真实LLM调用仅有54次成功，说明确定性guardrail能够降低错误传播，但不能消除模型不确定性。

RoadSceneAgent当前应被理解为轨迹级场景资产生成与验证框架，而不是高保真闭环自动驾驶仿真器，也不证明生成行为等价于真实人类驾驶分布。独立冻结测试、车辆OBB/PET风险评价、低层轨迹跟踪、高保真仿真导出和真实轨迹先验将是增强其外部有效性的主要方向。

## 参考文献

[1] D. J. Fremont, T. Dreossi, S. Ghosh, X. Yue, A. L. Sangiovanni-Vincentelli, and S. A. Seshia. Scenic: A Language for Scenario Specification and Scene Generation. *Proceedings of the 40th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, 2019.

[2] C. Xu, W. Ding, W. Lyu, Z. Liu, S. Wang, Y. He, H. Hu, D. Zhao, and B. Li. SafeBench: A Benchmarking Platform for Safety Evaluation of Autonomous Vehicles. *Advances in Neural Information Processing Systems*, 35, 2022.

[3] J. Zhang, C. Xu, and B. Li. ChatScene: Knowledge-Enabled Safety-Critical Scenario Generation for Autonomous Vehicles. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[4] W. Ding, Y. Cao, D. Zhao, C. Xiao, and M. Pavone. RealGen: Retrieval Augmented Generation for Controllable Traffic Scenarios. *European Conference on Computer Vision (ECCV)*, 2024.

[5] X. Cai, X. Bai, Z. Cui, D. Xie, D. Fu, H. Yu, and Y. Ren. Text2Scenario: Text-Driven Scenario Generation for Autonomous Driving Test. arXiv:2503.02911, 2025.

[6] Q. Lu, X. Wang, Y. Jiang, et al. OmniTester: Multimodal Large Language Model Driven Scenario Testing for Autonomous Vehicles. *Automotive Innovation*, 8:838--852, 2025.
