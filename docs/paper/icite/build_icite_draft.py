from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = Path(r"D:\roadscnenagent\IOS-TEMPLATE.docx")
OUTPUT = Path(__file__).resolve().parent / "RoadSceneAgent_ICITE_2026_literature_revised_draft.docx"
ARCH_FIG = ROOT / "docs" / "paper" / "figures" / "system_architecture.png"
SHOWCASE_FIG = (
    ROOT
    / "outputs"
    / "paper_showcase"
    / "four_way_near_miss_horizontal"
    / "showcase_figure_horizontal_300dpi.png"
)
SIGNAL_FIG = (
    ROOT
    / "outputs"
    / "paper_showcase"
    / "traffic_signal_supplement"
    / "signal_s1_s2_s3_composite_300dpi.png"
)


def clear_body(document: Document) -> None:
    body = document._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_borders(cell, **edges) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge_name, edge_data in edges.items():
        edge = tc_borders.find(qn(f"w:{edge_name}"))
        if edge is None:
            edge = OxmlElement(f"w:{edge_name}")
            tc_borders.append(edge)
        for key in ["val", "sz", "space", "color"]:
            if key in edge_data:
                edge.set(qn(f"w:{key}"), str(edge_data[key]))


def add_body(document: Document, text: str, *, first: bool = False) -> None:
    style = "NoindentNormal" if first else "Normal"
    p = document.add_paragraph(style=style)
    p.add_run(text)


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        p = document.add_paragraph(style="Listbul")
        p.add_run(item)


def add_caption(document: Document, label: str, text: str) -> None:
    p = document.add_paragraph(style="CaptionLong")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.add_run(label).bold = True
    p.add_run(f" {text}")


def add_figure(document: Document, path: Path, label: str, caption: str, width: float = 4.82) -> None:
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(document, label, caption)


def add_table(
    document: Document,
    label: str,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float] | None = None,
) -> None:
    add_caption(document, label, caption)
    table = document.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.alignment = 1
    header_cells = table.rows[0].cells
    header_tr_pr = table.rows[0]._tr.get_or_add_trPr()
    table_header = OxmlElement("w:tblHeader")
    table_header.set(qn("w:val"), "true")
    header_tr_pr.append(table_header)
    thin = {"val": "single", "sz": 4, "space": 0, "color": "777777"}
    strong = {"val": "single", "sz": 8, "space": 0, "color": "333333"}
    for index, (cell, header) in enumerate(zip(header_cells, headers)):
        cell.text = header
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "EDEDED")
        set_cell_borders(cell, top=strong, bottom=strong)
        if widths:
            cell.width = Inches(widths[index])
        for paragraph in cell.paragraphs:
            paragraph.style = "Table"
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(8)
    for row_values in rows:
        cells = table.add_row().cells
        for index, (cell, value) in enumerate(zip(cells, row_values)):
            cell.text = value
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(cell, bottom=thin)
            if widths:
                cell.width = Inches(widths[index])
            for paragraph in cell.paragraphs:
                paragraph.style = "Table"
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(8)
    document.add_paragraph(style="Normal")


def add_equation(document: Document, expression: str, number: int) -> None:
    p = document.add_paragraph(style="Equation")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(expression).italic = True
    p.add_run(f"    ({number})")


def add_reference(document: Document, index: int, text: str) -> None:
    p = document.add_paragraph(style="References")
    p.add_run(f"\t{text}")


def build() -> dict:
    for path in (TEMPLATE, ARCH_FIG, SHOWCASE_FIG):
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        os.chmod(OUTPUT, 0o666)
        OUTPUT.unlink()
    shutil.copyfile(TEMPLATE, OUTPUT)
    os.chmod(OUTPUT, 0o666)
    document = Document(OUTPUT)
    clear_body(document)

    props = document.core_properties
    props.title = "RoadSceneAgent: Interaction-Graph-Guided Trajectory-Level Scenario Generation for Autonomous Driving Testing"
    props.subject = "ICITE 2026 initial conference draft"
    props.keywords = "autonomous driving; scenario generation; large language models; trajectory validation"

    title = document.add_paragraph(style="Title")
    title.add_run(
        "RoadSceneAgent: Interaction-Graph-Guided Trajectory-Level Scenario Generation "
        "for Autonomous Driving Testing"
    )

    author = document.add_paragraph(style="Author")
    author.add_run("[First AUTHOR]").bold = True
    author.add_run("a,1, and ")
    author.add_run("[Second AUTHOR]").bold = True
    author.add_run("b")
    affiliation_a = document.add_paragraph(style="Affiliation")
    affiliation_a.add_run("a [Department, University, City, Country]")
    affiliation_b = document.add_paragraph(style="Affiliation")
    affiliation_b.add_run("b [Department, University, City, Country]")
    orcid = document.add_paragraph(style="ORCiD ID")
    orcid.add_run("ORCiD ID: [Author Name] https://orcid.org/[0000-0000-0000-0000]")
    corresponding = document.add_paragraph(style="Footnote")
    corresponding.add_run("1 Corresponding author: [Name]; E-mail: [email address].")

    abstract = document.add_paragraph(style="Abstract")
    abstract.add_run("Abstract. ").bold = True
    abstract.add_run(
        "Safety-critical driving scenarios are difficult to collect and costly to configure manually, while "
        "language-model-generated scripts do not by themselves guarantee map consistency, legal route direction, "
        "continuous trajectories, or temporally valid risk interactions. This paper presents RoadSceneAgent, a "
        "structure-constrained framework that converts natural-language requests into validated trajectory-level "
        "multi-agent scenarios. Large language models are restricted to semantic expansion and interaction planning. "
        "Deterministic modules perform map retrieval or parameterized generation, actor-role decomposition, "
        "InteractionGraph construction, reusable SceneFragment retrieval, route binding, Frenet/route-local primitive "
        "execution, interaction-aware timing, resource allocation, refinement, and validation. The framework uses "
        "interaction fragments rather than complete scenario templates as the unit of reuse. Evaluation covers nine "
        "road-map configurations, including seven base road types and two Y-intersection variants, with 29 representative "
        "cases. Under fixed inputs and mock-LLM conditions, all 29 cases satisfy their predefined map, direction, "
        "trajectory, risk, and background constraints. Thirteen target primitives have execution evidence, and 21 tested "
        "interactions satisfy arrival-order, time-window, and risk-phase requirements. Historical live-LLM trials achieve "
        "54/71 end-to-end success, exposing the remaining model-side uncertainty. The results support RoadSceneAgent as "
        "an interpretable scenario-asset generation pipeline rather than a high-fidelity closed-loop simulator."
    )
    keywords = document.add_paragraph(style="Keywords")
    keywords.add_run("Keywords. ").bold = True
    keywords.add_run(
        "Autonomous driving testing, scenario generation, large language models, interaction graph, motion primitives, trajectory validation"
    )

    document.add_paragraph("Introduction", style="Heading 1")
    add_body(
        document,
        "Safety-critical driving scenarios are essential for evaluating autonomous-driving systems before large-scale deployment. "
        "Rare interactions such as sudden braking, unsafe lane changes, unprotected turns, and signal violations are difficult to "
        "collect at scale, while manual configuration requires expertise in geometry, routing, behavior timing, and evaluation [1,2]. "
        "Simulation-based testing therefore provides a practical way to construct repeatable and controllable long-tail cases.",
        first=True,
    )
    add_body(
        document,
        "Existing methods address complementary parts of this problem. Scenic enables executable probabilistic specification [3], "
        "SafeBench standardizes safety evaluation [1], and AdvSim and Learning to Collide search for challenging cases against target "
        "driving systems [4,5]. SceneGen, TrafficGen, RealGen, and ProSim improve traffic realism, diversity, controllability, or "
        "reactive rollout through learned distributions and retrieval [6-9]."
    )
    add_body(
        document,
        "LLMs offer a convenient natural-language interface. ChatScene and Text2Scenario translate descriptions into structured, "
        "simulator-compatible representations [10,11], while LCTGen and CTG++ condition learned traffic generation on language [12,13]. "
        "However, semantic plausibility does not ensure execution validity: lane identifiers may not exist, routes may be reversed, "
        "paths may be discontinuous, or spatially intersecting actors may arrive at different times."
    )
    add_body(
        document,
        "A four-way-intersection left-turn near-miss is therefore more than a text-to-scene task. It requires a compatible map, legal "
        "routes, explicit actor roles, continuous paths, coordinated arrival times, protected background traffic, and evidence that the "
        "intended risk occurs. Direct language-to-coordinate or language-to-script generation makes these failures difficult to localize "
        "and interaction structures difficult to reuse across maps."
    )
    add_body(
        document,
        "RoadSceneAgent addresses this gap by separating semantic planning from deterministic execution. The LLM is restricted to "
        "semantic expansion and interaction planning. Deterministic modules retrieve or generate maps, construct ActorRolePlans and "
        "InteractionGraphs, retrieve reusable SceneFragments, bind routes, execute map-local primitives, calibrate timing, allocate "
        "resources, and validate the result. A complex request becomes one executable core dangerous fragment plus independently "
        "scheduled background fragments, yielding an inspectable TimedTrajectory and ValidationReport."
    )
    add_body(
        document,
        "Evaluation covers 29 cases across nine road-map configurations. Under fixed inputs and mock-LLM conditions, 29/29 satisfy "
        "their predefined map, direction, trajectory, risk, and background constraints. Internal ablations, three fixed-window "
        "traffic-control experiments, and 54/71 successful historical live-LLM trials further characterize capability and model-side "
        "uncertainty. These results position RoadSceneAgent as a scenario-asset pipeline rather than a high-fidelity simulator."
    )
    add_body(document, "The main contributions are:")
    add_bullets(
        document,
        [
            "A traceable natural-language-to-trajectory framework combining semantic planning, map grounding, fragment retrieval, primitive execution, timing calibration, and validation.",
            "An InteractionGraph-guided composition mechanism that separates one core dangerous interaction from independently scheduled safe background fragments.",
            "Map-bound primitive and interaction-aware timing modules that preserve legal route direction and intended risk semantics in executable timed trajectories.",
            "An evidence-bounded evaluation spanning 29 deterministic cases, internal baselines and ablations, historical live-LLM trials, and three traffic-control-aware supplementary experiments.",
        ],
    )

    document.add_paragraph("Related Work", style="Heading 1")
    document.add_paragraph("Scenario specification and simulation benchmarks", style="Heading 2")
    add_body(
        document,
        "CARLA provides an urban environment for perception, planning, and control research [2], while SUMO supports microscopic "
        "network-level simulation [14]. Scenic expresses scenes and behaviors as probabilistic programs [3], OpenSCENARIO standardizes "
        "dynamic scenario descriptions [15], and CommonRoad supplies composable motion-planning benchmarks [16]. SafeBench integrates "
        "safety-critical scenarios, routes, generators, and driving agents [1]. These platforms improve reproducibility, but users must "
        "still translate open-ended requests into compatible geometry, routes, behavior phases, and timing constraints.",
        first=True,
    )
    document.add_paragraph("LLM-based scenario generation", style="Heading 2")
    add_body(
        document,
        "ChatScene decomposes descriptions and retrieves Scenic snippets for behavior, geometry, and relative placement [10]. "
        "Text2Scenario extracts requirement elements and matches them with hierarchical scenario resources [11], while OmniTester "
        "coordinates LLM-based road, vehicle, and evaluator components [17]. These systems reduce specification effort but also show why "
        "retrieval, schemas, and deterministic guards are preferable to unconstrained code or coordinate generation."
    )
    document.add_paragraph("Controllable and adversarial traffic generation", style="Heading 2")
    add_body(
        document,
        "AdvSim perturbs actor trajectories and LiDAR observations to expose autonomy-stack failures [4]. Learning to Collide and related "
        "search methods adapt scenario parameters against target driving systems [5,18]. SceneGen learns realistic scene distributions [6], "
        "TrafficGen generates and augments diverse traffic [7], RealGen retrieves and recombines behaviors [8], and ProSim supports "
        "promptable reactive rollout [9]. These methods emphasize challenge search or learned traffic distributions rather than reusable, "
        "inspectable trajectory plans grounded by deterministic execution."
    )
    document.add_paragraph("Language-guided traffic simulation and positioning", style="Heading 2")
    add_body(
        document,
        "LCTGen uses language supervision to guide map-location selection and dynamic traffic generation [12], whereas CTG++ converts a "
        "query into guidance for scene-level diffusion [13]. RoadSceneAgent is complementary: it does not learn a human-driving "
        "distribution or optimize against a specific ego policy. Language guides semantic planning, while map binding, fragment "
        "composition, primitive execution, timing alignment, and evidence checking remain deterministic. Its target is an interpretable "
        "trajectory-level scenario asset for downstream simulation and testing, not replacement of a learned traffic model or simulator."
    )

    document.add_paragraph("Problem Formulation and Framework", style="Heading 1")
    add_body(
        document,
        "Given a request Q, a structured map library D_M, and an executable skill registry D_S, the task is to produce a "
        "multi-agent timed trajectory T and a validation report V. The intermediate plan is defined as Z=(M,A,G,F,P), where "
        "M is the selected or generated map, A is the ActorRolePlan, G is the InteractionGraph, F is a set of instantiated "
        "SceneFragments, and P is the actor-level PrimitivePlan.",
        first=True,
    )
    add_equation(document, "Q  →  Z = (M, A, G, F, P)  →  Y = (T, V)", 1)
    add_body(
        document,
        "This formulation intentionally excludes free-form model text from the executable result. A plan proceeds only after "
        "schema validation, map-condition checking, route binding, and skill-status checking. Skills marked metadata-only can "
        "describe unsupported capabilities but cannot emit trajectories."
    )
    add_figure(
        document,
        ARCH_FIG,
        "Figure 1.",
        "RoadSceneAgent's three-layer data flow. The LLM produces semantic candidates; deterministic modules ground maps, compose interaction fragments, generate timed trajectories, and validate the result.",
        width=4.42,
    )
    document.add_paragraph("Methodology", style="Heading 1")
    document.add_paragraph("Map grounding and map-aware semantic refinement", style="Heading 2")
    add_body(
        document,
        "The first LLM or rule stage preserves explicit road constraints such as road type, lane count, branch angles, and "
        "vehicle count. Map-RAG scores structured assets using topology, tags, route feasibility, and quality. Explicit geometry "
        "is treated as a hard constraint: if no indexed asset satisfies it, a parameterized clean map is generated and indexed. "
        "After selection, lane summaries, route candidates, and conflict points are returned to a second map-aware refinement "
        "stage. This prevents a plausible narrative from silently replacing a requested Y-intersection with a generic T-junction.",
        first=True,
    )
    document.add_paragraph("InteractionGraph and reusable SceneFragments", style="Heading 2")
    add_body(
        document,
        "Actors are classified as ego, risk_actor, support_actor, or background_actor. Nodes in G represent actors; edges encode "
        "interaction type, priority, collision expectation, target distance, and temporal policy. The first implementation admits "
        "one executable core dangerous edge and any number of background fragments. Skill retrieval is driven primarily by "
        "interaction semantics and actor roles, while map topology and route availability act as execution filters. This avoids "
        "enumerating complete templates for every road type and actor count. Background actors are packed into safe single, pair, "
        "or platoon fragments and remain subordinate to the core interaction."
    )
    document.add_paragraph("Primitive execution and spatial trajectories", style="Heading 2")
    add_body(
        document,
        "A SceneFragment is compiled into actor-specific primitives including lane_keep, route_follow, follow, lane_change, "
        "turn_left, turn_right, fast_approach, merge, cut_in, intrusion, accelerate, decelerate, and stop_or_yield. Geometry is "
        "generated in Frenet or route-local coordinates and then mapped to XY. For lane changes, a quintic lateral profile is used:"
    )
    add_equation(document, "l(r) = Δl (10r³ - 15r⁴ + 6r⁵),   r ∈ [0,1]", 2)
    add_body(
        document,
        "The profile has zero lateral velocity and acceleration at both ends. Optional driving styles add bounded low-frequency "
        "lateral bias in the legal corridor; no random noise is injected into XY coordinates. Route continuity and lane direction "
        "are checked before timing."
    )
    document.add_paragraph("Interaction-aware timing, refinement, and allocation", style="Heading 2")
    add_body(
        document,
        "Timing is centered on an interaction anchor rather than assigned uniformly from the spawn point. Each interaction type "
        "defines an arrival relation Δt = t_risk - t_ego. Cut-in actors generally arrive slightly earlier, rear actors arrive "
        "later but close with higher speed, and crossing or merge actors arrive near-simultaneously. Start times and speed profiles "
        "are back-solved from the path distance to the anchor. Negative start times are removed by a common shift."
    )
    add_equation(document, "Δt = t_risk(q*) - t_ego(q*)", 3)
    add_body(
        document,
        "After initial timing, interaction-aware refinement may adjust the risk actor's start time, speed, anchor location, or "
        "bounded lateral offset within its current primitive phase. The ResourceAllocator reserves lanes, route corridors, conflict "
        "points, longitudinal ranges, and time windows for the core fragment. Background fragments must select another route, "
        "shift their time window, or be rejected if they would alter the core risk or create an unintended collision."
    )
    document.add_paragraph("Validation", style="Heading 2")
    add_body(
        document,
        "Validation combines map/type constraints, forward route direction, lane departure, reverse motion, heading continuity, "
        "curvature, lateral acceleration, temporal continuity, interaction phase, minimum distance, TTC when defined, collision "
        "expectation, and background interference. Current collision and TTC values are trajectory-level engineering approximations; "
        "they are not substitutes for rigid-body dynamics or a complete perception-planning-control loop."
    )
    document.add_paragraph("Traffic-control-aware validation", style="Heading 2")
    add_body(
        document,
        "For signalized supplementary cases, RoadSceneAgent attaches a fixed-window SignalControlPlan to intersection movements. "
        "The plan specifies movement-level signal intervals, stop-line geometry, actor-to-movement bindings, conflict-zone geometry, "
        "and expected compliance or violation semantics. Each ActorSignalEvent records stop-line arrival and crossing times, the signal "
        "state at crossing, stopping behavior, and release after green; the SignalEventReport aggregates these observations. The validator "
        "then checks signal compliance, right-of-way semantics, conflict-zone occupancy, collision expectation, and whether the intended "
        "timed risk is retained or suppressed. For highlighted closing interactions, TTC* denotes the projected TTC when the actor pair "
        "first enters the configured 10 m risk range. It is a risk-moment diagnostic rather than a universal minimum TTC for all crossing "
        "scenarios."
    )

    document.add_paragraph("Experiments", style="Heading 1")
    document.add_paragraph("Protocol and coverage", style="Heading 2")
    add_body(
        document,
        "The authoritative deterministic benchmark contains 29 author-curated cases across nine road-map configurations: seven "
        "base types (multi-lane straight, freeway mainline, freeway ramp, four-way intersection, T-intersection, curve road, and "
        "roundabout) plus equal-angle and asymmetric Y-intersection variants. Cases cover lane-change/overtake, cut-in, sudden-brake "
        "rear-end, turn-versus-straight conflict, cross traffic, merge, opposite intrusion, roundabout entry/exit, and mixed background "
        "flows. Fixed inputs and mock-LLM outputs isolate the deterministic generation chain. Separate historical trials characterize "
        "live-LLM variability.",
        first=True,
    )
    add_table(
        document,
        "Table 1.",
        "Specification conformity under fixed-input deterministic evaluation.",
        ["Validation item", "Evaluated", "Passed", "Evidence unit"],
        [
            ["Road-type consistency", "29", "29", "Scenario cases"],
            ["Vehicle-count conformity", "29", "29", "Scenario cases"],
            ["Background-actor count", "29", "29", "Scenario cases"],
            ["Required background maneuver conformity", "29", "29", "Scenario cases"],
            ["Route directionality", "29", "29", "Scenario cases"],
            ["Explicit geometry constraints", "5", "5", "Constrained cases"],
            ["Collision expectation", "21", "21", "Core interactions"],
            ["Conflict-point presence", "11", "11", "Required cases"],
            ["Interaction timing semantics", "21", "21", "Core interactions"],
            ["Target primitive execution", "13", "13", "Primitive types"],
            ["Structured fields overall", "182", "182", "Field labels"],
        ],
        [1.82, 0.72, 0.62, 1.54],
    )
    add_body(
        document,
        "Denominators differ because checks apply to different evidence units. The 100% values describe conformity on the frozen, "
        "author-curated benchmark and do not imply perfect parsing or generalization for arbitrary requests."
    )
    add_table(
        document,
        "Table 2.",
        "Benchmark composition and coverage by road configuration.",
        ["Road configuration", "Passed", "Total actors per case", "Background actors", "Representative interactions"],
        [
            ["Multi-lane straight", "4/4", "3-8", "0-8", "Lane-change, cut-in, rear-end, dense flow"],
            ["Freeway mainline", "3/3", "3-8", "1-8", "Highway cut-in, high-speed rear-end, flow"],
            ["Freeway ramp", "3/3", "4-6", "2-6", "Merge conflict, insufficient yielding, flow"],
            ["Four-way intersection", "4/4", "3-8", "1-8", "Left-turn, rear-end, crossing, mixed flow"],
            ["T-intersection", "3/3", "4-6", "2-6", "Turn-straight, post-turn conflict, mixed flow"],
            ["Curve road", "3/3", "2-6", "0-6", "Opposite intrusion, rear-end, safe flow"],
            ["Roundabout", "4/4", "4-8", "2-8", "Exit cut-in, entry merge, circulation, flow"],
            ["Y-intersection, 120 deg", "3/3", "4-6", "2-6", "Turn-crossing, merge-like conflict, flow"],
            ["Asymmetric Y-intersection", "2/2", "4", "2", "Turn collision, oblique close crossing"],
            ["Overall", "29/29", "2-8", "0-8", "Nine road-map configurations"],
        ],
        [1.08, 0.48, 0.70, 0.67, 1.77],
    )
    add_body(
        document,
        "Total actors include every actor instantiated in a case. In background-only flow cases there is no core ego-risk pair, so "
        "the background-actor count can equal the total actor count; it never exceeds it within an individual case."
    )
    document.add_paragraph("Semantic, trajectory, and risk validity", style="Heading 2")
    add_body(
        document,
        "All 182 frozen structured fields match their author-defined labels, including road type, vehicle count, background count, "
        "collision expectation, directionality, and explicit map constraints. This is an internal specification-consistency result, "
        "not evidence of perfect parsing for arbitrary text. In the full benchmark, 29/29 cases pass the combined map, direction, "
        "trajectory, risk, background, and visualization gates. Thirteen target primitives have execution-confirmed outputs. Among "
        "21 cases with a core interaction, all satisfy the configured arrival order, time window, primitive risk phase, and collision "
        "expectation. Detailed interaction-level timing and risk statistics are reported in the supplementary material."
    )
    document.add_paragraph("Background scaling and component analysis", style="Heading 2")
    add_body(
        document,
        "A controlled density experiment adds 0, 2, 4, and 6 background actors to a fixed core interaction. The core minimum "
        "distance (1.27 m) and TTC (1.06 s) remain unchanged in all four settings, and no unintended collision is introduced. This "
        "tests the intended function of resource protection under a controlled layout; it does not establish invariance for arbitrary "
        "traffic density. Internal baselines and strict ablations quantify how often the complete predefined constraint set remains "
        "satisfied when a major component is removed."
    )
    add_table(
        document,
        "Table 3.",
        "Internal baseline and ablation results on the same 29-case specification.",
        ["Variant", "Passed", "Rate", "Primary missing capability"],
        [
            ["Random map/route", "1/29", "3.45%", "Map and route grounding"],
            ["Direct plan without InteractionGraph", "7/29", "24.14%", "Interaction decomposition"],
            ["Scenario-specific skill upper bound", "9/29", "31.03%", "Reusable coverage"],
            ["No timing alignment", "0/29", "0.00%", "Temporal risk formation"],
            ["No ResourceAllocator", "10/29", "34.48%", "Background protection"],
            ["No interaction refinement", "22/29", "75.86%", "Local risk reachability"],
            ["RoadSceneAgent", "29/29", "100.00%", "Full constrained pipeline"],
        ],
        [1.65, 0.65, 0.65, 1.75],
    )
    add_body(
        document,
        "The scenario-specific skill row is a coverage-constrained upper bound rather than a complete external reimplementation; "
        "all other listed variants are evaluated within the project pipeline. Consequently, these results support component necessity "
        "for the internal constraint chain but should not be interpreted as state-of-the-art comparison."
    )
    document.add_paragraph("Live-LLM robustness", style="Heading 2")
    add_body(
        document,
        "Across 71 saved historical end-to-end live-LLM trials, 54 succeed (76.06%). Failures include map retrieval mismatch, "
        "unsupported planning, schema/API errors, and other pipeline faults. The mean latency is 119.10 s and the median is 115.50 s. "
        "Schema normalization, hard map constraints, executable-skill checks, and rule fallback limit error propagation, but the "
        "historical record shows that model-side uncertainty remains."
    )

    document.add_paragraph("Qualitative Analysis", style="Heading 1")
    add_body(
        document,
        "Figure 2 uses one frozen four-way-intersection near-miss to expose the generation chain without changing the map, initial "
        "actors, route bindings, paths, or risk semantics between panels. Map grounding assigns legal incoming approaches and roles. "
        "Interaction planning marks the ego-left-turn/risk-straight dangerous edge while keeping three background actors independent. "
        "Primitive execution produces the turn-left and fast-approach paths. Timing then creates a non-collision near-miss with a "
        "minimum center distance of 1.166 m, arrival difference of 0.359 s, and highlighted risk-moment TTC* of 1.036 s. The displayed "
        "vehicle rectangles are non-intersecting; `collision=false` is preserved.",
        first=True,
    )
    add_figure(
        document,
        SHOWCASE_FIG,
        "Figure 2.",
        "Progressive generation for the same frozen scenario: (a) map grounding, (b) interaction planning, (c) primitive spatial paths, and (d) timed near-miss validation. The candidate was selected for qualitative readability under predefined legality and non-collision criteria; benchmark conclusions are reported separately in Table 2.",
    )
    add_body(
        document,
        "Historical failures clarify why each guardrail is needed. Early Y-intersection requests were matched to geometrically "
        "different T-junctions until branch angles became hard constraints. Other runs produced files and images but failed collision "
        "expectation, direction, or timing checks. Background planners also overused straight routes before maneuver diversity and "
        "reserved-region checks were introduced. A scenario is therefore accepted only when its full evidence chain passes, not when "
        "a trajectory image merely appears plausible."
    )

    document.add_paragraph("Traffic-Control-Aware Supplementary Experiments", style="Heading 1")
    add_body(
        document,
        "The 29-case main benchmark assumes unsignalized priority control or a pre-specified right-of-way. We therefore conduct three "
        "additional deterministic experiments to isolate movement-level traffic-control semantics without changing the scope of the "
        "main benchmark. A fixed-window SignalControlPlan binds signal states to route movements and applies stop, hold, release, "
        "permissive-yield, or planned-violation behavior to the generated TimedTrajectory. These experiments use no live LLM call. "
        "The permissive-left and protected-left cases share the same map, actors, route bindings, spatial paths, and uncontrolled timed "
        "trajectory; only the signal plan and compliance behavior differ.",
        first=True,
    )
    add_figure(
        document,
        SIGNAL_FIG,
        "Figure 3.",
        "Traffic-control-aware supplementary cases: (a) red-light-running crossing near-miss, (b) permissive-left unsafe-gap near-miss, and (c) protected-left negative control. Detailed metrics are reported in Table 4.",
    )
    add_table(
        document,
        "Table 4.",
        "Traffic-control-aware supplementary results. TTC* is the projected TTC when a closing actor pair first enters the 10 m risk range.",
        ["Experiment", "Signal and right-of-way setting", "Observed result", "Status"],
        [
            [
                "S1: red-light-running crossing near-miss",
                "ego green; risk actor red with planned violation",
                "d_min=1.147 m; TTC*=0.969 s; Delta t=-0.237 s; one red violation; collision=false",
                "PASS",
            ],
            [
                "S2: permissive left-turn near-miss",
                "ego permissive green with unsafe gap acceptance; opposing through has priority on green",
                "near-miss caused by unsafe gap acceptance; d_min=1.060 m; TTC*=0.864 s; PET=0.570 s; zero red violations; collision=false",
                "PASS",
            ],
            [
                "S3: protected-left negative control",
                "ego protected left arrow; opposing through stopped on red",
                "no conflict-zone overlap; PET=2.430 s; d_min=6.402 m; zero red violations; collision=false",
                "PASS",
            ],
        ],
        [1.25, 1.35, 1.75, 0.45],
    )
    add_body(
        document,
        "S1 detects exactly the planned red-light violation while preserving a non-collision crossing near-miss. S2 separates unsafe "
        "gap acceptance under a permissive phase from red-light running: the intended near-miss is retained with zero red violations. "
        "In S3, active stop-hold-release control prevents conflict-zone overlap and increases PET to 2.430 s, suppressing the core risk. "
        "The five source hashes for the S2/S3 map, composition plan, XYPath, route bindings, and pre-control TimedTrajectory are "
        "identical, supporting the counterfactual comparison. All three supplementary cases pass, and the unchanged main pipeline "
        "retains 29/29 passes with signal control disabled by default. The two result sets are reported separately: the original 29 "
        "cases are not described as signal-controlled experiments."
    )

    document.add_paragraph("Limitations and Conclusion", style="Heading 1")
    add_body(
        document,
        "RoadSceneAgent's strongest evidence concerns a transparent, structure-constrained trajectory-generation chain. The benchmark "
        "is author-curated, and its 29/29 result does not prove generalization to independent prompts. Collision is currently evaluated "
        "with a trajectory-level approximation, and conventional minimum TTC is less informative for some crossing and roundabout "
        "interactions. The traffic-control supplement supports fixed-window, movement-level signal plans, but it does not model adaptive "
        "signal controllers, network-wide phase coordination, or perception uncertainty. The system also does not learn a human-driving "
        "distribution or execute a high-fidelity perception-planning-control loop. Future evaluation should freeze an independent request "
        "set, use oriented vehicle boxes and PET where appropriate, and "
        "track selected trajectories with a kinematic bicycle model before simulator export.",
        first=True,
    )
    add_body(
        document,
        "This paper introduced RoadSceneAgent, which uses InteractionGraphs to organize multi-agent semantics, SceneFragments as the "
        "unit of skill reuse, map-bound primitives to generate paths, and interaction-aware timing and validation to form executable "
        "risk interactions. The evaluated pipeline transforms natural-language requests into inspectable TimedTrajectories while "
        "keeping LLM uncertainty outside the geometric and safety-critical execution layer. The results indicate that fragment-level "
        "reuse and deterministic guardrails are a practical basis for constructing trajectory-level scenario assets for downstream "
        "automated-driving simulation and testing."
    )

    document.add_paragraph("References", style="HeadingUnn1")
    references = [
        "Xu C, Ding W, Lyu W, et al. SafeBench: A benchmarking platform for safety evaluation of autonomous vehicles. Advances in Neural Information Processing Systems. 2022;35:25667-25682.",
        "Dosovitskiy A, Ros G, Codevilla F, Lopez A, Koltun V. CARLA: An open urban driving simulator. Proc. CoRL. 2017:1-16.",
        "Fremont DJ, Kim E, Dreossi T, et al. Scenic: A language for scenario specification and data generation. Machine Learning. 2023;112:3805-3849.",
        "Wang J, Pun A, Tu J, et al. AdvSim: Generating safety-critical scenarios for self-driving vehicles. Proc. CVPR. 2021:9909-9918.",
        "Ding W, Chen B, Xu M, Zhao D. Learning to Collide: An adaptive safety-critical scenarios generating method. Proc. IEEE/RSJ IROS. 2020:2243-2250.",
        "Tan S, Wong K, Wang S, Manivasagam S, Ren M, Urtasun R. SceneGen: Learning to generate realistic traffic scenes. Proc. CVPR. 2021.",
        "Feng L, Li Q, Peng Z, Tan S, Zhou B. TrafficGen: Learning to generate diverse and realistic traffic scenarios. Proc. IEEE ICRA. 2023.",
        "Ding W, Cao Y, Zhao D, Xiao C, Pavone M. RealGen: Retrieval augmented generation for controllable traffic scenarios. Proc. ECCV. 2024:93-110.",
        "Tan S, Ivanovic B, Chen Y, et al. Promptable closed-loop traffic simulation. arXiv:2409.05863. 2024.",
        "Zhang J, Xu C, Li B. ChatScene: Knowledge-enabled safety-critical scenario generation for autonomous vehicles. Proc. CVPR. 2024:15459-15469.",
        "Cai X, Bai X, Cui Z, et al. Text2Scenario: Text-driven scenario generation for autonomous driving test. arXiv:2503.02911. 2025.",
        "Tan S, Ivanovic B, Weng X, Pavone M, Krahenbuhl P. Language conditioned traffic generation. arXiv:2307.07947. 2023.",
        "Zhong Z, Rempe D, Chen Y, et al. Language-guided traffic simulation via scene-level diffusion. arXiv:2306.06344. 2023.",
        "Alvarez Lopez P, Behrisch M, Bieker-Walz L, et al. Microscopic traffic simulation using SUMO. Proc. IEEE ITSC. 2018:2575-2582.",
        "ASAM e.V. ASAM OpenSCENARIO: User guide and standard specification. Association for Standardization of Automation and Measuring Systems. 2022.",
        "Althoff M, Koschi M, Manzinger S. CommonRoad: Composable benchmarks for motion planning on roads. Proc. IEEE Intelligent Vehicles Symposium. 2017.",
        "Lu Q, Wang X, Jiang Y, et al. OmniTester: Multimodal large language model driven scenario testing for autonomous vehicles. Automotive Innovation. 2025;8:838-852.",
        "Nguyen TH, Vuong TG, Duong HN, et al. Generating critical scenarios for testing automated driving systems. arXiv:2412.02574. 2024.",
    ]
    for index, reference in enumerate(references, 1):
        add_reference(document, index, reference)

    document.save(OUTPUT)
    result = {
        "output": str(OUTPUT),
        "paragraphs": len(document.paragraphs),
        "tables": len(document.tables),
        "inline_shapes": len(document.inline_shapes),
        "sections": len(document.sections),
        "template": str(TEMPLATE),
        "figures": [str(ARCH_FIG), str(SHOWCASE_FIG), str(SIGNAL_FIG)],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    build()
