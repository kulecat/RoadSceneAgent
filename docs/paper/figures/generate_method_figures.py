"""Generate editable SVG and 300 DPI PNG method figures without Matplotlib."""

from __future__ import annotations

import html
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUTPUT_DIR = Path(__file__).resolve().parent
WIDTH = 2400
HEIGHT = 1320

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#9B59B6",
    "gray": "#667085",
    "light": "#F5F7FA",
    "line": "#25324B",
    "white": "#FFFFFF",
}


class Canvas:
    def __init__(self, title: str):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), COLORS["white"])
        self.draw = ImageDraw.Draw(self.image)
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        ]
        self.text(WIDTH / 2, 52, title, 38, bold=True, anchor="mm")

    @staticmethod
    def font(size: int, bold: bool = False):
        name = "arialbd.ttf" if bold else "arial.ttf"
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
        return ImageFont.load_default()

    def rect(self, x, y, w, h, fill, outline=None, width=3, radius=12):
        outline = outline or COLORS["line"]
        self.draw.rounded_rectangle((x, y, x + w, y + h), radius=radius, fill=fill, outline=outline, width=width)
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" '
            f'stroke="{outline}" stroke-width="{width}"/>'
        )

    def line(self, x1, y1, x2, y2, color, width=4, dash=None):
        self.draw.line((x1, y1, x2, y2), fill=color, width=width)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{width}"{dash_attr}/>'
        )

    def arrow(self, x1, y1, x2, y2, color=None, width=4, both=False):
        color = color or COLORS["line"]
        self.line(x1, y1, x2, y2, color, width)
        self._arrow_head(x1, y1, x2, y2, color)
        if both:
            self._arrow_head(x2, y2, x1, y1, color)

    def _arrow_head(self, x1, y1, x2, y2, color):
        angle = math.atan2(y2 - y1, x2 - x1)
        size = 18
        left = (x2 - size * math.cos(angle - 0.55), y2 - size * math.sin(angle - 0.55))
        right = (x2 - size * math.cos(angle + 0.55), y2 - size * math.sin(angle + 0.55))
        points = [(x2, y2), left, right]
        self.draw.polygon(points, fill=color)
        svg_points = " ".join(f"{round(x, 2)},{round(y, 2)}" for x, y in points)
        self.svg.append(f'<polygon points="{svg_points}" fill="{color}"/>')

    def circle(self, x, y, r, fill, outline="white", width=3):
        self.draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=width)
        self.svg.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{outline}" stroke-width="{width}"/>'
        )

    def polygon(self, points, fill, outline=None, width=2):
        self.draw.polygon(points, fill=fill)
        if outline:
            self.draw.line(points + [points[0]], fill=outline, width=width)
        svg_points = " ".join(f"{x},{y}" for x, y in points)
        stroke = outline or "none"
        self.svg.append(f'<polygon points="{svg_points}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def text(self, x, y, value, size=24, color=None, bold=False, anchor="mm"):
        color = color or COLORS["line"]
        font = self.font(size, bold)
        lines = str(value).split("\n")
        spacing = max(4, size // 5)
        boxes = [self.draw.textbbox((0, 0), line, font=font) for line in lines]
        widths = [box[2] - box[0] for box in boxes]
        heights = [box[3] - box[1] for box in boxes]
        total_h = sum(heights) + spacing * (len(lines) - 1)
        if anchor == "mm":
            top = y - total_h / 2
        elif anchor == "mt":
            top = y
        else:
            top = y
        for line, line_w, line_h in zip(lines, widths, heights):
            left = x - line_w / 2 if anchor.startswith("m") else x
            self.draw.text((left, top), line, fill=color, font=font)
            weight = "bold" if bold else "normal"
            self.svg.append(
                f'<text x="{x}" y="{top + line_h}" text-anchor="middle" fill="{color}" '
                f'font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}">{html.escape(line)}</text>'
            )
            top += line_h + spacing

    def label_box(self, x, y, w, h, value, fill, outline=None, size=23):
        self.rect(x, y, w, h, fill, outline)
        self.text(x + w / 2, y + h / 2, value, size=size)

    def save(self, name: str):
        self.svg.append("</svg>")
        (OUTPUT_DIR / f"{name}.svg").write_text("\n".join(self.svg), encoding="utf-8")
        self.image.save(OUTPUT_DIR / f"{name}.png", dpi=(300, 300))


def system_architecture():
    c = Canvas("RoadSceneAgent: Structure-Constrained Trajectory-Level Scenario Generation")
    bands = [
        (120, 285, "LLM Semantic Layer", COLORS["blue"], "#EAF5FB"),
        (455, 350, "Structure-Constrained Planning Layer", COLORS["green"], "#EAF7F2"),
        (855, 325, "Trajectory Generation and Validation Layer", COLORS["orange"], "#FFF7E5"),
    ]
    for y, h, title, edge, fill in bands:
        c.rect(35, y, WIDTH - 70, h, fill, edge, 3, 4)
        c.text(65, y + 25, title, 26, edge, bold=True, anchor="lt")

    top = [(110, "Natural-language\nrequest"), (630, "Scenario\nexpansion"), (1150, "ScenarioQuery\nand constraints"), (1670, "Map-aware\nrefinement")]
    for x, label in top:
        c.label_box(x, 230, 360, 115, label, "#DCEFFA", COLORS["blue"])
    for first, second in zip(top, top[1:]):
        c.arrow(first[0] + 360, 288, second[0] - 16, 288, COLORS["blue"])

    middle = [(70, "Map-RAG\nretrieve / generate"), (535, "ActorRolePlan"), (1000, "InteractionGraph"), (1465, "SceneFragment\nretrieval"), (1930, "ResourceAllocator")]
    for x, label in middle:
        c.label_box(x, 590, 360, 125, label, "#DDF2E9", COLORS["green"])
    for first, second in zip(middle, middle[1:]):
        c.arrow(first[0] + 360, 652, second[0] - 15, 652, COLORS["green"])

    bottom = [(70, "Map binding\nand anchors"), (535, "PrimitivePlan\nFrenet skeleton"), (1000, "XYPath and\ntiming calibration"), (1465, "Interaction-aware\nrefinement"), (1930, "Global validation\nand export")]
    for x, label in bottom:
        c.label_box(x, 990, 360, 125, label, "#FFF0CB", COLORS["orange"])
    for first, second in zip(bottom, bottom[1:]):
        c.arrow(first[0] + 360, 1052, second[0] - 15, 1052, COLORS["orange"])

    c.arrow(1330, 345, 255, 590, COLORS["gray"])
    c.arrow(2110, 715, 255, 990, COLORS["gray"])
    c.text(WIDTH / 2, 1245, "LLMs never directly emit final XY coordinates or executable trajectories.", 24, COLORS["gray"])
    c.save("system_architecture")


def scene_fragment_composition():
    c = Canvas("InteractionGraph-Driven Scene Fragment Reuse and Composition")
    c.text(340, 155, "InteractionGraph", 30, bold=True)
    nodes = {
        "ego": (220, 350, COLORS["blue"]),
        "risk": (470, 350, COLORS["red"]),
        "bg1": (220, 675, COLORS["green"]),
        "bg2": (470, 675, COLORS["green"]),
    }
    for label, (x, y, color) in nodes.items():
        c.circle(x, y, 58, color)
        c.text(x, y, label, 23, COLORS["white"], bold=True)
    c.arrow(280, 350, 408, 350, COLORS["red"], 6, both=True)
    c.text(345, 270, "dangerous edge", 21, COLORS["red"])
    c.arrow(280, 675, 408, 675, COLORS["green"], 6, both=True)
    c.text(345, 595, "safe edge", 21, COLORS["green"])

    c.label_box(710, 255, 480, 190, "Core SceneFragment\nego + risk actor\npriority: dangerous", "#FBE9E2", COLORS["red"], 24)
    c.label_box(710, 585, 480, 190, "Background SceneFragment\nbg1 + bg2\npriority: background", "#E4F4ED", COLORS["green"], 24)
    c.arrow(535, 350, 690, 350, COLORS["red"])
    c.arrow(535, 675, 690, 675, COLORS["green"])

    c.label_box(1390, 180, 760, 155, "ResourceAllocator\nreserve lanes + conflict point + time window", "#F1EAF6", COLORS["purple"], 25)
    c.arrow(1190, 350, 1380, 270, COLORS["purple"])
    c.arrow(1190, 675, 1480, 335, COLORS["purple"])
    c.label_box(1390, 465, 760, 155, "ComposedScenarioPlan\n1 core fragment + N background fragments", "#F1EAF6", COLORS["purple"], 25)
    c.arrow(1770, 335, 1770, 450, COLORS["purple"])
    c.label_box(1390, 770, 760, 230, "PrimitivePlan\nego: turn_left -> route_follow\nrisk: fast_approach\nbackground: safe route_follow", "#FFF0CB", COLORS["orange"], 25)
    c.arrow(1770, 620, 1770, 755, COLORS["orange"])

    c.text(350, 1020, "Reuse key", 27, bold=True)
    c.text(350, 1100, "interaction type + actor roles\n+ map preconditions", 23, COLORS["gray"])
    c.text(WIDTH / 2, 1240, "The reusable unit is an interaction fragment, not a complete road-specific scenario.", 24, COLORS["gray"])
    c.save("scene_fragment_composition")


def timing_refinement():
    c = Canvas("Interaction-Aware Timing Calibration and Constrained Risk Refinement")
    c.text(610, 135, "Spatial paths and interaction anchor", 28, bold=True)
    c.text(1800, 135, "Corridor-constrained refinement", 28, bold=True)

    for origin_x in (80, 1270):
        for offset in (0, 120, 300, 420):
            y = 270 + offset
            c.line(origin_x, y, origin_x + 1030, y, "#B8C0CC", 3, "12 10" if offset in (120, 300) else None)

    c.line(150, 625, 1035, 325, COLORS["blue"], 9)
    c.line(150, 390, 1035, 390, COLORS["red"], 9)
    c.polygon([(660, 475), (672, 505), (705, 505), (679, 524), (689, 556), (660, 537), (631, 556), (641, 524), (615, 505), (648, 505)], COLORS["orange"], COLORS["line"], 3)
    c.text(785, 515, "interaction anchor", 21)

    c.line(1340, 625, 2225, 325, COLORS["blue"], 9)
    c.line(1340, 390, 1610, 390, COLORS["red"], 9)
    c.line(1610, 390, 1820, 455, COLORS["red"], 9)
    c.line(1820, 455, 2040, 405, COLORS["red"], 9)
    c.line(2040, 405, 2225, 390, COLORS["red"], 9)
    c.line(1340, 390, 2225, 390, COLORS["red"], 3, "10 10")
    c.text(1850, 270, "bounded lateral bias", 21, COLORS["red"])
    c.arrow(1850, 295, 1820, 435, COLORS["red"])

    c.text(600, 770, "Before timing calibration", 27, bold=True)
    c.text(1800, 770, "After semantic timing alignment", 27, bold=True)
    for x0 in (120, 1320):
        c.line(x0, 900, x0 + 920, 900, COLORS["gray"], 3)
        c.line(x0, 1040, x0 + 920, 1040, COLORS["gray"], 3)
        c.text(x0 - 55, 900, "ego", 22)
        c.text(x0 - 55, 1040, "risk", 22)

    c.line(210, 900, 980, 900, COLORS["blue"], 9)
    c.line(150, 1040, 810, 1040, COLORS["red"], 9)
    c.circle(720, 900, 13, COLORS["blue"], COLORS["blue"])
    c.circle(520, 1040, 13, COLORS["red"], COLORS["red"])
    c.line(520, 850, 520, 1080, COLORS["red"], 2, "8 8")
    c.line(720, 850, 720, 1080, COLORS["blue"], 2, "8 8")
    c.text(620, 1170, "arrival mismatch", 22, COLORS["gray"])

    c.line(1410, 900, 2180, 900, COLORS["blue"], 9)
    c.line(1500, 1040, 2160, 1040, COLORS["red"], 9)
    c.circle(1920, 900, 13, COLORS["blue"], COLORS["blue"])
    c.circle(1885, 1040, 13, COLORS["red"], COLORS["red"])
    c.line(1885, 850, 1885, 1080, COLORS["red"], 2, "8 8")
    c.line(1920, 850, 1920, 1080, COLORS["blue"], 2, "8 8")
    c.text(1900, 1170, "t_risk - t_ego = semantic delta t", 22, COLORS["line"])
    c.save("timing_refinement")


def main():
    system_architecture()
    scene_fragment_composition()
    timing_refinement()


if __name__ == "__main__":
    main()

