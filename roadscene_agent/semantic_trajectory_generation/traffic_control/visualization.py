"""Pillow overlays for movement-level traffic-control evidence."""

from __future__ import annotations

from PIL import ImageDraw

from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    SignalControlPlan,
    SignalEventReport,
    SignalValidationReport,
)

STOP_LINE_OUTLINE = (20, 20, 20)
SIGNAL_RED = (196, 40, 40)
SIGNAL_GREEN = (35, 139, 69)
SIGNAL_YELLOW = (225, 171, 20)
SIGNAL_TEXT = (28, 32, 36)
BOX_BORDER = (126, 134, 142)
BOX_FILL = (255, 255, 255)


def draw_signal_overlay(
    draw: ImageDraw.ImageDraw,
    transform,
    plan: SignalControlPlan,
    events: SignalEventReport | None,
    validation: SignalValidationReport | None,
    fonts,
    bounds: tuple[int, int, int, int],
) -> None:
    event_by_movement = {
        event.movement_id: event
        for event in (events.events if events is not None else [])
    }
    for stop_line in plan.stop_lines:
        first = transform(stop_line.endpoints[0])
        second = transform(stop_line.endpoints[1])
        draw.line([first, second], fill=STOP_LINE_OUTLINE, width=9)
        draw.line([first, second], fill=(255, 255, 255), width=5)

    for movement in plan.movement_states:
        stop_line = plan.stop_line_for_movement(movement.movement_id)
        event = event_by_movement.get(movement.movement_id)
        event_time = event.stop_line_crossing_time if event is not None else None
        state = plan.state_at(movement.movement_id, event_time) if event_time is not None else movement.intervals[0].state
        center = transform(stop_line.center)
        marker = (center[0] + 18, center[1] - 18)
        _draw_signal_marker(draw, marker, state, fonts.small)

    if events is not None:
        expectations = {item.actor_id: item for item in plan.actor_expectations}
        for event in events.events:
            expectation = expectations[event.actor_id]
            if event.crossing_point is not None and event.violation_detected:
                point = transform(event.crossing_point)
                draw.ellipse(
                    (point[0] - 11, point[1] - 11, point[0] + 11, point[1] + 11),
                    outline=SIGNAL_RED,
                    width=5,
                )
                _draw_box(draw, (point[0] + 16, point[1] + 12), "RED-LIGHT VIOLATION", fonts.small, SIGNAL_RED, bounds)
            elif expectation.expected_violation == "unsafe_gap_acceptance" and event.crossing_point is not None:
                point = transform(event.crossing_point)
                _draw_box(draw, (point[0] + 16, point[1] + 12), "YIELD / unsafe gap", fonts.small, SIGNAL_YELLOW, bounds)
            elif expectation.expected_compliance == "protected":
                stop_line = plan.stop_line_for_movement(expectation.movement_id)
                point = transform(stop_line.center)
                _draw_box(draw, (point[0] + 18, point[1] + 16), "Protected left", fonts.small, SIGNAL_GREEN, bounds)
            elif event.stopped_before_line:
                stop_line = plan.stop_line_for_movement(expectation.movement_id)
                point = transform(stop_line.center)
                _draw_box(draw, (point[0] + 18, point[1] + 16), "Stopped on red", fonts.small, SIGNAL_RED, bounds)

    if validation is not None:
        metrics = [
            f"Signal validation: {'PASS' if validation.passed else 'FAIL'}",
            f"red violations: {validation.signal_compliance.get('red_light_violation_count', 0)}",
        ]
        pet = validation.conflict_zone.get("pet_s")
        if pet is not None:
            metrics.append(f"PET: {float(pet):.2f} s")
        _draw_box(draw, (bounds[2] - 290, bounds[1] + 18), "\n".join(metrics), fonts.small, SIGNAL_GREEN if validation.passed else SIGNAL_RED, bounds)


def _draw_signal_marker(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    state: str | None,
    font,
) -> None:
    color = {
        "RED": SIGNAL_RED,
        "YELLOW": SIGNAL_YELLOW,
        "GREEN": SIGNAL_GREEN,
        "GREEN_LEFT_ARROW": SIGNAL_GREEN,
        "PERMISSIVE_GREEN": SIGNAL_GREEN,
    }.get(state, BOX_BORDER)
    x, y = center
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline=STOP_LINE_OUTLINE, width=2)
    label = {
        "GREEN_LEFT_ARROW": "LEFT ARROW",
        "PERMISSIVE_GREEN": "PERMISSIVE",
    }.get(state, state or "UNKNOWN")
    draw.text((x + 15, y - 10), label, fill=SIGNAL_TEXT, font=font)


def _draw_box(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    font,
    accent: tuple[int, int, int],
    bounds: tuple[int, int, int, int],
) -> None:
    text_box = draw.multiline_textbbox((0, 0), text, font=font, spacing=3)
    width = text_box[2] - text_box[0] + 18
    height = text_box[3] - text_box[1] + 14
    x = min(max(position[0], bounds[0] + 6), bounds[2] - width - 6)
    y = min(max(position[1], bounds[1] + 6), bounds[3] - height - 6)
    draw.rounded_rectangle((x, y, x + width, y + height), radius=4, fill=BOX_FILL, outline=BOX_BORDER, width=2)
    draw.rectangle((x, y, x + 5, y + height), fill=accent)
    draw.multiline_text((x + 10, y + 6), text, fill=SIGNAL_TEXT, font=font, spacing=3)
