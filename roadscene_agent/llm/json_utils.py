"""Utilities for extracting JSON from LLM text responses."""

from __future__ import annotations

import json
import re
from typing import Any


class LLMJSONError(ValueError):
    pass


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = _strip_markdown_fence(text.strip())
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = json.loads(_balanced_object(cleaned))
    if not isinstance(parsed, dict):
        raise LLMJSONError("Expected a JSON object.")
    return parsed


def _strip_markdown_fence(text: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _balanced_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise LLMJSONError("No JSON object found in LLM response.")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise LLMJSONError("JSON object is not balanced.")
