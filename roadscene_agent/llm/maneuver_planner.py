"""LLM-first maneuver planning with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from roadscene_agent.llm.client import LLMClient, LLMClientError
from roadscene_agent.llm.json_utils import extract_json_object
from roadscene_agent.llm.prompts import maneuver_plan_prompt
from roadscene_agent.llm.schemas import LLMManeuverPlan
from roadscene_agent.road_rag.schemas import RetrievalResult, ScenarioQuery


@dataclass
class ManeuverPlanMetadata:
    source: str
    reasoning_summary: str = ""
    error: str | None = None
    llm_payload: dict[str, Any] = field(default_factory=dict)


def plan_maneuver_with_llm_or_rules(
    request: str,
    scenario_id: str,
    query: ScenarioQuery,
    retrieval_result: RetrievalResult,
    client: LLMClient | None = None,
    use_llm: bool = True,
) -> tuple[LLMManeuverPlan, ManeuverPlanMetadata]:
    if use_llm:
        client = client or LLMClient.from_env_or_none()
        if client is not None:
            try:
                payload = _normalize_raw_maneuver_payload(
                    extract_json_object(
                        client.messages(
                            maneuver_plan_prompt(request, retrieval_result.map_info, retrieval_result),
                            max_tokens=4096,
                        )
                    )
                )
                plan = LLMManeuverPlan.model_validate(payload)
                plan = _normalize_plan(plan, scenario_id, request)
                return (
                    plan,
                    ManeuverPlanMetadata(
                        source="llm",
                        reasoning_summary=plan.reasoning_summary,
                        llm_payload=payload,
                    ),
                )
            except (LLMClientError, ValueError) as exc:
                plan = _rule_plan(scenario_id, request, query)
                return plan, ManeuverPlanMetadata(source="rules_fallback", error=str(exc))
    return _rule_plan(scenario_id, request, query), ManeuverPlanMetadata(source="rules", reasoning_summary="LLM disabled or unavailable.")


def _rule_plan(scenario_id: str, request: str, query: ScenarioQuery) -> LLMManeuverPlan:
    return LLMManeuverPlan(
        supported=False,
        scenario_type=query.scenario_type,
        unsupported_reason="Deprecated maneuver planner is no longer used; use InteractionGraph + SceneFragmentComposer.",
        reasoning_summary="scenario-level skill routing has been removed",
    )


def _normalize_plan(plan: LLMManeuverPlan, scenario_id: str, request: str) -> LLMManeuverPlan:
    if not plan.supported:
        return plan
    return LLMManeuverPlan(
        supported=False,
        scenario_type=plan.scenario_type,
        unsupported_reason="Deprecated maneuver planner no longer executes scenario-level skills.",
        reasoning_summary=plan.reasoning_summary,
    )


def _normalize_raw_maneuver_payload(payload: dict) -> dict:
    if payload.get("behavior_tree") == {}:
        payload["behavior_tree"] = None
    if payload.get("maneuver_spec") == {}:
        payload["maneuver_spec"] = None
    if "scenario_type" not in payload:
        payload["scenario_type"] = "generic"
    return payload
