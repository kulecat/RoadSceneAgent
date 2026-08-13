# LLM Pipeline Usage

This entrypoint connects RoadSceneAgent module 1 and the rebuilt module 2:

```text
user request
-> LangChain/lightweight/rule scenario expansion
-> LangChain/lightweight/rule ScenarioQuery
-> Map-RAG retrieval or clean-map generation
-> selected/generated map
-> LangChain/lightweight/rule map-aware scenario refinement
-> ActorRolePlan
-> InteractionGraph
-> SkillRetriever
-> SceneFragment planning
-> Resource allocation
-> primitive execution
-> timing / validation
-> pipeline_report.json
```

## LLM Configuration

The default LLM entry uses LangChain. The lightweight HTTP client is kept as a
fallback, and `--no-llm` still disables all LLM calls.

For DeepSeek OpenAI-compatible mode:

```powershell
$env:DEEPSEEK_API_KEY="<your-api-token>"
$env:DEEPSEEK_MODEL="deepseek-chat"
```

If you already have a Claude Code style DeepSeek config, RoadSceneAgent can
reuse `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_MODEL` while still calling DeepSeek
through the OpenAI-compatible `https://api.deepseek.com/v1` endpoint.

For the legacy Anthropic-compatible path:

```powershell
$env:ANTHROPIC_BASE_URL="https://api.deepseek.com/anthropic"
$env:ANTHROPIC_AUTH_TOKEN="<your-api-token>"
$env:ANTHROPIC_MODEL="deepseek-v4-pro[1m]"
```

Copy `configs/llm_config.example.json` to `configs/llm_config.json` for local
provider customization. Do not commit `configs/llm_config.json` or `.env`.

## Run

Interactive:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.pipeline.interactive_cli
```

One-shot:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.pipeline.interactive_cli `
  "主车跟随慢车后向左变道超车，目标车道后方快车接近形成风险"
```

Disable all LLM calls and use deterministic fallback:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.pipeline.interactive_cli `
  "我需要生成一个有四辆车，在T字路口，主车拐弯后被对向车撞击的场景" `
  --no-llm
```

Useful LLM options:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.pipeline.interactive_cli `
  "生成一个T字路口左转冲突场景" `
  --llm-config configs/llm_config.json `
  --provider deepseek `
  --model deepseek-chat `
  --stream-llm `
  --timeout-s 120
```

Disable LangChain but keep the lightweight client fallback:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.pipeline.interactive_cli `
  "生成一个变道超车风险场景" `
  --no-langchain
```

## Outputs

Default output root:

```text
outputs/llm_pipeline/<scenario_id>/
```

Important files:

- `pipeline_report.json`
- `map_retrieval_report.json`
- `detailed_scenario_description.json`
- `map_aware_detailed_scenario_description.json`
- `actor_role_plan.json`
- `interaction_graph.json`
- `skill_retrieval_report.json`
- `scene_fragments.json`
- `resource_allocation_report.json`
- `composed_scenario_plan.json`
- `llm_trace/<stage>_prompt.txt`
- `llm_trace/<stage>_raw_response.txt`
- `llm_trace/<stage>_parsed.json`
- `llm_trace/<stage>_error.txt`
- `scenario/primitive_composition_plan.json`
- `scenario/AnchorPlan.json`
- `scenario/FrenetPath.json`
- `scenario/XYPath.json`
- `scenario/trajectory.json`
- `scenario/validation_report.json`
- `scenario/visualization.png`
- `scenario/temporal_visualization.png`

The module-2 route builds an `InteractionGraph`, retrieves executable Skill
metadata, instantiates reusable `SceneFragment`s, and then calls registered
primitives. Only skills with `status = executable` may generate trajectories.
`metadata_only` skills are reported but never used to create fake trajectories.
