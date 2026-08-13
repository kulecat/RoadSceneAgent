# RoadSceneAgent

RoadSceneAgent is an interaction-graph-guided pipeline for generating validated, trajectory-level multi-agent driving scenarios from natural-language requests.

## Repository Layout

- `roadscene_agent/`: framework implementation
- `data/`: structured maps, map sources, and generated map assets
- `tests/`: validation and regression tests
- `scripts/`: map and asset generation utilities
- `docs/`: design notes, usage documentation, and project materials
- `docs/github_pages/`: local source for the project showcase page
- `outputs/`: selected experiment reports and generated artifacts; temporary test output is ignored

The published visual showcase is served from the `gh-pages` branch:

<https://kulecat.github.io/RoadSceneAgent/>

## Environment

Create the conda environment with:

```powershell
conda env create -f environment.yml
conda activate roadsceneagent
```

For live LLM calls, copy `configs/llm_config.example.json` to `configs/llm_config.json` and fill in the provider credentials locally. The credential file is intentionally ignored by Git.

## Demos

On Windows, run:

```powershell
run_llm_demo.bat
```

The demo prompts for a natural-language scenario description and writes the generated scenario under `outputs/llm_pipeline/`.

To render a generated trajectory as a video:

```powershell
run_video_render.bat
```

The renderer asks for the path to `scenario/trajectory.json` and stops after a detected collision when the trajectory contains one.

## Tests

```powershell
pytest -q
```

## Project Page Preview

```powershell
cd docs/github_pages
python -m http.server 8000
```

Then open <http://localhost:8000>.
