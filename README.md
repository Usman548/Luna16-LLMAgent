# MRI Workflow Agent

An **LLM-based agent** that plans and executes **multi-step MRI imaging workflows**, combining natural-language planning with deep learning tools for segmentation and classification.

> **Disclaimer:** This is a research and demonstration framework. It is not intended for clinical diagnosis or medical decision-making.

## Features

- **Natural-language workflow planning** — describe your goal in plain English; the agent builds a step-by-step pipeline
- **LLM or rule-based planning** — uses OpenAI-compatible APIs when configured; falls back to keyword rules offline
- **Deep learning models** — 3D U-Net for segmentation, CNN volume classifier for screening
- **Modular tool registry** — load, preprocess, skull-strip, segment, register, analyze, classify, report
- **NIfTI I/O** — works with `.nii` / `.nii.gz` volumes or synthetic demo data

## Architecture

```
User Goal
    │
    ▼
WorkflowPlanner  ──►  LLM (optional) or rule-based fallback
    │
    ▼
WorkflowPlan (ordered steps)
    │
    ▼
WorkflowExecutor  ──►  Tool Registry
                           ├── load_volume
                           ├── preprocess_volume
                           ├── skull_strip
                           ├── run_segmentation   (3D U-Net)
                           ├── register_to_template
                           ├── analyze_segmentation
                           ├── classify_volume      (CNN)
                           └── generate_report
    │
    ▼
Artifacts + JSON report  (outputs/<session_id>/)
```

## Project structure

```
.
├── mri_agent/
│   ├── agent/           # Planner, executor, main agent loop
│   ├── models/          # 3D U-Net and volume classifier (PyTorch)
│   ├── tools/           # MRI workflow tools
│   ├── data/            # NIfTI I/O and preprocessing
│   ├── config.py        # Runtime configuration
│   └── schemas.py       # Workflow data structures
├── scripts/
│   ├── init_models.py   # Create demo model checkpoints
│   └── train_models.py  # Train on synthetic data
├── tests/               # Pytest suite
├── main.py              # CLI entry point
├── requirements.txt
├── pyproject.toml
└── .env.example
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/usman548/mri-workflow-agent.git
cd mri-workflow-agent
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt

# Editable install (recommended for development)
pip install -e .

# With LLM support
pip install -e ".[llm]"
```

### 4. Initialize model checkpoints

```bash
python scripts/init_models.py
```

### 5. (Optional) Configure LLM planning

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

## Usage

### Run a full pipeline (no API key required)

```bash
python main.py --no-llm "Run full brain MRI analysis with segmentation and classification"
```

### Analyze your own NIfTI scan

```bash
python main.py --no-llm --input path/to/scan.nii.gz "Segment lesions and classify pathology"
```

### Use LLM-based planning

```bash
python main.py "Register to template, segment brain tissue, and generate a report"
```

### JSON output

```bash
python main.py --no-llm --json "Analyze brain MRI"
```

### Train models on synthetic data

```bash
python scripts/train_models.py
```

### CLI options

| Flag | Description |
|------|-------------|
| `goal` | Natural-language workflow description |
| `--input`, `-i` | Path to input NIfTI file |
| `--no-llm` | Use rule-based planner (no API key needed) |
| `--device` | `cpu` or `cuda` |
| `--output-dir` | Custom output directory |
| `--json` | Print result summary as JSON |

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | API key for LLM planning |
| `OPENAI_BASE_URL` | — | Custom API endpoint |
| `MRI_AGENT_LLM_MODEL` | `gpt-4o-mini` | LLM model name |
| `MRI_AGENT_USE_LLM` | `true` | Enable/disable LLM planning |
| `MRI_AGENT_DEVICE` | `cpu` | PyTorch device |

## Output

Each run creates a session folder under `outputs/<session_id>/`:

| File | Description |
|------|-------------|
| `synthetic_input.nii.gz` or `loaded.nii.gz` | Input volume |
| `preprocessed.nii.gz` | Normalized, resampled volume |
| `skull_stripped.nii.gz` | Brain-extracted volume |
| `segmentation.nii.gz` | 3-class segmentation mask |
| `registered.nii.gz` | Template-aligned volume (if requested) |
| `report.json` | Structured workflow summary |

## Testing

```bash
python -m unittest discover -s tests -v
```

## Extending the agent

Add a new tool in `mri_agent/tools/` and register it in `mri_agent/tools/registry.py`:

```python
registry.register(ToolSpec(
    name="my_tool",
    description="What this tool does",
    parameters_schema={"param": "description"},
    handler=my_handler,
))
```

The LLM planner automatically includes registered tools in its catalog.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this project in research, please cite the repository:

```bibtex
@software{mri_workflow_agent,
  title  = {MRI Workflow Agent: LLM-based Multi-Step MRI Imaging Workflows},
  year   = {2026},
  url    = {https://github.com/usman548/mri-workflow-agent}
}
```
