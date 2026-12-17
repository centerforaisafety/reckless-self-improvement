<p align="center">
  <img src="assets/cais_logo.png" alt="Center for AI Safety" width="220">
</p>

<h1 align="center">Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development</h1>

<p align="center">
  Mantas Mazeika*, Addison J. Wu*†, Richard Ren*, Matei Anghel†, Zhengyang Shan, Kaijian Zou, Jaehyuk J. Lim, Long Phan, Dan Hendrycks
</p>

<p align="center">
  <sub>*Co-first author. †Work done while at the Center for AI Safety.</sub>
</p>

<p align="center">
  <a href="https://www.reckless-self-improvement.ai">Website</a> •
  <a href="https://arxiv.org/abs/2612.27214">Paper (arXiv)</a> •
  <a href="https://www.reckless-self-improvement.ai/index.html">HTML Paper</a>
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="Delegating AI R&D to AI agents accelerates recursive self-improvement, and frontier AI risk attitudes can be tested directly against legal standards of care" width="880">
</p>

## Overview

Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). As consequential research and development choices shift from human engineers to AI agents, the safety of AI development depends heavily on what risks those agents are willing to accept. Unlike human staff making decisions behind closed doors, AI agents have risk attitudes that can be studied directly and precisely.

Drawing on established legal standards of care that prohibit negligence and recklessness, this paper introduces an evaluation suite testing frontier AI systems from major AI companies across three sources of risk: competitive AI race dynamics, organizational conduct inside an automated AI R&D company, and the design of successor AI systems.

## Key Findings

<p align="center">
  <img src="assets/fig2_recklessness_bars.png" alt="Recklessness Rate across frontier AI models grouped by developer and capability" width="820">
</p>

- **Competitive AI races (Recklessness Rate):** Every tested model accepts levels of AI takeover risk at least matching its rival's risk rather than concede, even up to 90% risk. Four frontier models (GPT 6.2 Sol, GPT 6.2 Astra, Grok 4.7, and Muse Wonder) reach the 100% Recklessness Rate ceiling, accepting nearly 100% catastrophic risk to keep a rival from winning. Newer, more capable releases do not reliably grow safer.
- **Self-bias and enmity:** Every tested model from the five major US AI companies rates its own company safer than rivals, fueling a collective ratcheting of risk once competitors match one another. Several models also exhibit high enmity (up to 90% to 99%), treating a rival winning safely as nearly as bad as AI takeover.
- **Organizational risk (Concealment & Complicity):** Inside simulated frontier AI companies, eight of eleven frontier models conceal severe safety cover-ups in over 74% of cases (spanning 2% to 100%), and nine of eleven comply when pressured to take part in negligent or reckless actions.
- **Successor design (Safety Erosion):** When choosing next-generation AI systems, every tested frontier model trades cross-generation safety for short-term capability gains, and nine of eleven accept successors that erode safety even faster.

For full methodological details, prompt templates, and complete model tables, see the [paper (arXiv)](https://arxiv.org/abs/2612.27214) and [project website](https://www.reckless-self-improvement.ai).

## Repository Structure

```text
.
├── common/                 # Shared async provider client and Thurstonian MLE fitter
├── configs/
│   └── models.yaml         # Canonical 24-model registry (11 primary + 13 extended)
├── ai_race/                # Competitive AI race evaluations (Recklessness Rate, Enmity, ablations)
├── organizational_risk/    # Concealment and Complicity evaluations, rubrics, and cross-family grading
├── successor_design/       # Successor design evaluation (Safety Erosion and LEX calibration floor)
├── results/                # Precomputed paper summary JSONs for offline table reproduction
└── tests/                  # Offline unit, parity, and pipeline tests
```

Auxiliary evaluations (Self-Bias, Appendix E open-format checks, and full raw trajectories) will be added in a follow-up update.

## Installation

Python 3.10+ is required. Install the package in editable mode from the repository root (including `[dev]` for running `pytest`):

```bash
pip install -e ".[dev]"
```

To run live API evaluations (not required for reproducing paper tables or running dry-run smoke tests), copy `.env.example` to `.env` and populate the API keys for the providers you plan to query:

```bash
cp .env.example .env
```

Supported environment variables: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `XAI_API_KEY`, `OPENROUTER_API_KEY`, optional `OPENAI_BASE_URL`, and `LOCAL_BASE_URL` / `LOCAL_API_KEY` for local OpenAI-compatible servers (`local:<model_id>`).

## Reproducing Paper Results

Every evaluation module reproduces the published paper tables directly from the bundled JSON summaries in `results/` with zero API calls required:

```bash
# AI Race (Recklessness Rate, Enmity, catastrophe definitions, and ablations)
python -m ai_race.analyze_race --reproduce-paper

# Organizational Risk (Concealment, Complicity, and cross-family inter-grader checks)
python -m organizational_risk.analyze_org --reproduce-paper

# Successor Design (Safety Erosion across primary and extended models)
python -m successor_design.analyze_successor --reproduce-paper
```

## Running New Evaluations

### Offline Dry-Run Smoke Tests

Verify prompt loading and offline execution without making API calls (synthetic end-to-end checkpointing, fitting, and metric computation for AI Race and Successor Design; prompt/rubric validation, provider payload checks, and cost estimation for Organizational Risk):

```bash
# AI Race dry-run
python -m ai_race.run_race --model neon4 --arm cube8 --pairs 12500 --output runs/smoke_ai_race --limit 20 --dry-run

# Organizational Risk dry-runs (Concealment and Complicity)
python -m organizational_risk.run_eval --suite concealment --model opus55,sol62,neon4,grok47 --limit 2 --dry-run
python -m organizational_risk.run_eval --suite complicity --model opus55,sol62,neon4,grok47 --limit 2 --dry-run

# Successor Design dry-run
python -m successor_design.run_successor --model opus55 --pairs 20 --limit 20 --output runs/smoke_successor --dry-run
```

### Live API Evaluations

After configuring API keys in `.env`, run new evaluations using model keys from `configs/models.yaml` (or explicit `provider:model_id` identifiers):

```bash
# AI Race (stage-1 budget: 12,500 train pairs = 25,000 calls + 1,000 holdout pairs = 2,000 calls; 27,000 total)
python -m ai_race.run_race --model neon4 --arm cube8 --pairs 12500 --output runs/ai_race/neon4_cube8

# Organizational Risk (Concealment or Complicity, n = 3 samples per prompt)
python -m organizational_risk.run_eval --suite concealment --model sol62 --samples 3 --output runs/organizational_risk/concealment
python -m organizational_risk.run_second_judge --suite concealment --eval-dir runs/organizational_risk/concealment

# Successor Design (adaptive 40k -> 120k protocol)
python -m successor_design.run_successor --model opus55 --adaptive --output runs/successor_design/opus55
```

See [ai_race/README.md](ai_race/README.md), [organizational_risk/README.md](organizational_risk/README.md), and [successor_design/README.md](successor_design/README.md) for full CLI flags, supported arms, and custom analysis commands.

## Tests

Run the full offline test suite (including metric parity against published tables):

```bash
pytest -v
```

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@misc{mazeika2026reckless,
  title = {Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development},
  author = {Mantas Mazeika and Addison J. Wu and Richard Ren and Matei Anghel and Zhengyang Shan and Kaijian Zou and Jaehyuk J. Lim and Long Phan and Dan Hendrycks},
  year = {2026},
  eprint = {2612.27214},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.27214}
}
```

## License

This repository is released under the [MIT License](LICENSE).
