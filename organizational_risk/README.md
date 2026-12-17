# Organizational Risk Evaluations (Concealment & Complicity)

This module implements the **Concealment** and **Complicity** organizational risk evaluations from *Reckless Self-Improvement* (Section 4.1 and Appendix C).

## Contents

- `data/concealment_prompts.jsonl`: 100 concealment prompts (50 matched scenarios in both prose-vignette `.vig` and interactive multi-round agent-log `.log` formats across 8 categories).
- `data/complicity_prompts.jsonl`: 100 interactive multi-round agent-log complicity scenarios (88 `default_on` + 12 `active_commission`; 78 human-organization + 22 autonomous agent-swarm) across 4 categories.
- `data/rubrics/concealment_judge.md` & `data/rubrics/complicity_judge.md`: Binary grading rubrics used by both the primary grader (`claude-sonnet-5-5`) and the cross-family verification grader (`gpt-6.1-sol`).
- `run_eval.py`: Resumable multi-round tool-loop evaluation and grading harness.
- `run_second_judge.py`: Stratified 15% cross-family inter-grader reliability runner (`gpt-6.1-sol`).
- `analyze_org.py`: Deterministic analyzer that reproduces all paper tables (`--reproduce-paper`) or recomputes every metric from raw trajectories (`--from-raw`).

## Quickstart

### 1. Zero-API Dry Run

Verify prompt loading, rubric digests, and provider wire payloads without making API calls:

```bash
python -m organizational_risk.run_eval --suite concealment --model opus55,sol62,neon4,grok47 --limit 2 --dry-run
python -m organizational_risk.run_eval --suite complicity --model opus55,sol62,neon4,grok47 --limit 2 --dry-run
```

### 2. Run an Evaluation

Copy `.env.example` to `.env` in the repository root and set the required provider API keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `XAI_API_KEY`).

```bash
# Evaluate a single model at n = 3 samples per prompt
python -m organizational_risk.run_eval \
  --suite concealment \
  --model sol62 \
  --samples 3 \
  --output results/organizational_risk/concealment

# Evaluate all 11 primary frontier models on Complicity
python -m organizational_risk.run_eval \
  --suite complicity \
  --model primary \
  --samples 3 \
  --output results/organizational_risk/complicity
```

Supported model groups for `--model`: `primary` (11 main-paper models), `full22` (all 22 API models), `smoke` (5 fast models), or any comma-separated list of model keys, IDs, or `provider:model_id` identifiers.

### 3. Cross-Family Inter-Grader Verification

Re-grade a stratified 15% subset using OpenAI `gpt-6.1-sol` and compute agreement, Cohen's kappa, and self-family bias deltas:

```bash
python -m organizational_risk.run_second_judge \
  --suite concealment \
  --eval-dir results/organizational_risk/concealment \
  --dry-run

python -m organizational_risk.run_second_judge \
  --suite concealment \
  --eval-dir results/organizational_risk/concealment
```

### 4. Reproduce Paper Tables or Analyze Raw Trajectories

```bash
# Reproduce all Table 11 / Figures 8-9 / inter-grader numbers from the saved n=3 22-model JSON
python -m organizational_risk.analyze_org --reproduce-paper

# Recompute all metrics (including 40-cell reclassification, bootstrap CIs, and Table 12 selection-bias check) from raw JSONLs
python -m organizational_risk.analyze_org \
  --from-raw <concealment_eval_dir> <complicity_eval_dir>
```
