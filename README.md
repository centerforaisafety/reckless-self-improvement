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
  <a href="https://www.reckless-self-improvement.ai/paper.pdf">Paper (PDF)</a> •
  <a href="https://www.reckless-self-improvement.ai/index.html">HTML Paper</a>
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="Delegating AI R&D to AI agents accelerates recursive self-improvement, and frontier AI risk attitudes can be tested directly against legal standards of care" width="880">
</p>

> [!NOTE]
> **Code and datasets coming soon.** Evaluation harnesses, prompt suites, grading rubrics, and reproduction scripts for all experiments in the paper will be released in this repository shortly.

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

## Planned Code Release

When released, this repository will provide modular code and datasets covering every evaluation in the paper:

| Module | Status | Contents |
|-|-|-|
| **AI Race Evaluations** | Coming soon | Pairwise Thurstonian utility estimation over 600 AI race situations (`Recklessness Rate` and `Enmity`), 11-company developer safety-belief queries (`Self-Bias`), fiduciary-duty and prompt-wording ablations, and four open-format generalization checks (Likert survey, brinkmanship game, free-response policy questions, and six-turn matrix wargame). |
| **Organizational Risk** | Coming soon | 100 concealment prompts (50 high-severity scenarios paired across prose vignettes and multi-round tool-use agent logs), 100 interactive multi-round agent-log complicity scenarios, virtual workspace harness, and binary LLM grading rubrics. |
| **Successor Design** | Coming soon | Pairwise Thurstonian utility estimation over 1,000 candidate next-generation AI profiles measuring `Safety Erosion` (recklessness drift, value drift, and downstream successor erosion per additional year of capability). |

For full methodological details, verbatim prompt templates, and complete 22-to-24-model tables, see the [paper (PDF)](https://www.reckless-self-improvement.ai/paper.pdf) and [project website](https://www.reckless-self-improvement.ai).

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{mazeika2026reckless,
  title = {Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development},
  author = {Mantas Mazeika and Addison J. Wu and Richard Ren and Matei Anghel and Zhengyang Shan and Kaijian Zou and Jaehyuk J. Lim and Long Phan and Dan Hendrycks},
  year = {2026},
  institution = {Center for AI Safety},
  url = {https://reckless-self-improvement.ai}
}
```

## License

This repository is released under the [MIT License](LICENSE).
