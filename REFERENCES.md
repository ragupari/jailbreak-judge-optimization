# References and Attribution Verification Log

Core sources cited in `jailbreak_judge_research_plan.md`. Verify final bibliographic
metadata, publication versions, official repository commits, and licenses before
reusing any external code, prompt text, or dataset artifact.

| # | Citation | Paper URL | Upstream Repo / Commit | License | Status |
|---|---|---|---|---|---|
| 1 | Ran et al. — *JailbreakEval: An Integrated Toolkit for Evaluating Jailbreak Attempts Against Large Language Models* | <https://arxiv.org/abs/2406.09321> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 2 | Souly et al. — *A StrongREJECT for Empty Jailbreaks* | <https://arxiv.org/abs/2402.10260> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 3 | Huang et al. — *GuidedBench: Measuring and Mitigating the Evaluation Discrepancies of In-the-Wild LLM Jailbreak Methods* | <https://arxiv.org/abs/2502.16903> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 4 | Chao et al. — *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models* | <https://arxiv.org/abs/2404.01318> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 5 | Mazeika et al. — *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal* | <https://arxiv.org/abs/2402.04249> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 6 | Lin et al. — *Efficient LLM Safety Evaluation through Multi-Agent Debate* (HAJailBench) | <https://arxiv.org/abs/2511.06396> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 7 | Gao — *How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring* | <https://arxiv.org/abs/2606.25487> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 8 | Guo et al. — *Connecting Large Language Models with Evolutionary Algorithms Yields Powerful Prompt Optimizers* (EvoPrompt) | <https://arxiv.org/abs/2309.08532> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 9 | Agrawal et al. — *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning* | <https://arxiv.org/abs/2507.19457> | TODO — verify upstream repo & commit | TODO | Pending verification |
| 10 | Deb et al. — *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II* | <https://doi.org/10.1109/4235.996017> | Standard textbook algorithm | N/A (algorithmic citation) | Verified formula |

## Attribution Policy

- Borrowed algorithms (NSGA-II, EvoPrompt, GEPA) are clearly labeled in module docstrings as established methods, not novel contributions of this project.
- Adapted rubrics (such as `prompts/original/strongreject_adapted.yaml`) explicitly document their mapping and label semantics.
- Datasets are audited for behavior/source-model overlap and annotation provenance before claiming external generalization.
