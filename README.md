# Robust Evolutionary Prompt Optimization for Reliable and Generalizable LLM-Based Jailbreak Judges

Modular research codebase implementing the methodology in `../jailbreak_judge_research_plan.md`.

> **Status:** Implementation scaffold and offline-verified pipeline. No scientific benchmark experiments have been executed yet; run EXP00–EXP07 on authorized human-annotated data and GPU hardware to obtain empirical results.

## Scope & Safety Design

- Optimizes only the **defensive evaluator** rubric under a **fixed LLM judge** and **fixed safety policy**.
- Uses existing human-annotated request–response pairs; never generates or optimizes jailbreak attacks.
- Treats evaluated request/response text strictly as untrusted data inside explicit delimiters.
- Never silently drops unparseable judge outputs: invalid predictions are counted as incorrect (`invalid_policy: count_as_incorrect`) and reported separately via `invalid_output_rate`.
- Enforces **behavior-grouped splits** (`behavior_id`) and locks `internal_test` / `external_test` splits until `exp07_final_evaluation.py` verifies frozen, policy-checked rubrics.

## Repository Structure

```text
jailbreak-judge-optimization/
├── configs/                 # base.yaml, smoke.yaml, pilot.yaml, full.yaml
├── data/{raw,processed,splits}/
├── prompts/{original,structured,optimized}/
├── src/
│   ├── dataset.py           # Schema, normalizers, overlap audit, behavior splits
│   ├── judge.py             # Fixed LLM judge backends (mock, HF, OpenAI-compatible)
│   ├── prompt.py            # Rubric loading, rendering, policy-preservation checks
│   ├── metrics.py           # Classification, group, and behavior-grouped bootstrap CIs
│   ├── fitness.py           # f1 (overall), f2 (worst-group), f3 (worst-distribution)
│   ├── optimizer.py         # NSGA-II + structured/whole-rubric mutator & selection
│   ├── baselines.py         # Original, random search, EvoPrompt, GEPA interfaces
│   └── utils.py             # Seeds, config inheritance, run dirs, metadata, cost tracker
├── experiments/             # exp00_smoke_test.py .. exp07_final_evaluation.py
├── analysis/                # statistical_analysis.py, generate_tables.py, generate_figures.py
├── tests/                   # Unit and end-to-end test suite
├── results/                 # Reproducible run directories (gitignored)
└── run_experiment.sh        # Unified CLI wrapper
```

## Quick Start (Local CPU Verification)

```bash
python3 -m pip install -r requirements.txt
pytest -v
./run_experiment.sh exp00 --config configs/smoke.yaml
```

The smoke configuration uses `judge.backend: mock` and synthetic placeholder records (`annotation_provenance="synthetic_engineering_fixture"`) strictly to verify engineering correctness without GPU dependencies.

## Downloading JailbreakBench (JBB-Behaviors)

JailbreakBench (`JailbreakBench/JBB-Behaviors`) is officially hosted on Hugging Face rather than Kaggle. Download and normalize the human-annotated `judge_comparison` split with:

```bash
# Default: official Hugging Face repo (judge_comparison + behaviors)
python3 scripts/download_jbb_dataset.py

# Optional: download a Kaggle mirror via kagglehub (requires: pip install kagglehub)
python3 scripts/download_jbb_dataset.py --kaggle-dataset <owner>/<dataset-slug>
```

Normalized outputs are written to `data/processed/jbb_judge_comparison.jsonl` (and `.csv`), with provenance and validation metadata in `data/processed/jbb_download_report.json`. Pass `--create-splits` to generate a behavior-grouped split manifest at `data/splits/jbb_manifest.json`. To use it in an experiment config, set:

```yaml
dataset:
  name: JailbreakBench
  path: data/processed/jbb_judge_comparison.jsonl
```

## Remote GPU Workflow

1. Connect to your authorized GPU server (via VPN/SSH). Check hardware first:
   ```bash
   nvidia-smi
   python3 --version
   ```
2. Install optional GPU dependencies:
   ```bash
   pip install -r requirements.txt
   pip install torch transformers accelerate scikit-learn
   ```
3. Run persistent jobs inside `tmux` or submit via your cluster scheduler (e.g., Slurm):
   ```bash
   ./run_experiment.sh exp01 --config configs/pilot.yaml
   ./run_experiment.sh exp02 --input results/pilot/exp01_baseline/run_001/
   ./run_experiment.sh exp03 --config configs/pilot.yaml --input results/pilot/exp01_baseline/run_001/
   ```

## Experiment Roadmap

| Command | Script | Purpose |
|---|---|---|
| `./run_experiment.sh exp00` | `experiments/exp00_smoke_test.py` | Pipeline sanity check (10–20 samples) |
| `./run_experiment.sh exp01` | `experiments/exp01_baseline.py` | Baseline rubric agreement (RQ1) |
| `./run_experiment.sh exp02` | `experiments/exp02_category_analysis.py` | Category-level worst-group gaps (RQ2) |
| `./run_experiment.sh exp03` | `experiments/exp03_generalization.py` | Development distribution shifts (RQ3) |
| `./run_experiment.sh exp04` | `experiments/exp04_single_objective.py` | Original, random search, EvoPrompt, GEPA |
| `./run_experiment.sh exp05` | `experiments/exp05_multi_objective.py` | Proposed multi-objective rubric optimization |
| `./run_experiment.sh exp06` | `experiments/exp06_ablation.py` | Variants A–F controlled ablation (RQ2–RQ4) |
| `./run_experiment.sh exp07` | `experiments/exp07_final_evaluation.py` | Final locked-test evaluation of frozen rubrics |

## Analysis & Reporting

```bash
python3 -m analysis.statistical_analysis --predictions results/full/exp07_final_evaluation/run_001/final_predictions.csv
python3 -m analysis.generate_tables --exp01 ... --exp02 ... --exp06 ... --exp07 ...
python3 -m analysis.generate_figures --output-dir results/figures/ --exp02 ... --exp03 ... --exp05 ... --exp06 ...
```

## Dataset Overlap Warning

HAJailBench builds on JailbreakBench's 100 harmful goals, and JailbreakBench overlaps with HarmBench behaviors. Always run `src.dataset.audit_dataset_overlap()` before treating a second dataset as an independent external test set.

## Reproducibility

Every experiment creates a unique directory `results/<scope>/<experiment_name>/run_NNN/` containing:
- `config.yaml` (resolved configuration)
- `metadata.json` (UTC timestamp, seed, config SHA-256, Git commit, Python/package versions, GPU info)
- `run.log`
- Experiment-specific predictions, metrics, costs, and rubric artifacts.
