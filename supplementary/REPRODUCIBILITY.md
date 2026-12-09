# Reproducibility Guide

The [extended paper](<../Extended version paper.pdf>) describes the method and experiments. The [standalone appendix](appendix.pdf) includes Appendices A–J followed by the paper's references, with the original equation, figure, and table numbering.

## Setup and local verification

Use Python 3.10 or later in a virtual environment. From the repository root:

```bash
cd code
python -m pip install -e '.[training,test]'
python -m pytest tests -q
python scripts/smoke_pipeline.py
```

The tests cover adaptation, domain representations, conditioning, preference training, data splits, and metrics. The smoke test exercises source training, checkpoint loading, zero-shot and few-shot generation, and preference caching with a randomly initialized tiny Llama model and synthetic inputs. Benchmark experiments use the datasets and pretrained models specified below.

## Data and information boundaries

Obtain HiCUPID and LaMP-QA from their official releases under their respective terms. The repository provides synthetic examples in [code/examples/](../code/examples/). A normalized interaction has five fields: `interaction_id`, `user_id`, `domain`, `query`, and `response`.

The source/target partition is specified in [domain_splits.yaml](../code/configs/domain_splits.yaml):

| Benchmark | Source domains | Target domains |
| --- | --- | --- |
| HiCUPID | Major, Self-improvement, Social Media, Family, Forms of Living, Technology, Environment, Electronics, Religion, Art | Politics, Music, Finance, Beauty, Food |
| LaMP-QA | Public training domains excluding the five target domains | Parenting, Interpersonal, Politics, Law, Philosophy |

`scripts/prepare_data.py` normalizes an input JSONL file and writes source records, target records, and a split manifest. The episode utilities in `src/crossdomain_personalization/data/splits.py` reserve evaluation queries before drawing nested support sets. Reuse the same support and query IDs across compared methods.

Source validation determines hyperparameters and checkpoint selection. Textual preference prompts use permitted pre-target source-domain history. Domain conditioning uses the target description and, for positive support sizes, support inputs. Support responses supervise adaptation and its entropy/Fisher statistics. Test responses remain reserved for evaluation. At zero shot, the source-trained initialization is used without a target update. An unseen user receives a neutral preference prompt.

## Configuration and execution

[final.yaml](../code/configs/final.yaml) records the model identifiers, optimization settings, domain components, and evaluation seeds. The default backbone is `meta-llama/Meta-Llama-3-8B-Instruct`, with `Qwen/Qwen3-8B` for the cross-model setting. LoRA uses rank 16, scaling 32, dropout 0.05, and the `q_proj` and `v_proj` modules. Source adaptation uses five inner steps at learning rate 0.0001, and target adaptation uses five steps at learning rate 0.005. The outer learning rate is 0.00005. Evaluation seeds are 42–51.

The [search configuration](../code/configs/grid_search.yaml) defines source-validation candidates. [Baseline configurations](../code/configs/baselines/) record method-specific settings.

Run the following stages from `code/`. Each script exposes its required arguments through `python scripts/SCRIPT.py --help`.

| Stage | Entry point | Inputs and outputs |
| --- | --- | --- |
| Normalize data | `scripts/prepare_data.py` | Interaction JSONL and benchmark name → source/target JSONL and split manifest. |
| Train preference summarizer | `scripts/train_summarizer.py` | Source candidate batches with rewards and cached token log-probabilities → summarizer checkpoint. |
| Prepare domain bank | `scripts/build_domain_bank.py` | Source-only feature NPZ → validated source feature artifact. |
| Cache user preferences | `scripts/cache_preferences.py` | Summarizer, source feature artifact, and episodes with ordered source history → episodes with preference prompts. |
| Train Meta-LoRA | `scripts/train_meta.py` | Configuration, source features, and disjoint source training/validation episodes → checkpoint. |
| Adapt and generate | `scripts/adapt_target.py` | Checkpoint and target episode JSONL → generated responses. |
| Aggregate evaluation | `scripts/evaluate.py` | Method-blinded evaluator-output JSONL → WR, CCS, and sample count. |

The source feature NPZ contains `domain_names`, `anchors`, `semantic`, `pragmatics`, `structure`, and `reliability`. Training episodes provide `user_id`, `domain`, `preference_prompt`, `description_embedding`, `support_input_embeddings`, and disjoint `support` and `query` interaction lists. Model and dataset files are obtained separately from their public releases.

## Evaluation conventions

Use matched backbones, decoding, support sets, and evaluation queries within each comparison. The [prompt templates](../code/prompts/) specify preference summarization and method-blinded evaluation. Resolve randomized response order before mapping judgments to the evaluated method's outcomes.

- **WR:** `100 × mean(outcome)`, with win = 1, tie = 0.5, and loss = 0.
- **CCS:** the mean of `0.3 × utility + 0.3 × honesty + 0.4 × personal_fit`, with each dimension on the 0–2 scale.
- **PG:** the mean cosine-similarity margin of a generated response toward its personalized reference relative to a generic alternative.
- **Cross-domain degradation:** source-domain WR minus the equally weighted mean of target-domain WR values.

`scripts/evaluate.py` aggregates completed judgments. PG and degradation utilities are in `src/crossdomain_personalization/evaluation/metrics.py`, and paired statistics are in `evaluation/statistics.py`. Report run means and standard deviations separately from per-item variation. Express absolute WR differences in percentage points.

The appendix contains the experimental results, including additional comparisons, human evaluation, sensitivity analyses, efficiency, topology, attention, and domain shift. Implementation files and configurations are linked above for reproducing the corresponding processing stages.
