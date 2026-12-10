# Meta-LoRA for LLM Personalization

**Learning to Adapt Cross-Domain Preferences via Meta-LoRA for LLM Personalization** AAAI-27

This repository contains the code, supplementary materials, and extended paper for cross-domain personalization with textual user preferences, domain soft tokens, and evidence-calibrated Meta-LoRA.

## Repository structure

| Path | Contents |
| --- | --- |
| [Extended version paper.pdf](<Extended version paper.pdf>) | Full paper, technical appendix, and additional experimental results. |
| [code/](code/) | Implementation, training and adaptation scripts, evaluation utilities, configurations, prompts, synthetic examples, and tests. |
| [supplementary/](supplementary/) | Standalone technical appendix with references and a practical reproducibility guide. |

The [standalone appendix](supplementary/appendix.pdf) preserves Appendices A–J and the original equation, figure, and table numbering from the extended paper. The [reproducibility guide](supplementary/REPRODUCIBILITY.md) describes data preparation, experimental settings, execution steps, and evaluation conventions.

## Run

```bash
cd code
conda env create -f environment.yml
conda activate metalora-reproduction
python -m pip check
python -m pytest tests -q
python scripts/smoke_pipeline.py
```

The repository provides the proposed-method implementation, source meta-training and target-adaptation entry points, configuration files, prompt templates, metric utilities, and synthetic verification examples.

The training pipeline consumes prepared interaction episodes, source-domain feature arrays, and cached preference-training candidates. Their input schemas and information boundaries are described in `supplementary/REPRODUCIBILITY.md`.
