# Meta-LoRA for LLM Personalization

**Learning to Adapt Cross-Domain Preferences via Meta-LoRA for LLM Personalization**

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
python -m pip install -e '.[training,test]'
python -m pytest tests -q
python scripts/smoke_pipeline.py
```

The smoke test uses a randomly initialized tiny Llama model and synthetic inputs. Training and evaluation entry points are documented in the reproducibility guide and through each script's `--help` option.

The code is licensed under [Apache-2.0](code/LICENSE).
