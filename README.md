# Speech Enhancement Research

**Signal processing · Deep learning · Model evaluation · Reproducible experiments**

2026 Signals and Systems course challenges at Yonsei University (MIRAE Campus). This team-project portfolio brings together four distinct approaches to speech enhancement, with the original code and submission repositories preserved.

The goal was to improve noisy speech while maintaining the required WAV output format and evaluating model quality. The work progressed from a classical DSP approach and a supervised PyTorch baseline to fine-tuned time-frequency models.

## Results at a glance

![Reported PESQ-WB comparison across four documented approaches](docs/validation_pesq_comparison.svg)

| Approach | Method | Reported validation PESQ-WB | Implementation & evidence |
| --- | --- | ---: | --- |
| MaskCNN baseline | Supervised time-frequency masking | 1.6961 | [Baseline and experiment documentation](EXPERIMENT_HISTORY.md) |
| Classical DSP | Signal processing, noise estimation and spectral filtering | 2.8488 | [DSP repository](https://github.com/Siyul-sta/Speech-Noise-Reduction) |
| MP-SENet | Fine-tuned magnitude and phase estimation | 3.2325 | [MP-SENet submission](https://github.com/Siyul-sta/Speech-Enhancement-DL-2026-Submission) |
| TF-Locoformer | Fine-tuned time-frequency Transformer | 3.4010 | [TF-Locoformer submission](https://github.com/Siyul-sta/Speech-Enhancement-TF-Locoformer-2026) |

**Evaluation scope:** Each repository documents 164 validation files or pairs. Values are rounded to four decimal places and transcribed from the corresponding repository README. They represent separate challenge/experiment snapshots with potentially different protocols, not a controlled head-to-head benchmark. They are not hidden-test scores. The MP-SENet and TF-Locoformer submission records were not independently remeasured during the portfolio consolidation.

## Final-report extension: hybrid V6 candidate (December 2026)

The team also documented a hybrid TF-Locoformer + MP-SENet candidate using magnitude/phase-decoupled fusion and perceptual contrast stretching (PCS). The final course report (December 14, 2026) and packaged V6 README record:

| Evaluation | Reported PESQ-WB |
| --- | ---: |
| Validation (164 pairs) | 3.4648 |
| Unseen DEMAND noise | 3.2444 |
| Unseen ESC-50 noise | 3.2175 |

An earlier optimized ensemble recorded validation PESQ-WB 3.473848. The V6 candidate traded a small decrease in validation score for a selection process that considered external-noise evaluation. These are recorded internal experiments with potentially different protocols, not official hidden-test results; none was independently remeasured for this portfolio. The V6 team package, model weights and external noise datasets are not redistributed here because their distribution rights have not been verified.

## Research and engineering workflow

1. Analyze noisy speech and time-frequency representations.
2. Implement and evaluate classical DSP and a MaskCNN baseline.
3. Explore pretrained neural speech-enhancement architectures with fine-tuning and dynamic noise mixing.
4. Validate WAV inference, checkpoint loading, and output-format preservation.
5. Record experiment configurations, metrics, limitations, and reproducibility instructions.

## Implementation map

The original repositories remain the source of truth for code, checkpoints, setup, and submission details.

| Repository | Contents |
| --- | --- |
| [Speech-Noise-Reduction](https://github.com/Siyul-sta/Speech-Noise-Reduction) | Classical DSP inference, final configuration, evaluation reports and tests |
| [Speech-Enhancement-DL-2026](https://github.com/Siyul-sta/Speech-Enhancement-DL-2026) (this repository) | MaskCNN baseline, training notebook, inference, evaluation history and experimental automation |
| [Speech-Enhancement-DL-2026-Submission](https://github.com/Siyul-sta/Speech-Enhancement-DL-2026-Submission) | MP-SENet inference, checkpoint, recorded validation and smoke test |
| [Speech-Enhancement-TF-Locoformer-2026](https://github.com/Siyul-sta/Speech-Enhancement-TF-Locoformer-2026) | TF-Locoformer inference, checkpoint, recorded validation and original project attribution |

## Reproduce the MaskCNN baseline

From the root of this repository (Python 3, compatible PyTorch environment):

```bash
python -m venv .venv
# Activate the environment for your OS.
python -m pip install -r requirements.txt
python src/inference.py --input input --output output --checkpoint checkpoints/best_mask_cnn.pt
```

Place authorized noisy WAV inputs in `input/`. Use the model-specific instructions in each linked submission repository for DSP, MP-SENet, and TF-Locoformer. They have different dependencies and entry points.

- [Full original project README and historical experiment log (Korean)](EXPERIMENT_HISTORY.md)
- [Baseline validation summary](results/validation_summary.csv)
- [Baseline training summary](results/training_summary.json)

## Skills reflected in this work

Python, PyTorch, numerical signal processing, STFT/ISTFT, time-frequency modeling, model evaluation, checkpoint management, experimental tooling, reproducibility and technical documentation.

## Attribution and limitations

This is a course-based team project, not a claim of sole authorship of the upstream architectures. MP-SENet and TF-Locoformer use upstream research implementations and pretrained weights; their respective repositories contain attribution, licensing information and scope. No course audio dataset is redistributed in this consolidated overview. Work-in-progress experiment tooling is not evidence of completed training.

한국어 상세 실행 방법 및 기존 실험 기록은 [원본 문서](EXPERIMENT_HISTORY.md)를 확인해 주세요.

[Back to GitHub portfolio](https://github.com/Siyul-sta)
