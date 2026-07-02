# Experiments

## Metrics

- Chinese recognition is evaluated with character error rate (CER).
- English recognition is evaluated with word error rate (WER).
- `AvgErr` is the arithmetic average of available language error metrics.
- `LangAcc` is the language identification accuracy from `LanguageAwareFrontend`.

## Main 12k Experiment

| Model | Best Epoch | Train Loss | AvgErr | Zh CER | En WER | LangAcc |
|---|---:|---:|---:|---:|---:|---:|
| LAConformer-ASR | 92 | 0.3137 | 51.19% | 42.68% | 59.69% | 99.65% |

The final checkpoint summary in `checkpoints/asr/train_summary.json` records epoch 100:

| Epoch | Train Loss | AvgErr | Zh CER | En WER | LangAcc |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.2953 | 51.44% | 43.82% | 59.06% | 99.65% |

## Ablation Study

| Case | Best Epoch | Train Loss | AvgErr | Zh CER | En WER | LangAcc | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `full` | 92 | 0.3137 | 51.19% | 42.68% | 59.69% | 99.65% | LAF + layer-6 injection |
| `no_injection` | 96 | 0.8317 | 69.36% | 54.07% | 84.64% | 99.35% | LAF retained, language embedding injection disabled |
| `no_laf` | 100 | 0.5305 | 61.58% | 48.92% | 74.24% | 50.00% | LAF and language auxiliary loss disabled |
| `inject_3` | 42 | 4.4626 | 97.16% | 96.72% | 97.61% | 99.60% | Early injection did not converge effectively |
| `inject_9` | 98 | 0.4374 | 56.88% | 45.80% | 67.96% | 99.30% | Injection moved to layer 9 |
| `inject_11` | 100 | 0.4688 | 56.80% | 43.99% | 69.61% | 99.75% | Injection moved to layer 11 |

## Interpretation

The complete LAConformer-ASR model achieves the lowest average error in the recorded 12k setting. Removing language embedding injection significantly increases the average error, which suggests that explicit language conditioning helps the shared Conformer encoder. Removing the whole language-aware frontend also weakens performance and collapses language accuracy to chance level.

Among injection positions, layer 6 performs best in the recorded experiments. Layer 3 is too early and disrupts low-level acoustic representation learning. Layers 9 and 11 still converge, but they are weaker than layer 6, likely because the language condition arrives too late to affect enough encoder layers.
