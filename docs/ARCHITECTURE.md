# Architecture

## End-to-end Pipeline

```text
Audio file
  -> load_audio()
  -> 16 kHz mono waveform
  -> LogMelExtractor
  -> (time, 80) Log-Mel features
  -> LanguageAwareFrontend
  -> ConformerASR encoder
  -> Chinese or English CTC head
  -> Tokenizer.decode()
  -> transcript
```

## Core Modules

| File | Responsibility |
|---|---|
| `features.py` | Audio loading, resampling, Log-Mel extraction, SpecAugment |
| `dataset.py` | Manifest parsing, Tokenizer, Dataset, batch padding |
| `model.py` | LanguageAwareFrontend, Conformer blocks, CTC heads |
| `training.py` | CTC loss, language auxiliary loss, checkpointing |
| `inference.py` | Shared inference wrapper for CLI and Flask |
| `metrics.py` | Chinese CER, English WER, aggregate report |

## LanguageAwareFrontend

The language-aware frontend is the main model extension in this project. It has three stages:

1. CNN extracts local time-frequency patterns.
2. BiLSTM models bidirectional temporal context.
3. Attention pooling produces an utterance-level representation.

The representation is used for language classification and for generating a language embedding. During training, ground-truth language IDs are used for stable CTC-head routing. During inference, the predicted language ID is used.

## Language Injection

The language embedding is projected and added to hidden states at Conformer layer 6:

```text
hidden = hidden + lang_inject(lang_emb).unsqueeze(1)
```

This keeps a shared acoustic encoder while giving middle encoder layers explicit language-condition information.
