# Manifest Files

Training and evaluation manifests are generated locally and are not committed,
because they contain machine-specific absolute audio paths.

Expected line format:

```text
audio_path|transcript|lang
```

`lang` must be one of:

- `zh`: Chinese sample, evaluated by CER.
- `en`: English sample, evaluated by WER.

Generate manifests from AISHELL-1 or LibriSpeech with:

```bash
python scripts/prepare_data.py --source aishell --data_dir /path/to/aishell --split train --output data/manifests/aishell_train.txt
python scripts/prepare_data.py --source librispeech --data_dir /path/to/LibriSpeech --split train --output data/manifests/librispeech_train_clean_100.txt
```
