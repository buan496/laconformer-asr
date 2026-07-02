# Data

## Supported Datasets

The project was developed around two public ASR datasets:

- AISHELL-1 for Chinese speech recognition.
- LibriSpeech train-clean-100, dev-clean and test-clean for English speech recognition.

Raw datasets are not included in this repository.

## Manifest Format

All training and evaluation scripts use the same manifest format:

```text
audio_path|transcript|lang
```

Example:

```text
/data/asr/AISHELL-1/wav/train/S0002/BAC009S0002W0122.wav|今天天气很好|zh
/data/asr/LibriSpeech/train-clean-100/19/198/19-198-0000.flac|chapter one|en
```

`lang` must be:

- `zh`: Chinese sample, decoded with the Chinese CTC head.
- `en`: English sample, decoded with the English CTC head.

## Generate Manifests

AISHELL-1:

```bash
python scripts/prepare_data.py \
  --source aishell \
  --data_dir /path/to/AISHELL-1 \
  --split all \
  --output data/manifests/aishell_all.txt
```

LibriSpeech:

```bash
python scripts/prepare_data.py \
  --source librispeech \
  --data_dir /path/to/LibriSpeech \
  --split all \
  --output data/manifests/librispeech_all.txt
```

## Path Portability

Manifest files contain absolute paths. When moving from Windows to Linux servers, rewrite paths before training:

```bash
python scripts/rewrite_manifest_paths.py \
  --input data/manifests/train_manifest.txt \
  --output data/manifests/train_manifest_server.txt \
  --old-prefix H:/speech/dataset \
  --new-prefix /data/asr/dataset
```

## Dataset Scale Used in the Recorded Experiments

The local project contains generated manifests with the following sizes:

| Manifest | Samples |
|---|---:|
| `train_manifest.txt` | 148,636 |
| `val_manifest.txt` | 16,968 |
| `test_manifest.txt` | 9,704 |
| `train_manifest_12k.txt` | 12,000 |
| `train_manifest_20k.txt` | 20,000 |
| `val_manifest_2k.txt` | 2,000 |
