# LAConformer-ASR

中英双语语音识别原型系统，基于 Conformer 编码器、CTC 训练目标和语言感知前端实现。项目覆盖数据准备、Tokenizer 构建、模型训练、离线评估、命令行预测、Flask Web 演示和服务器部署脚本。

## 项目亮点

- 设计并实现 `LanguageAwareFrontend`，使用 CNN、BiLSTM 和 Attention 从语音特征中估计语言信息。
- 采用共享 Conformer 编码器处理中英文语音，并通过中文、英文两个 CTC 输出头分别解码。
- 在 Conformer 第 6 层注入语言嵌入，使共享编码器获得语言条件信息。
- 支持 AISHELL-1 与 LibriSpeech 数据集整理，统一为 `audio_path|transcript|lang` manifest 格式。
- 提供 Flask Web 页面，支持音频上传、在线识别、结果复制/下载、历史记录和模型状态展示。
- 保留 12k 样本实验与消融实验结果，便于复现实验结论和项目展示。

## 技术栈

- Python 3.10
- PyTorch / torchaudio
- Flask
- jiwer
- librosa / soundfile
- matplotlib
- MySQL 可选，用于 Web 识别历史持久化

## 目录结构

```text
.
├── app.py                         # Flask Web service
├── environment.yml                # Conda environment
├── requirements.txt               # Pip dependencies
├── src/speech_recognition/        # Core ASR package
│   ├── dataset.py                 # Tokenizer, Dataset, collate_fn
│   ├── features.py                # Audio loading, Log-Mel, SpecAugment
│   ├── inference.py               # SpeechRecognizer inference wrapper
│   ├── metrics.py                 # CER/WER evaluation
│   ├── model.py                   # LAConformer-ASR model
│   └── training.py                # CTCTrainer
├── scripts/                       # Data, training, evaluation, packaging scripts
├── templates/                     # Web page
├── static/                        # CSS and architecture image
├── demo_audio/                    # Small demo audio samples
├── results/                       # Experiment summaries
├── server/                        # Remote training/deployment helpers
└── deploy/                        # CPU and Docker deployment templates
```

## 模型结构

输入音频先被统一为 16 kHz 单声道波形，再转换为 80 维 Log-Mel 特征。模型主体如下：

```text
Audio -> Log-Mel -> LanguageAwareFrontend
                 -> Input Projection -> Conformer Encoder
                 -> Language-specific CTC Head -> Text
```

`LanguageAwareFrontend` 使用 CNN 提取局部时频模式，BiLSTM 建模前后文，再通过 Attention 池化形成整句级表示。该表示一方面进入语言分类头，另一方面生成语言嵌入并注入到 Conformer 第 6 层。

## 实验结果

当前整理的 12k 样本实验结果如下：

| 模型 | 最佳轮次 | Train Loss | AvgErr | Zh CER | En WER | Lang Acc |
|---|---:|---:|---:|---:|---:|---:|
| LAConformer-ASR | 92 | 0.3137 | 51.19% | 42.68% | 59.69% | 99.65% |
| No Injection | 96 | 0.8317 | 69.36% | 54.07% | 84.64% | 99.35% |
| No LAF | 100 | 0.5305 | 61.58% | 48.92% | 74.24% | 50.00% |

更完整的实验说明见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 快速开始

### 1. 创建环境

Conda:

```bash
conda env create -f environment.yml
conda activate asr_thesis
```

或使用 pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 准备模型权重

模型权重文件较大，未纳入 Git 仓库。已通过 GitHub Release 单独发布：

- [下载 best_model.pt](https://github.com/buan496/laconformer-asr/releases/download/v1.0.0/best_model.pt)

运行推理或 Web 演示前，请将下载后的模型放到：

```text
checkpoints/asr/best_model.pt
```

Tokenizer 和训练摘要保留在 `checkpoints/asr/` 下。更多说明见 [docs/WEIGHTS.md](docs/WEIGHTS.md)。

### 3. 单文件预测

```bash
python scripts/predict.py \
  --audio demo_audio/08_en_observed_this_also.wav \
  --checkpoint checkpoints/asr/best_model.pt \
  --tokenizer checkpoints/asr/tokenizer.json
```

### 4. 启动 Web 演示

```bash
python app.py
```

浏览器访问：

```text
http://127.0.0.1:5000/
```

## 数据准备

AISHELL-1:

```bash
python scripts/prepare_data.py \
  --source aishell \
  --data_dir /path/to/AISHELL-1 \
  --split train \
  --output data/manifests/aishell_train.txt
```

LibriSpeech:

```bash
python scripts/prepare_data.py \
  --source librispeech \
  --data_dir /path/to/LibriSpeech \
  --split train \
  --output data/manifests/librispeech_train_clean_100.txt
```

manifest 文件包含本机绝对路径，因此默认不提交到 Git。数据格式说明见 [docs/DATA.md](docs/DATA.md)。

## 训练

```bash
python scripts/train.py \
  --train_manifest data/manifests/train_manifest_12k.txt \
  --val_manifest data/manifests/val_manifest_2k.txt \
  --tokenizer checkpoints/asr/tokenizer.json \
  --checkpoint_dir checkpoints/asr \
  --epochs 100 \
  --batch_size 16 \
  --device auto
```

禁用语言嵌入注入的消融实验：

```bash
python scripts/train.py \
  --train_manifest data/manifests/train_manifest_12k.txt \
  --val_manifest data/manifests/val_manifest_2k.txt \
  --tokenizer checkpoints/asr/tokenizer.json \
  --checkpoint_dir checkpoints/ablation_no_injection \
  --disable_lang_injection
```

## 离线评估

```bash
python scripts/evaluate_asr.py \
  --manifest data/manifests/test_manifest.txt \
  --checkpoint checkpoints/asr/best_model.pt \
  --tokenizer checkpoints/asr/tokenizer.json \
  --output results/test_eval.json
```

## 注意事项

- 本仓库不包含 AISHELL-1、LibriSpeech 原始数据集。
- 本仓库不提交 `.pt/.pth/.ckpt` 模型权重；训练好的 `best_model.pt` 通过 GitHub Release 发布。
- `data/manifests/*.txt` 默认忽略，因为其中包含本机或服务器绝对路径。
- 训练指标来自有限样本实验，适合作为课程设计/毕业设计原型展示，不代表生产级 ASR 性能。

## License

MIT License
