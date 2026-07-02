# 模型权重

GitHub 普通 Git 仓库不适合直接提交大模型文件。本项目训练得到的 `best_model.pt` 约 240 MB，因此没有放进 Git 历史，而是作为 GitHub Release 附件发布。

## 下载地址

- [best_model.pt](https://github.com/buan496/laconformer-asr/releases/download/v1.0.0/best_model.pt)

## 本地放置位置

下载后请放到以下路径：

```text
checkpoints/asr/best_model.pt
```

推荐的本地目录结构：

```text
checkpoints/asr/
├── best_model.pt
├── tokenizer.json
├── train_summary.json
└── training_history.json
```

其中：

- `best_model.pt`：模型权重，来自 GitHub Release，不进入 Git 仓库。
- `tokenizer.json`：中英文 CTC 词表，已保留在仓库中。
- `train_summary.json`：训练摘要，已保留在仓库中。
- `training_history.json`：逐轮训练历史，已保留在仓库中。

## 环境变量覆盖

Flask 服务默认读取 `checkpoints/asr/best_model.pt` 和 `checkpoints/asr/tokenizer.json`。如果模型文件放在其他位置，可以通过环境变量覆盖：

```bash
ASR_CHECKPOINT=/path/to/best_model.pt
ASR_TOKENIZER=/path/to/tokenizer.json
python app.py
```

## 没有权重时能做什么

没有 `best_model.pt` 时，仍然可以查看源码、生成 manifest、重新训练模型、阅读实验摘要和部署脚本；但命令行预测和 Web 在线识别需要先下载或训练得到模型权重。
