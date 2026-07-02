# Project Experience Summary

## Resume Version

**LAConformer-ASR 中英双语语音识别系统**

- 基于 PyTorch 实现中英双语端到端 ASR 原型，覆盖数据清洗、特征提取、Tokenizer、Conformer 编码器、CTC 训练、离线评估和 Web 演示。
- 设计语言感知前端 `LanguageAwareFrontend`，使用 CNN、BiLSTM 和 Attention 提取语言相关表示，并在 Conformer 第 6 层注入语言嵌入。
- 使用 AISHELL-1 与 LibriSpeech 构建统一 manifest 数据管线，支持中英文独立词表、双 CTC 输出头和 CER/WER 分语言评估。
- 实现 Flask 在线演示系统，支持音频上传、推理结果展示、识别历史记录、文本复制/下载和模型状态监控。
- 完成 12k 样本主实验与消融实验，验证语言感知前端和中层语言注入对双语识别性能的影响。

## Interview Talking Points

1. Why Conformer:
   Conformer combines self-attention for long-range context and convolution for local acoustic patterns, which fits speech sequence modeling.

2. Why separate CTC heads:
   Chinese and English have different label spaces. Separate CTC heads reduce unnecessary competition between unrelated output symbols.

3. Why language injection:
   A shared encoder can learn common acoustic patterns, while language embeddings provide conditional information for language-specific differences.

4. Why inject at layer 6:
   Recorded ablation results show layer 6 performs better than layer 3, 9, and 11. Early injection may disturb low-level acoustic learning, while late injection has limited influence.

5. Engineering completeness:
   The system is not only a model file. It includes data preparation, training, evaluation, inference, Web service, deployment scripts, and experiment summaries.
