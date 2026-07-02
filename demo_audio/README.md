# Demo Audio for Web Screenshots

这些音频用于系统页面截图和答辩演示，均已使用当前检查点 `checkpoints/asr/best_model.pt` 验证。中文样本来自 AISHELL-1，英文样本来自 LibriSpeech，文件都整理为可直接上传的 WAV 格式。

## 中文样本

| 文件 | 预期显示文本 | 语言 | 置信度 | 时长 |
|---|---|---|---:|---:|
| `01_real_estate_ecommerce.wav` | 这并不是房产电商希望看到的 | 中文 | 0.9973 | 3.62s |
| `02_charging_standard.wav` | 我们会全力配合这个充电国标 | 中文 | 0.9914 | 3.16s |
| `03_movie_release.wav` | 影片将在二零一六年二月正式开拍 | 中文 | 0.9979 | 4.66s |
| `04_natural_short_sentence.wav` | 今天可能还是太着急了点 | 中文 | 0.9984 | 3.71s |
| `05_news_real_estate_analysis.wav` | 中原地产首席分析师向中新网房产频道表示 | 中文 | 0.9987 | 6.50s |
| `06_winter_olympics.wav` | 届时二零二二冬奥会中国团运动员大多数将出自该校 | 中文 | 0.9976 | 7.21s |

## 英文样本

| 文件 | 预期显示文本 | 语言 | 置信度 | 时长 |
|---|---|---|---:|---:|
| `07_en_seventh_chapter.wav` | the seventh chapter | English | 1.0000 | 1.90s |
| `08_en_observed_this_also.wav` | i observed this also | English | 1.0000 | 1.74s |
| `09_en_return_tomorrow.wav` | i will return to morrow | English | 1.0000 | 2.08s |
| `10_en_rejoicings_over.wav` | when the rejoicings were over | English | 1.0000 | 1.98s |
| `11_en_same_instant_prisoner.wav` | at the same instant the prisoner | English | 1.0000 | 2.08s |
| `12_en_could_not_wait.wav` | but i could not wait there for them | English | 1.0000 | 2.19s |

## 截图建议

中文截图优先使用 `03_movie_release.wav` 或 `04_natural_short_sentence.wav`。英文截图优先使用 `08_en_observed_this_also.wav` 或 `12_en_could_not_wait.wav`，识别结果短、自然，页面展示效果比较干净。
