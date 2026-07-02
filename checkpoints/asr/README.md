# Model Checkpoints

Large model weight files are intentionally not tracked in Git.

Place the trained checkpoint here when running inference:

```text
checkpoints/asr/best_model.pt
```

The repository keeps lightweight metadata files when available:

- `tokenizer.json`: language-specific CTC vocabularies.
- `train_summary.json`: summarized training and validation metrics.
- `training_history.json`: epoch-level training history.

The Flask app reads these default paths unless overridden by environment variables:

```bash
ASR_CHECKPOINT=checkpoints/asr/best_model.pt
ASR_TOKENIZER=checkpoints/asr/tokenizer.json
```
